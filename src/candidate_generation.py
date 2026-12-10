"""Lazy generation of local candidate classifiers and their coverage.

Nothing is learned in advance. For a query ``q`` and each training source ``s``
of class ``c`` the candidate classifier is

    z(q, s, c) = (delta(q) meet delta(s), c).

The training objects covered by the pattern are its evidence: covered objects
of class ``c`` are **supporters** (``tp``), covered objects of other classes
are **opposers** (``fp``). The source is always a supporter of its own
candidate; the query is not a training object and is never counted.

Two implementations are provided:

* ``generate_candidates_generic`` works for any pattern structure and uses
  only ``meet``. It is short and slow, and serves as the reference.
* ``IntervalContext`` / ``generate_candidates`` is the production path for
  interval descriptions, with three interchangeable coverage backends
  (``naive`` loops, ``numpy`` broadcasting, ``bitset`` rank-indexed bitsets).

Candidate versus formal hypothesis
----------------------------------
A candidate is *not* a formal FCA hypothesis. A strict (JSM) hypothesis of
class ``c`` is a pattern that (1) is closed in the class-``c`` training
context, i.e. equals the meet of the descriptions of the class-``c`` objects it
covers, and (2) covers no object of another class. A candidate's pattern is
built with the unlabelled query, so it is generally not closed, and it is kept
and scored even when it has opposers. ``CandidateSet.closure_gaps`` measures
how far each candidate is from closedness and ``CandidateSet.strict_hypothesis``
flags the candidates that do satisfy the strict definition.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import Generic, Hashable, Sequence, TypeVar

import numpy as np

from .descriptions import IntervalDescription
from .pattern_structure import PatternStructure

D = TypeVar("D")

BACKENDS = ("naive", "numpy", "bitset")
DEFAULT_BACKEND = "bitset"


# --------------------------------------------------------------------------
# Generic reference path: any pattern structure, nothing but ``meet``.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Candidate(Generic[D]):
    """One local candidate classifier with its evidence (positions in the training list)."""

    source: int
    label: Hashable
    pattern: D
    supporters: tuple[int, ...]
    opposers: tuple[int, ...]

    @property
    def tp(self) -> int:
        return len(self.supporters)

    @property
    def fp(self) -> int:
        return len(self.opposers)


def generate_candidates_generic(
    structure: PatternStructure[D],
    query: D,
    descriptions: Sequence[D],
    labels: Sequence[Hashable],
) -> list[Candidate[D]]:
    """One candidate per training object, for any description space."""
    candidates = []
    for source, (description, label) in enumerate(zip(descriptions, labels)):
        pattern = structure.meet(query, description)
        covered = structure.extent(pattern, descriptions)
        candidates.append(
            Candidate(
                source=source,
                label=label,
                pattern=pattern,
                supporters=tuple(g for g in covered if labels[g] == label),
                opposers=tuple(g for g in covered if labels[g] != label),
            )
        )
    return candidates


# --------------------------------------------------------------------------
# Production path for interval descriptions.
# --------------------------------------------------------------------------


def _pack(bits: np.ndarray, words: int) -> np.ndarray:
    """Pack a boolean matrix (rows, n) into uint64 bitsets (rows, words)."""
    padded = np.zeros((bits.shape[0], words * 64), dtype=bool)
    padded[:, : bits.shape[1]] = bits
    return np.packbits(padded, axis=1, bitorder="little").view(np.uint64)


def _unpack(packed: np.ndarray, n: int) -> np.ndarray:
    """Inverse of ``_pack``: boolean matrix (rows, n)."""
    bits = np.unpackbits(np.ascontiguousarray(packed).view(np.uint8), axis=1, bitorder="little")
    return bits[:, :n].astype(bool)


class IntervalContext:
    """Labelled training objects with numerical descriptions.

    Parameters
    ----------
    X : (n, d) array of feature values; row ``g`` is described by ``delta(X[g])``.
    y : (n,) class labels.
    ids : optional (n,) identifiers reported in explanations (default ``0..n-1``).
    feature_names : optional names of the ``d`` features.
    """

    def __init__(self, X, y, ids=None, feature_names: Sequence[str] | None = None) -> None:
        X = np.ascontiguousarray(X, dtype=np.float64)
        y = np.asarray(y)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.shape[0]:
            raise ValueError("X must be a non-empty (n, d) array and y must have n labels")
        if not np.isfinite(X).all():
            raise ValueError(
                "X contains missing or infinite values; interval meets are undefined for them "
                "(impute them or drop the rows before building the context)"
            )
        self.X = X
        self.y = y
        self.n, self.d = X.shape
        self.ids = np.arange(self.n) if ids is None else np.asarray(ids)
        self.feature_names = (
            tuple(f"x{j + 1}" for j in range(self.d)) if feature_names is None else tuple(feature_names)
        )
        if len(self.ids) != self.n or len(self.feature_names) != self.d:
            raise ValueError("ids and feature_names must match the shape of X")

        self.classes, self.y_idx = np.unique(y, return_inverse=True)
        self.n_classes = len(self.classes)
        self.class_counts = np.bincount(self.y_idx, minlength=self.n_classes)  # P_c
        self.priors = self.class_counts / self.n
        self.feature_min = X.min(axis=0)
        self.feature_max = X.max(axis=0)
        self.ranges = self.feature_max - self.feature_min

        # Duplicate rows with the same label would produce identical candidates.
        # Keep one representative source per distinct (description, class) pair:
        # the row with the smallest identifier, so the choice does not depend on
        # the order of the training rows.
        by_id = np.argsort(self.ids, kind="stable")
        keyed = np.column_stack([X, self.y_idx.astype(np.float64)])[by_id]
        _, first, counts = np.unique(keyed, axis=0, return_index=True, return_counts=True)
        representatives = by_id[first]
        order = np.argsort(representatives, kind="stable")
        self.unique_sources = representatives[order]
        self._multiplicity = np.ones(self.n, dtype=np.int64)
        self._multiplicity[self.unique_sources] = counts[order]

        self._index: tuple | None = None

    # -- scale ---------------------------------------------------------------

    def scaled(self, widths: np.ndarray) -> np.ndarray:
        """Widths divided by each feature's training range (not clipped).

        A value above 1 means the interval is wider than the whole training
        range, which happens only for queries outside it. A feature that is
        constant in the training data has no scale: its scaled width is 0 if
        the width is 0 and infinite otherwise.
        """
        widths = np.asarray(widths, dtype=np.float64)
        positive = self.ranges > 0
        ratio = widths / np.where(positive, self.ranges, 1.0)
        return np.where(positive, ratio, np.where(widths > 0, np.inf, 0.0))

    def relative(self, widths: np.ndarray) -> np.ndarray:
        """``scaled`` widths clipped to [0, 1], the scale used by locality and proximity."""
        return np.clip(self.scaled(widths), 0.0, 1.0)

    # -- coverage backends ---------------------------------------------------

    def _cover_naive(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Reference: plain Python loops over candidates, objects and features."""
        rows = self.X.tolist()
        out = np.zeros((len(lo), self.n), dtype=bool)
        for i, (low, high) in enumerate(zip(lo.tolist(), hi.tolist())):
            for g, x in enumerate(rows):
                inside = True
                for j in range(self.d):
                    if x[j] < low[j] or x[j] > high[j]:
                        inside = False
                        break
                out[i, g] = inside
        return out

    def _cover_numpy(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Vectorised comparison of every candidate box with every object."""
        m = len(lo)
        out = np.empty((m, self.n), dtype=bool)
        step = max(1, 4_000_000 // (self.n * self.d))  # bounds the temporary array
        for a in range(0, m, step):
            b = a + step
            inside = (self.X[None, :, :] >= lo[a:b, None, :]) & (self.X[None, :, :] <= hi[a:b, None, :])
            out[a:b] = inside.all(axis=2)
        return out

    def _build_index(self) -> tuple:
        """Bitset index, built once per context.

        For feature ``j`` let ``pos[g]`` be the position of object ``g`` in
        ascending order of ``x_j``. ``ge[j][r]`` is the set of objects with
        ``pos >= r`` and ``lt[j][r]`` the set with ``pos < r``, both stored as
        bitsets. With ``first`` = number of values below a box's lower bound
        and ``stop`` = number of values not above its upper bound, the objects
        inside the box along feature ``j`` are ``ge[j][first] & lt[j][stop]``.
        """
        n, d = self.n, self.d
        words = (n + 63) // 64
        thresholds = np.arange(n + 1)[:, None]
        sorted_columns = []
        ge = np.empty((d, n + 1, words), dtype=np.uint64)
        lt = np.empty((d, n + 1, words), dtype=np.uint64)
        for j in range(d):
            column = self.X[:, j]
            order = np.argsort(column, kind="stable")
            position = np.empty(n, dtype=np.int64)
            position[order] = np.arange(n)
            sorted_columns.append(np.ascontiguousarray(column[order]))
            at_least = position[None, :] >= thresholds
            ge[j] = _pack(at_least, words)
            lt[j] = _pack(~at_least, words)
        class_bits = _pack(self.y_idx[None, :] == np.arange(self.n_classes)[:, None], words)
        self._index = (sorted_columns, ge, lt, class_bits)
        return self._index

    def _cover_bitset(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Coverage as bitsets (m, words): two lookups and one AND per feature."""
        sorted_columns, ge, lt, _ = self._index or self._build_index()
        cover = None
        for j in range(self.d):
            first = np.searchsorted(sorted_columns[j], lo[:, j], side="left")
            stop = np.searchsorted(sorted_columns[j], hi[:, j], side="right")
            part = ge[j][first] & lt[j][stop]
            cover = part if cover is None else cover & part
        return cover

    def coverage(self, lo: np.ndarray, hi: np.ndarray, label_idx: np.ndarray, backend: str = DEFAULT_BACKEND):
        """Supporter and opposer counts of boxes ``[lo, hi]`` with class indices ``label_idx``.

        Returns ``(tp, fp, cover)`` where ``cover`` is the coverage in the
        backend's own form: bitsets for ``bitset``, a boolean matrix otherwise.
        """
        if backend == "bitset":
            cover = self._cover_bitset(lo, hi)
            class_bits = self._index[3]
            tp = np.bitwise_count(cover & class_bits[label_idx]).sum(axis=1, dtype=np.int64)
            total = np.bitwise_count(cover).sum(axis=1, dtype=np.int64)
        elif backend in ("numpy", "naive"):
            cover = self._cover_numpy(lo, hi) if backend == "numpy" else self._cover_naive(lo, hi)
            same = self.y_idx[None, :] == label_idx[:, None]
            tp = (cover & same).sum(axis=1, dtype=np.int64)
            total = cover.sum(axis=1, dtype=np.int64)
        else:
            raise ValueError(f"unknown backend {backend!r}; choose from {BACKENDS}")
        return tp, total - tp, cover


@dataclass
class CandidateSet:
    """All candidates generated for one query, stored column-wise.

    Candidate ``i`` is the box ``[lo[i], hi[i]]`` with the class of training
    object ``source[i]``. ``tp[i]`` and ``fp[i]`` count its supporters and
    opposers among *all* training objects of the context.
    """

    context: IntervalContext
    query: np.ndarray  # (d,)
    source: np.ndarray  # (m,) positions of the sources in the context
    lo: np.ndarray  # (m, d)
    hi: np.ndarray  # (m, d)
    tp: np.ndarray  # (m,)
    fp: np.ndarray  # (m,)
    multiplicity: np.ndarray  # (m,) training objects that share this source's description and class
    n_sources: int  # sources considered before the description-size constraint
    backend: str
    _cover: np.ndarray

    def __len__(self) -> int:
        return len(self.source)

    # -- identity ------------------------------------------------------------

    @cached_property
    def label_idx(self) -> np.ndarray:
        return self.context.y_idx[self.source]

    @cached_property
    def labels(self) -> np.ndarray:
        return self.context.classes[self.label_idx]

    @cached_property
    def source_ids(self) -> np.ndarray:
        return self.context.ids[self.source]

    # -- confusion counts ----------------------------------------------------

    @cached_property
    def class_size(self) -> np.ndarray:
        """``P_c``: number of training objects of the candidate's class."""
        return self.context.class_counts[self.label_idx]

    @cached_property
    def prior(self) -> np.ndarray:
        return self.context.priors[self.label_idx]

    @property
    def fn(self) -> np.ndarray:
        return self.class_size - self.tp

    @property
    def tn(self) -> np.ndarray:
        return (self.context.n - self.class_size) - self.fp

    # -- description size ----------------------------------------------------

    @cached_property
    def widths(self) -> np.ndarray:
        return self.hi - self.lo

    @cached_property
    def relative_widths(self) -> np.ndarray:
        return self.context.relative(self.widths)

    @cached_property
    def locality(self) -> np.ndarray:
        """1 minus the mean relative interval width: 1 for a point box, 0 for a box as wide as the data."""
        return 1.0 - self.relative_widths.mean(axis=1)

    # -- evidence ------------------------------------------------------------

    @cached_property
    def mask(self) -> np.ndarray:
        """Boolean (m, n): entry ``[i, g]`` is True iff training object ``g`` lies in box ``i``."""
        if self.backend == "bitset":
            return _unpack(self._cover, self.context.n)
        return self._cover

    @cached_property
    def _same_class(self) -> np.ndarray:
        return self.context.y_idx[None, :] == self.label_idx[:, None]

    @cached_property
    def supporter_mask(self) -> np.ndarray:
        return self.mask & self._same_class

    @cached_property
    def opposer_mask(self) -> np.ndarray:
        return self.mask & ~self._same_class

    def supporters(self, i: int) -> np.ndarray:
        """Identifiers of the training objects of the candidate's class inside box ``i``."""
        return self.context.ids[np.flatnonzero(self.supporter_mask[i])]

    def opposers(self, i: int) -> np.ndarray:
        """Identifiers of the training objects of other classes inside box ``i``."""
        return self.context.ids[np.flatnonzero(self.opposer_mask[i])]

    def box(self, i: int) -> IntervalDescription:
        return IntervalDescription.from_bounds(self.lo[i], self.hi[i])

    # -- relation to formal hypotheses ----------------------------------------

    @cached_property
    def closure_gaps(self) -> np.ndarray:
        """(m, d) distance from the query to the closure of each candidate.

        The closure of candidate ``i`` in its own class is the meet of its
        supporters' descriptions, i.e. their bounding box. It always touches
        the source corner of the candidate box, so the two boxes can differ
        only on the query side. ``closure_gaps[i, j]`` is how far the query
        value ``q_j`` lies beyond the supporter that reaches furthest towards
        it. All gaps are zero iff the candidate pattern is closed, i.e. is an
        intent of the class context that covers the query.
        """
        context = self.context
        sources = context.X[self.source]
        gaps = np.empty((len(self), context.d), dtype=np.float64)
        for j in range(context.d):
            direction = np.where(self.query[j] >= sources[:, j], 1.0, -1.0)  # from source to query
            along = direction[:, None] * context.X[None, :, j]
            reach = np.where(self.supporter_mask, along, -np.inf).max(axis=1)
            gaps[:, j] = direction * self.query[j] - reach
        return np.maximum(gaps, 0.0)

    @cached_property
    def proximity(self) -> np.ndarray:
        """1 minus the mean relative closure gap: 1 iff the candidate pattern is closed."""
        return 1.0 - self.context.relative(self.closure_gaps).mean(axis=1)

    def closure_box(self, i: int) -> IntervalDescription:
        """Bounding box of the supporters of candidate ``i`` (its closed pattern)."""
        points = self.context.X[self.supporter_mask[i]]
        return IntervalDescription.from_bounds(points.min(axis=0), points.max(axis=0))

    @property
    def unfalsified(self) -> np.ndarray:
        """No opposers (``fp = 0``): no training counterexample falsifies the candidate."""
        return self.fp == 0

    @cached_property
    def closed(self) -> np.ndarray:
        """The candidate pattern equals the meet of its supporters' descriptions."""
        return (self.closure_gaps == 0).all(axis=1)

    def accepted(self, min_support: int = 2) -> np.ndarray:
        """Acceptance rule of the reference example: enough supporters and no opposers."""
        return (self.tp >= min_support) & (self.fp == 0)

    def strict_hypothesis(self, min_support: int = 2) -> np.ndarray:
        """Candidates whose pattern is a strict formal hypothesis covering the query."""
        return self.accepted(min_support) & self.closed


def admissible_sources(
    context: IntervalContext,
    query: np.ndarray,
    *,
    max_rel_width: float | None = None,
    deduplicate: bool = True,
) -> np.ndarray:
    """Positions of the training sources that may generate a candidate for ``query``.

    ``max_rel_width`` is the description-size constraint: a source is dropped
    when the box it would form with the query is wider than this fraction of
    the training range in at least one feature (widths are not clipped, so a
    box wider than the whole range is dropped for every threshold up to 1).
    The check needs no coverage computation, so constrained generation is also
    cheaper.
    """
    pool = context.unique_sources if deduplicate else np.arange(context.n)
    if max_rel_width is not None:
        widths = np.abs(context.X[pool] - query)
        pool = pool[(context.scaled(widths) <= max_rel_width).all(axis=1)]
    return pool


def nearest_sources_per_class(
    context: IntervalContext,
    query: np.ndarray,
    m: int,
    *,
    max_rel_width: float | None = None,
    deduplicate: bool = True,
) -> np.ndarray:
    """The ``m`` most local admissible sources of every class (first stage of two-stage selection).

    Locality depends only on the box widths, so this shortlist is found
    without computing any coverage. Ties are broken by the smaller identifier.
    """
    query = np.asarray(query, dtype=np.float64)
    pool = admissible_sources(context, query, max_rel_width=max_rel_width, deduplicate=deduplicate)
    locality = 1.0 - context.relative(np.abs(context.X[pool] - query)).mean(axis=1)
    order = np.lexsort((context.ids[pool], -np.round(locality, 12)))
    ranked = pool[order]
    labels = context.y_idx[ranked]
    keep = [ranked[labels == c][:m] for c in range(context.n_classes)]
    return np.sort(np.concatenate(keep)) if keep else np.empty(0, dtype=np.int64)


def generate_candidates(
    context: IntervalContext,
    query,
    *,
    backend: str = DEFAULT_BACKEND,
    max_rel_width: float | None = None,
    deduplicate: bool = True,
    sources: np.ndarray | None = None,
) -> CandidateSet:
    """Generate the local candidate classifiers of ``query`` and count their evidence.

    Parameters
    ----------
    backend : coverage implementation, one of ``BACKENDS``; all give identical counts.
    max_rel_width : optional description-size constraint (see ``admissible_sources``).
    deduplicate : generate one candidate per distinct (description, class) pair
        instead of one per training row. Coverage always counts every row.
    sources : optional explicit positions of the sources to use (overrides the
        two options above); used by two-stage selection.
    """
    query = np.asarray(query, dtype=np.float64)
    if query.shape != (context.d,):
        raise ValueError(f"query must have {context.d} values")
    if not np.isfinite(query).all():
        raise ValueError("query contains missing or infinite values")

    n_sources = len(context.unique_sources) if deduplicate else context.n
    if sources is None:
        pool = admissible_sources(context, query, max_rel_width=max_rel_width, deduplicate=deduplicate)
    else:
        pool = np.asarray(sources, dtype=np.int64)

    points = context.X[pool]
    lo = np.minimum(points, query)  # delta(q) meet delta(s): smallest box containing both
    hi = np.maximum(points, query)
    tp, fp, cover = context.coverage(lo, hi, context.y_idx[pool], backend)
    multiplicity = context._multiplicity[pool] if deduplicate else np.ones(len(pool), dtype=np.int64)
    return CandidateSet(
        context=context,
        query=query,
        source=pool,
        lo=lo,
        hi=hi,
        tp=tp,
        fp=fp,
        multiplicity=multiplicity,
        n_sources=n_sources,
        backend=backend,
        _cover=cover,
    )
