"""Interestingness measures used to rank the candidates of one query.

Every measure maps a ``CandidateSet`` to one score per candidate; higher is
better. Notation for a candidate ``z`` of class ``c``: ``tp`` supporters,
``fp`` opposers, ``P_c`` training objects of class ``c``, ``n`` training
objects, ``prior(c) = P_c / n``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .candidate_generation import CandidateSet

WILSON_Z = 1.959963984540054  # two-sided 95% normal quantile
CERTAINTY_M = 2.0  # pseudo-observations of the certainty factor (see ``certainty``)


def precision(cs: CandidateSet) -> np.ndarray:
    """Class purity of the covered region. ``tp >= 1`` always, so it is defined."""
    return cs.tp / (cs.tp + cs.fp)


def support(cs: CandidateSet) -> np.ndarray:
    """Share of the candidate's class that it covers."""
    return cs.tp / cs.class_size


def lift(cs: CandidateSet) -> np.ndarray:
    """Purity relative to the class prior; above 1 means purer than chance."""
    return precision(cs) / cs.prior


def locality(cs: CandidateSet) -> np.ndarray:
    """Narrowness of the box: 1 minus the mean relative interval width."""
    return cs.locality


def qw_precision(cs: CandidateSet) -> np.ndarray:
    """Query-weighted precision: purity discounted by the distance to the source."""
    return precision(cs) * cs.locality


def qwp_log_support(cs: CandidateSet) -> np.ndarray:
    """Query-weighted precision times ``log(1 + tp)``: also rewards the amount of evidence."""
    return precision(cs) * cs.locality * np.log1p(cs.tp)


def laplace(cs: CandidateSet) -> np.ndarray:
    """Laplace-smoothed precision: one pseudo-count per class shrinks small boxes towards 1/C."""
    return (cs.tp + 1.0) / (cs.tp + cs.fp + cs.context.n_classes)


def wilson(cs: CandidateSet) -> np.ndarray:
    """Lower end of the 95% Wilson interval for precision: purity we can be confident of."""
    covered = (cs.tp + cs.fp).astype(np.float64)
    p = cs.tp / covered
    z2 = WILSON_Z**2
    centre = p + z2 / (2.0 * covered)
    spread = WILSON_Z * np.sqrt(p * (1.0 - p) / covered + z2 / (4.0 * covered**2))
    return (centre - spread) / (1.0 + z2 / covered)


def wracc(cs: CandidateSet) -> np.ndarray:
    """Weighted relative accuracy: coverage times the gain in purity over the prior."""
    return (cs.tp + cs.fp) / cs.context.n * (precision(cs) - cs.prior)


def proximity(cs: CandidateSet) -> np.ndarray:
    """Closeness of the query to the closed pattern of the supporters (1 = pattern is closed)."""
    return cs.proximity


def certainty(cs: CandidateSet, m: float = CERTAINTY_M) -> np.ndarray:
    """Certainty factor of the m-estimate of precision, clipped at 0.

    The certainty factor ``(precision - prior) / (1 - prior)`` is 0 for a box
    that is only as pure as its class prior and 1 for a pure box, so classes of
    different sizes are compared on one scale. Precision is replaced by its
    m-estimate ``(tp + m * prior) / (tp + fp + m)``, which pulls boxes with
    little evidence towards the prior. The two steps simplify to

        max(0, tp - fp * P_c / N_c) / (tp + fp + m),      N_c = n - P_c.

    With ``m = 2`` a pure box needs two supporters to reach certainty 0.5, in
    line with the reference rule "at least two supporters and no opposers".

    The numerator is evaluated in integers as ``tp * N_c - fp * P_c`` so that a
    box exactly as pure as the prior scores exactly 0. If the training data has
    a single class (``N_c = 0``) there can be no opposers and the limit of the
    formula, ``tp / (tp + m)``, is returned.
    """
    others = cs.context.n - cs.class_size  # N_c
    excess = np.maximum(cs.tp * others - cs.fp * cs.class_size, 0)  # exact integers
    evidence = cs.tp + cs.fp + m
    return np.where(others > 0, excess / (np.maximum(others, 1) * evidence), cs.tp / evidence)


def graded_hypothesis(cs: CandidateSet) -> np.ndarray:
    """Own metric: certainty factor times hypothesis proximity.

    A strict formal hypothesis that classifies the query has no opposers and a
    closed pattern that covers the query. Both conditions are relaxed into
    grades in [0, 1]: ``certainty`` replaces "no opposers" by purity above the
    class prior, discounted for little evidence; ``proximity`` replaces "the
    closed pattern covers the query" by the distance from the query to the
    supporters' closure. The score is 1 only in the limit of a strict
    hypothesis with unlimited support, and 0 for a box no purer than chance.
    """
    return certainty(cs) * cs.proximity


@dataclass(frozen=True)
class Metric:
    name: str
    formula: str
    func: Callable[[CandidateSet], np.ndarray]
    note: str


METRICS: dict[str, Metric] = {
    metric.name: metric
    for metric in (
        Metric("precision", "tp / (tp + fp)", precision, "class purity of the box"),
        Metric("support", "tp / P_c", support, "share of the class covered; ignores opposers"),
        Metric("lift", "precision / prior(c)", lift, "purity relative to the class prior; favours the rarer class"),
        Metric("locality", "1 - mean_j(width_j / range_j)", locality, "narrowness of the box; ignores labels"),
        Metric("qw_precision", "precision * locality", qw_precision, "hybrid: purity near the query"),
        Metric(
            "qwp_log_support",
            "precision * locality * log(1 + tp)",
            qwp_log_support,
            "hybrid that also rewards the number of supporters",
        ),
        Metric("laplace", "(tp + 1) / (tp + fp + C)", laplace, "smoothed purity; penalises tiny boxes"),
        Metric("wilson", "Wilson 95% lower bound of precision", wilson, "conservative purity estimate"),
        Metric(
            "wracc",
            "(tp + fp) / n * (precision - prior(c))",
            wracc,
            "coverage-weighted gain over the prior; class-balance aware",
        ),
        Metric(
            "proximity",
            "1 - mean_j(closure_gap_j / range_j)",
            proximity,
            "closeness of the query to the supporters' closure; component of the own metric, ignores opposers",
        ),
        Metric(
            "certainty",
            "max(0, tp - fp * P_c / N_c) / (tp + fp + 2)",
            certainty,
            "prior-relative purity shrunk for small evidence; component of the own metric, class-balance aware",
        ),
        Metric(
            "graded_hypothesis",
            "certainty * proximity",
            graded_hypothesis,
            "own metric: how close the candidate is to a well-supported strict hypothesis",
        ),
    )
}

METRIC_NAMES = tuple(METRICS)


def score(cs: CandidateSet, metric: str) -> np.ndarray:
    """Scores of all candidates of one query under the named metric."""
    try:
        func = METRICS[metric].func
    except KeyError:
        raise ValueError(f"unknown metric {metric!r}; choose from {METRIC_NAMES}") from None
    values = np.asarray(func(cs), dtype=np.float64)
    if not np.isfinite(values).all():  # a ranking over NaN would be silently arbitrary
        raise FloatingPointError(f"metric {metric!r} produced a non-finite score")
    return values
