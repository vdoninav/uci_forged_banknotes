"""Top-k selection strategies, voting, tie-breaking and abstention.

Ranking
-------
Candidates are sorted by score, best first. Equal scores are resolved by a
fixed chain so that results never depend on the order of the training rows:
more supporters, then fewer opposers, then higher locality, then the smaller
source identifier.

Strategies (``k`` is the retained-candidate budget)
---------------------------------------------------
``shared``            top-k of the single ranked list of all candidates.
``per_class``         top-k of every class: up to ``C * k`` candidates.
``per_class_split``   the budget ``k`` is split evenly between classes; slots
                      left over are filled from the shared ranking, so exactly
                      ``k`` candidates are kept (equals ``shared`` for k = 1).
``class_normalized``  every score is standardised inside its class,
                      ``(score - class mean) / class std`` over the candidates
                      of this query (0 for a class whose scores are all tied);
                      the top-k of the standardised scores is kept and the
                      standardised scores are also the vote weights. This
                      compares classes whose raw scores live on different
                      scales.
``two_stage``         stage 1 keeps the ``m`` most local candidates of every
                      class, stage 2 takes the top-k of that shortlist by the
                      ranking metric.
``random``            k candidates drawn uniformly at random (pruning baseline).
                      The draw does not depend on the ranking metric; the
                      metric only orders and weighs the drawn candidates.
``all``               no pruning (reference for the full candidate set).

Voting
------
Each retained candidate votes for its class. With ``mode="weighted"`` the vote
weighs ``max(score, 0)``, with ``mode="count"`` it weighs 1. The class with the
largest total wins. If totals are equal, the class of the highest-ranked
retained candidate among the tied classes wins, so voting falls back on the
same tie-break chain as ranking. For ``all`` with weighted voting each class
total is divided by the number of its candidates (mean score), otherwise the
class with more training objects would win by headcount; with count voting
``all`` is exactly that headcount.

Rules without ranking
---------------------
``classical_rule_vote`` and ``accepted_share_vote`` use only the acceptance
rule of the reference example (no opposers, at least two supporters). They are
the unpruned, unranked points of comparison for top-k selection.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .candidate_generation import CandidateSet

STRATEGIES = ("shared", "per_class", "per_class_split", "class_normalized", "two_stage", "random", "all")
VOTE_MODES = ("weighted", "count")
_DECIMALS = 12  # scores closer than this are treated as tied


def rank_order(cs: CandidateSet, scores: np.ndarray, eligible: np.ndarray | None = None) -> np.ndarray:
    """Candidate indices, best first, restricted to the ``eligible`` ones."""
    keys = (
        cs.source_ids,  # last resort: smaller identifier first
        -np.round(cs.locality, _DECIMALS),
        cs.fp,
        -cs.tp,
        -np.round(scores, _DECIMALS),  # primary key: higher score first
    )
    order = np.lexsort(keys)
    return order if eligible is None else order[eligible[order]]


def class_zscores(
    scores: np.ndarray, label_idx: np.ndarray, n_classes: int, eligible: np.ndarray | None = None
) -> np.ndarray:
    """Scores standardised inside each class (0 for a class whose scores are all tied).

    "Tied" uses the tolerance of ``rank_order``: a class whose scores differ
    only by floating-point noise has no spread and gets 0, instead of the
    noise being blown up to z = +-1.
    """
    z = np.zeros(len(scores), dtype=np.float64)
    for c in range(n_classes):
        members = label_idx == c if eligible is None else (label_idx == c) & eligible
        if members.any():
            values = scores[members]
            if np.ptp(np.round(values, _DECIMALS)) > 0:
                z[members] = (values - values.mean()) / values.std()
    return z


def two_stage_shortlist(cs: CandidateSet, m: int) -> np.ndarray:
    """Boolean mask of the ``m`` most local candidates of every class (stage 1)."""
    order = np.lexsort((cs.source_ids, -np.round(cs.locality, _DECIMALS)))
    labels = cs.label_idx[order]
    keep = np.zeros(len(cs), dtype=bool)
    for c in range(cs.context.n_classes):
        keep[order[labels == c][:m]] = True
    return keep


def draw_pool(cs: CandidateSet, eligible: np.ndarray | None = None) -> np.ndarray:
    """Eligible candidates in an order that depends on no ranking metric (by source identifier)."""
    pool = np.arange(len(cs)) if eligible is None else np.flatnonzero(eligible)
    return pool[np.argsort(cs.source_ids[pool], kind="stable")]


def random_draw(pool: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """``k`` candidates of ``pool`` drawn uniformly without replacement (all of them if there are fewer)."""
    if k < 1:
        raise ValueError("k must be at least 1")
    return rng.choice(pool, size=min(k, len(pool)), replace=False)


def select(
    strategy: str,
    k: int,
    order: np.ndarray,
    label_idx: np.ndarray,
    n_classes: int,
    *,
    draw: np.ndarray | None = None,
    shortlist: np.ndarray | None = None,
) -> np.ndarray:
    """Indices of the retained candidates, in ranking order.

    ``order`` is the output of ``rank_order``; ``label_idx`` holds the class
    index of every candidate. ``draw`` (candidate indices from ``random_draw``)
    is required for ``random`` and ``shortlist`` (a boolean mask over
    candidates) for ``two_stage``. For ``class_normalized`` pass the order of
    the class-standardised scores; the selection itself is then the plain
    top-k (see ``Ranking.decide``).
    """
    if strategy == "all":
        return order
    if k < 1:
        raise ValueError("k must be at least 1")
    if strategy in ("shared", "class_normalized"):
        return order[:k]
    if strategy == "two_stage":
        if shortlist is None:
            raise ValueError("two_stage needs the stage-1 shortlist")
        return order[shortlist[order]][:k]
    if strategy == "random":
        if draw is None:
            raise ValueError("random selection needs the drawn candidates (see random_draw)")
        chosen = np.zeros(len(label_idx), dtype=bool)
        chosen[draw] = True
        return order[chosen[order]]

    ranked_labels = label_idx[order]
    chosen = np.zeros(len(order), dtype=bool)  # positions in the ranking
    if strategy == "per_class":
        for c in range(n_classes):
            chosen[np.flatnonzero(ranked_labels == c)[:k]] = True
        return order[chosen]
    if strategy == "per_class_split":
        quota = k // n_classes
        if quota:
            for c in range(n_classes):
                chosen[np.flatnonzero(ranked_labels == c)[:quota]] = True
        missing = min(k, len(order)) - int(chosen.sum())
        if missing > 0:
            chosen[np.flatnonzero(~chosen)[:missing]] = True
        return order[chosen]
    raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")


@dataclass(frozen=True)
class AbstentionRule:
    """When to refuse a prediction.

    ``min_score``  weak evidence: the best retained candidate's decision score
                   is below this. Decision scores are the raw metric values,
                   except for ``class_normalized`` where they are within-class
                   z-scores, so a threshold must be chosen on that scale.
    ``min_margin`` contradictory evidence: the normalised difference between the
                   two strongest classes, ``(W1 - W2) / (W1 + W2)``, is below this.
    A criterion set to ``None`` is not applied.
    """

    min_score: float | None = None
    min_margin: float | None = None


@dataclass(frozen=True)
class Vote:
    label_idx: int | None  # winning class index, or None when abstaining
    weights: np.ndarray  # total vote weight of every class
    margin: float  # (W1 - W2) / (W1 + W2) for the two strongest classes, 0 if no weight
    reason: str  # "", "weak", "contradictory", "no-candidates" or "fallback-prior"

    @property
    def abstained(self) -> bool:
        return self.label_idx is None


def vote(
    retained: np.ndarray,
    scores: np.ndarray,
    label_idx: np.ndarray,
    priors: np.ndarray,
    *,
    mode: str = "weighted",
    normalize: bool = False,
    abstention: AbstentionRule | None = None,
) -> Vote:
    """Aggregate the retained candidates (given in ranking order) into a class decision.

    ``normalize=True`` divides every class total by the number of its retained
    candidates (mean instead of sum); it is used for the unpruned reference so
    that the larger class does not win by headcount alone. With no retained
    candidate the larger-prior class is returned, or an abstention if a rule is
    set.
    """
    n_classes = len(priors)
    if len(retained) == 0:
        weights = np.zeros(n_classes)
        if abstention is not None:
            return Vote(None, weights, 0.0, "no-candidates")
        return Vote(int(np.argmax(priors)), weights, 0.0, "fallback-prior")

    kept_labels = label_idx[retained]
    kept_scores = scores[retained]
    if mode == "weighted":
        vote_weights = np.maximum(kept_scores, 0.0)
    elif mode == "count":
        vote_weights = np.ones(len(retained))
    else:
        raise ValueError(f"unknown vote mode {mode!r}; choose from {VOTE_MODES}")

    weights = np.bincount(kept_labels, weights=vote_weights, minlength=n_classes)
    if normalize:
        weights = weights / np.maximum(np.bincount(kept_labels, minlength=n_classes), 1)

    rounded = np.round(weights, _DECIMALS)
    tied = np.flatnonzero(rounded == rounded.max())
    if len(tied) == 1:
        winner = int(tied[0])
    else:  # the highest-ranked retained candidate of a tied class decides
        winner = int(kept_labels[np.isin(kept_labels, tied)][0])
    top = float(rounded[winner])  # rounded like the winner test, so noise cannot fake a margin
    second = float(np.delete(rounded, winner).max()) if n_classes > 1 else 0.0
    margin = (top - second) / (top + second) if top + second > 0 else 0.0

    if abstention is not None:
        if abstention.min_score is not None and kept_scores.max() < abstention.min_score:
            return Vote(None, weights, margin, "weak")
        if abstention.min_margin is not None and margin < abstention.min_margin:
            return Vote(None, weights, margin, "contradictory")
    return Vote(winner, weights, margin, "")


class Ranking:
    """The ranked candidates of one query under one metric.

    ``decide`` turns a strategy and a budget into the retained candidates and
    the vote. It is the single decision path used by ``LazyTopKClassifier`` and
    by ``evaluate_grid``.
    """

    def __init__(self, cs: CandidateSet, scores: np.ndarray, eligible: np.ndarray | None = None) -> None:
        self.cs = cs
        self.scores = scores
        self.eligible = eligible
        self.order = rank_order(cs, scores, eligible)

    @cached_property
    def pool(self) -> np.ndarray:
        """Candidates the ``random`` strategy draws from (see ``draw_pool``)."""
        return draw_pool(self.cs, self.eligible)

    @cached_property
    def normalized(self) -> tuple[np.ndarray, np.ndarray]:
        """Class-standardised scores and the ranking they induce."""
        z = class_zscores(self.scores, self.cs.label_idx, self.cs.context.n_classes, self.eligible)
        return z, rank_order(self.cs, z, self.eligible)

    def decide(
        self,
        strategy: str,
        k: int,
        *,
        rng: np.random.Generator | None = None,
        draw: np.ndarray | None = None,
        shortlist: np.ndarray | None = None,
        mode: str = "weighted",
        abstention: AbstentionRule | None = None,
    ) -> tuple[np.ndarray, np.ndarray, Vote]:
        """Return ``(retained, decision_scores, vote)``.

        ``decision_scores`` are the scores that ranked and weighted the
        candidates: the raw metric values, or the class-standardised ones for
        ``class_normalized``. The ``random`` strategy needs either ``rng`` or an
        existing ``draw`` from ``random_draw(self.pool, k, rng)``; passing the
        same draw to the rankings of several metrics retains the same
        candidates under each of them.
        """
        cs = self.cs
        scores, order = self.normalized if strategy == "class_normalized" else (self.scores, self.order)
        if strategy == "random" and draw is None:
            if rng is None:
                raise ValueError("random selection needs a random generator or a draw")
            draw = random_draw(self.pool, k, rng)
        retained = select(strategy, k, order, cs.label_idx, cs.context.n_classes, draw=draw, shortlist=shortlist)
        decision = vote(
            retained,
            scores,
            cs.label_idx,
            cs.context.priors,
            mode=mode,
            normalize=strategy == "all" and mode == "weighted",
            abstention=abstention,
        )
        return retained, scores, decision


def accepted_class_votes(cs: CandidateSet, min_support: int = 2) -> np.ndarray:
    """Per class: training objects whose candidate is accepted (no opposers, ``tp >= min_support``).

    Duplicated sources count with their multiplicity, so the result is the
    same with and without deduplication.
    """
    accepted = cs.accepted(min_support)
    votes = np.bincount(cs.label_idx[accepted], weights=cs.multiplicity[accepted], minlength=cs.context.n_classes)
    return votes.astype(np.int64)


def _share_margin(shares: np.ndarray) -> float:
    ranked = np.sort(shares)
    top, second = ranked[-1], ranked[-2] if len(ranked) > 1 else 0.0
    return float((top - second) / (top + second)) if top + second > 0 else 0.0


def classical_rule_vote(cs: CandidateSet, min_support: int = 2) -> Vote:
    """Classical lazy decision: a class wins only if it alone has accepted candidates.

    The query is assigned to class ``c`` when at least one class-``c``
    candidate is accepted and no candidate of another class is. It stays
    unclassified when nothing is accepted (reason ``"no-candidates"``) or when
    several classes have accepted candidates (reason ``"contradictory"``).
    ``weights`` holds each class's share of accepted training objects.

    The rule tests candidates ``delta(q) meet delta(s)``; it does not search
    the strict formal hypotheses that cover the query (see
    ``CandidateSet.strict_hypothesis``).
    """
    votes = accepted_class_votes(cs, min_support)
    shares = votes / cs.context.class_counts
    margin = _share_margin(shares)
    voting = np.flatnonzero(votes > 0)
    if len(voting) == 0:
        return Vote(None, shares, margin, "no-candidates")
    if len(voting) > 1:
        return Vote(None, shares, margin, "contradictory")
    return Vote(int(voting[0]), shares, margin, "")


def accepted_share_vote(cs: CandidateSet, min_support: int = 2) -> Vote:
    """Relaxed lazy decision: contradictions are settled by the share of accepted candidates.

    A class's vote is the share of its training objects whose candidate is
    accepted. The class with the larger share wins; the query stays
    unclassified only when nothing is accepted or the shares are equal. This
    is a relaxation of ``classical_rule_vote``, not the classical rule.
    """
    votes = accepted_class_votes(cs, min_support)
    shares = votes / cs.context.class_counts
    margin = _share_margin(shares)
    if not votes.any():
        return Vote(None, shares, margin, "no-candidates")
    ranked = np.argsort(shares, kind="stable")
    if len(ranked) > 1 and shares[ranked[-1]] == shares[ranked[-2]]:
        return Vote(None, shares, margin, "contradictory")
    return Vote(int(ranked[-1]), shares, margin, "")
