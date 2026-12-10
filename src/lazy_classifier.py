"""Top-k lazy classifier: candidates -> scores -> top-k -> vote, with explanations.

``LazyTopKClassifier`` classifies one query at a time and can explain the
decision. ``evaluate_grid`` evaluates many (metric, strategy, k) configurations
on the same queries while generating every candidate set only once.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .candidate_generation import (
    DEFAULT_BACKEND,
    CandidateSet,
    IntervalContext,
    generate_candidates,
    nearest_sources_per_class,
)
from .config import ABSTAIN, K_VALUES, SEED, TWO_STAGE_M, rng
from .ranking_metrics import METRIC_NAMES, score
from .topk_selection import (
    STRATEGIES,
    AbstentionRule,
    Ranking,
    accepted_class_votes,
    accepted_share_vote,
    classical_rule_vote,
    draw_pool,
    random_draw,
    two_stage_shortlist,
)

RULES = ("classical", "accepted_share")  # decisions without ranking, see topk_selection


def check_labels(context: IntervalContext) -> None:
    """Reject a class labelled like the abstention marker ``config.ABSTAIN``."""
    if context.classes.dtype.kind in "iuf" and (context.classes == ABSTAIN).any():
        raise ValueError(
            f"class label {ABSTAIN} is reserved for abstentions (config.ABSTAIN); relabel the classes, e.g. to 0/1"
        )


def label_array(context: IntervalContext, label_idx: np.ndarray) -> np.ndarray:
    """Class labels for class indices, with ``config.ABSTAIN`` where the index is negative.

    Integer classes give an integer array. Any other label type gives an
    object array, so that the integer marker stays recognisable.
    """
    label_idx = np.asarray(label_idx, dtype=np.int64)
    integer = context.classes.dtype.kind in "iu"
    out = np.empty(len(label_idx), dtype=context.classes.dtype if integer else object)
    answered = label_idx >= 0
    out[answered] = context.classes[label_idx[answered]]
    out[~answered] = ABSTAIN
    return out


@dataclass
class Prediction:
    """Decision for one query together with the evidence behind it."""

    label: object | None  # predicted class, or None when the classifier abstains
    abstained: bool
    reason: str  # "", "weak", "contradictory", "no-candidates" or "fallback-prior"
    class_weights: dict  # class label -> total vote weight
    margin: float
    retained: np.ndarray  # indices into ``candidates``, best first
    scores: np.ndarray  # metric value of every generated candidate
    decision_scores: np.ndarray  # scores that ranked and weighted them (class-standardised for class_normalized)
    candidates: CandidateSet

    @property
    def n_generated(self) -> int:
        """Candidates whose coverage was computed for this query."""
        return len(self.candidates)

    @property
    def n_retained(self) -> int:
        return len(self.retained)


class LazyTopKClassifier:
    """Lazy pattern-structure classifier with ranked local candidates.

    Parameters
    ----------
    metric : ranking metric, a key of ``ranking_metrics.METRICS``.
    strategy : top-k selection strategy, one of ``topk_selection.STRATEGIES``.
    k : retained-candidate budget (ignored by ``strategy="all"``).
    vote : ``"weighted"`` (score-weighted, default) or ``"count"``.
    abstention : optional ``AbstentionRule``; without it a label is always returned.
    max_rel_width : optional description-size constraint on the candidate boxes.
    min_support : candidates with fewer supporters are not eligible for selection.
    two_stage_m : per-class shortlist size of ``strategy="two_stage"``.
    backend : coverage implementation (``"bitset"``, ``"numpy"`` or ``"naive"``).
    deduplicate : one candidate per distinct (description, class) pair.
    seed : seed of the ``random`` strategy; unused by the others.
    """

    def __init__(
        self,
        metric: str = "qw_precision",
        strategy: str = "shared",
        k: int = 5,
        *,
        vote: str = "weighted",
        abstention: AbstentionRule | None = None,
        max_rel_width: float | None = None,
        min_support: int = 1,
        two_stage_m: int = TWO_STAGE_M,
        backend: str = DEFAULT_BACKEND,
        deduplicate: bool = True,
        seed: int = SEED,
    ) -> None:
        if metric not in METRIC_NAMES:
            raise ValueError(f"unknown metric {metric!r}; choose from {METRIC_NAMES}")
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
        self.metric = metric
        self.strategy = strategy
        self.k = k
        self.vote = vote
        self.abstention = abstention
        self.max_rel_width = max_rel_width
        self.min_support = min_support
        self.two_stage_m = two_stage_m
        self.backend = backend
        self.deduplicate = deduplicate
        self.seed = seed
        self.context_: IntervalContext | None = None

    def fit(self, X, y, ids=None, feature_names: Sequence[str] | None = None) -> "LazyTopKClassifier":
        """Store the training context. No model is built: all work happens per query."""
        context = IntervalContext(X, y, ids=ids, feature_names=feature_names)
        check_labels(context)
        self.context_ = context
        return self

    def _context(self) -> IntervalContext:
        if self.context_ is None:
            raise RuntimeError("call fit(X, y) first")
        return self.context_

    def candidates(self, query) -> CandidateSet:
        """Candidates generated for ``query`` under this classifier's settings.

        For ``two_stage`` only the shortlisted sources are turned into
        candidates, so coverage is computed for at most ``C * two_stage_m`` boxes.
        """
        context = self._context()
        if self.strategy == "two_stage":
            shortlist = nearest_sources_per_class(
                context, query, self.two_stage_m, max_rel_width=self.max_rel_width, deduplicate=self.deduplicate
            )
            return generate_candidates(
                context, query, backend=self.backend, deduplicate=self.deduplicate, sources=shortlist
            )
        return generate_candidates(
            context, query, backend=self.backend, max_rel_width=self.max_rel_width, deduplicate=self.deduplicate
        )

    def predict_one(self, query, query_key: int = 0) -> Prediction:
        """Classify one query. ``query_key`` only seeds the ``random`` strategy."""
        context = self._context()
        cs = self.candidates(query)
        scores = score(cs, self.metric)
        eligible = cs.tp >= self.min_support if self.min_support > 1 else None
        retained, decision_scores, decision = Ranking(cs, scores, eligible).decide(
            self.strategy,
            self.k,
            rng=rng(self.seed, query_key, self.k) if self.strategy == "random" else None,
            shortlist=np.ones(len(cs), dtype=bool) if self.strategy == "two_stage" else None,
            mode=self.vote,
            abstention=self.abstention,
        )
        return Prediction(
            label=None if decision.abstained else context.classes[decision.label_idx].item(),
            abstained=decision.abstained,
            reason=decision.reason,
            class_weights={c.item(): float(w) for c, w in zip(context.classes, decision.weights)},
            margin=decision.margin,
            retained=retained,
            scores=scores,
            decision_scores=decision_scores,
            candidates=cs,
        )

    def predict(self, X) -> np.ndarray:
        """Labels for the rows of ``X``; ``config.ABSTAIN`` marks abstentions.

        The ``random`` strategy seeds the draw of row ``i`` with
        ``rng(seed, i, k)``: it depends on the position of the row in ``X``.
        """
        X = np.asarray(X, dtype=np.float64)
        context = self._context()
        index = {label.item(): c for c, label in enumerate(context.classes)}
        labels = [self.predict_one(query, query_key=i).label for i, query in enumerate(X)]
        return label_array(context, [-1 if label is None else index[label] for label in labels])

    def explain(self, query, query_key: int = 0) -> dict:
        """Prediction for ``query`` with every retained candidate spelled out."""
        prediction = self.predict_one(query, query_key=query_key)
        cs = prediction.candidates
        context = cs.context
        names = context.feature_names
        from .ranking_metrics import lift, precision, support  # local import keeps the module light

        precisions, supports, lifts = precision(cs), support(cs), lift(cs)
        strict = cs.strict_hypothesis()
        rows = []
        for rank, i in enumerate(prediction.retained.tolist(), start=1):
            box = cs.box(i)
            rows.append(
                {
                    "rank": rank,
                    "source_id": cs.source_ids[i].item(),
                    "label": cs.labels[i].item(),
                    "box": box,
                    "intervals": {name: (low, high) for name, low, high in zip(names, box.lo, box.hi)},
                    "description": box.format(names, ".4g"),
                    "tp": int(cs.tp[i]),
                    "fp": int(cs.fp[i]),
                    "fn": int(cs.fn[i]),
                    "tn": int(cs.tn[i]),
                    "precision": float(precisions[i]),
                    "support": float(supports[i]),
                    "lift": float(lifts[i]),
                    "locality": float(cs.locality[i]),
                    "proximity": float(cs.proximity[i]),
                    "score": float(prediction.scores[i]),
                    "decision_score": float(prediction.decision_scores[i]),
                    "supporter_ids": cs.supporters(i).tolist(),
                    "opposer_ids": cs.opposers(i).tolist(),
                    "closure": cs.closure_box(i),
                    "unfalsified": bool(cs.unfalsified[i]),
                    "closed": bool(cs.closed[i]),
                    "strict_hypothesis": bool(strict[i]),
                }
            )
        return {
            "query": {name: float(value) for name, value in zip(names, cs.query)},
            "predicted": prediction.label,
            "abstained": prediction.abstained,
            "reason": prediction.reason,
            "metric": self.metric,
            "strategy": self.strategy,
            "k": self.k,
            "vote": self.vote,
            "class_weights": prediction.class_weights,
            "margin": prediction.margin,
            "n_generated": prediction.n_generated,
            "n_retained": prediction.n_retained,
            "candidates": rows,
        }


@dataclass
class GridResult:
    """Per-query outcomes of every evaluated configuration.

    Dictionaries are keyed by ``(metric, strategy, k)``; ``strategy="all"`` is
    stored once per metric with ``k = 0``. Arrays have one entry per query.
    """

    keys: list[tuple[str, str, int]]
    labels: dict = field(default_factory=dict)  # predicted class label (no abstention applied)
    margins: dict = field(default_factory=dict)  # vote margin, for post-hoc abstention
    top_scores: dict = field(default_factory=dict)  # best retained decision score, for post-hoc abstention
    n_retained: dict = field(default_factory=dict)  # retained candidates
    draw_labels: dict = field(default_factory=dict)  # random keys only: labels of every draw, (draws, queries)
    n_generated: np.ndarray | None = None  # candidates generated per query
    rule_labels: dict = field(default_factory=dict)  # rule name (see RULES) -> labels; ABSTAIN = unclassified
    accepted_per_class: np.ndarray | None = None  # (queries, classes) accepted candidates of every class


def evaluate_grid(
    context: IntervalContext,
    queries,
    *,
    metrics: Sequence[str] = METRIC_NAMES,
    strategies: Sequence[str] = STRATEGIES,
    ks: Sequence[int] = K_VALUES,
    seed: int = SEED,
    random_seeds: Sequence[int] | None = None,
    vote_mode: str = "weighted",
    two_stage_m: int = TWO_STAGE_M,
    backend: str = DEFAULT_BACKEND,
    max_rel_width: float | None = None,
    min_support: int = 1,
    deduplicate: bool = True,
    rule_min_support: int = 2,
) -> GridResult:
    """Evaluate every (metric, strategy, k) configuration on the same queries.

    Candidates and their coverage are computed once per query and shared by all
    configurations, so the predictions are exactly those ``LazyTopKClassifier``
    would return one configuration at a time.

    ``seed`` drives the ``random`` strategy: the draw for the query at position
    ``i`` and budget ``k`` uses ``rng(seed, i, k)`` and retains the same
    candidates under every metric. ``random_seeds`` evaluates several
    independent draws in one pass; ``draw_labels[key]`` then holds one row of
    labels per seed, and ``labels``, ``margins``, ``top_scores`` and
    ``n_retained`` describe the first seed. Callers that evaluate several
    splits should pass split-specific seeds.

    ``top_scores`` holds the best retained *decision* score (the class-
    standardised score for ``class_normalized``), i.e. the value that
    ``AbstentionRule.min_score`` is compared with.

    The two rules without ranking (``RULES``) are evaluated on the full
    candidate set with ``rule_min_support`` as the acceptance threshold.
    """
    check_labels(context)
    queries = np.asarray(queries, dtype=np.float64)
    n_queries = len(queries)
    seeds = (seed,) if random_seeds is None else tuple(random_seeds)
    if not seeds:
        raise ValueError("random_seeds must not be empty")
    keys = [
        (metric, strategy, k)
        for metric in metrics
        for strategy in strategies
        for k in ((0,) if strategy == "all" else ks)
    ]
    winners = {key: np.empty(n_queries, dtype=np.int64) for key in keys}
    draw_winners = {key: np.empty((len(seeds), n_queries), dtype=np.int64) for key in keys if key[1] == "random"}
    rule_winners = {rule: np.full(n_queries, -1, dtype=np.int64) for rule in RULES}
    result = GridResult(
        keys=keys,
        margins={key: np.empty(n_queries) for key in keys},
        top_scores={key: np.full(n_queries, np.nan) for key in keys},
        n_retained={key: np.empty(n_queries, dtype=np.int64) for key in keys},
        n_generated=np.empty(n_queries, dtype=np.int64),
        accepted_per_class=np.empty((n_queries, context.n_classes), dtype=np.int64),
    )
    use_two_stage = "two_stage" in strategies
    use_random = "random" in strategies
    rule_votes = {"classical": classical_rule_vote, "accepted_share": accepted_share_vote}

    for i, query in enumerate(queries):
        cs = generate_candidates(
            context, query, backend=backend, max_rel_width=max_rel_width, deduplicate=deduplicate
        )
        result.n_generated[i] = len(cs)
        accepted = cs.accepted(rule_min_support)
        result.accepted_per_class[i] = np.bincount(cs.label_idx[accepted], minlength=context.n_classes)
        for rule, rule_vote in rule_votes.items():
            decision = rule_vote(cs, rule_min_support)
            if not decision.abstained:
                rule_winners[rule][i] = decision.label_idx

        eligible = cs.tp >= min_support if min_support > 1 else None
        shortlist = two_stage_shortlist(cs, two_stage_m) if use_two_stage else None
        draws = {}
        if use_random:  # one draw per (seed, k), shared by all metrics
            pool = draw_pool(cs, eligible)
            draws = {(d, k): random_draw(pool, k, rng(s, i, k)) for d, s in enumerate(seeds) for k in ks}
        for metric in metrics:
            scores = score(cs, metric)
            ranking = Ranking(cs, scores, eligible)
            for strategy in strategies:
                for k in (0,) if strategy == "all" else ks:
                    key = (metric, strategy, k)
                    for d in range(len(seeds) if strategy == "random" else 1):
                        retained, decision_scores, decision = ranking.decide(
                            strategy, k, draw=draws.get((d, k)), shortlist=shortlist, mode=vote_mode
                        )
                        if strategy == "random":
                            draw_winners[key][d, i] = decision.label_idx
                        if d == 0:
                            winners[key][i] = decision.label_idx
                            result.margins[key][i] = decision.margin
                            result.n_retained[key][i] = len(retained)
                            if len(retained):
                                result.top_scores[key][i] = decision_scores[retained].max()

    result.labels = {key: context.classes[index] for key, index in winners.items()}
    result.draw_labels = {key: context.classes[index] for key, index in draw_winners.items()}
    result.rule_labels = {rule: label_array(context, index) for rule, index in rule_winners.items()}
    return result
