"""Independent brute-force oracle for the method core (review-oracle).

Everything below the "oracle" banner is written from README.md and the module
docstrings with plain Python loops and floats; it does not reuse code from
``src``. The tests compare ``src`` with the oracle on many small randomised
contexts that provoke ties, duplicates, constant features, queries outside the
training range and tiny or imbalanced classes.

Ties: ``topk_selection`` documents that scores closer than 1e-12 are tied; the
oracle compares rounded values (``TIE_DECIMALS``) for that reason.
"""
from __future__ import annotations

import math
from fractions import Fraction
from statistics import NormalDist

import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.candidate_generation import (
    BACKENDS,
    IntervalContext,
    generate_candidates,
    generate_candidates_generic,
)
from src.config import ABSTAIN, SEED, rng
from src.evaluation import classification_scores
from src.lazy_classifier import LazyTopKClassifier, evaluate_grid
from src.pattern_structure import IntervalPatternStructure
from src.ranking_metrics import METRIC_NAMES, score
from src.topk_selection import AbstentionRule, Ranking, two_stage_shortlist

TIE_DECIMALS = 12
Z95 = NormalDist().inv_cdf(0.975)
ORACLE_STRATEGIES = ("shared", "per_class", "per_class_split", "class_normalized", "two_stage", "all")
N_CASES = 60

# ============================================================================ oracle


class Oracle:
    """Slow, obviously-correct model of the documented semantics."""

    def __init__(self, X, y, ids=None):
        self.X = [[float(v) for v in row] for row in X]
        self.y = list(np.asarray(y).tolist())
        self.n, self.d = len(self.X), len(self.X[0])
        self.ids = list(range(self.n)) if ids is None else [int(i) for i in ids]
        self.classes = sorted(set(self.y))
        self.cidx = {c: i for i, c in enumerate(self.classes)}
        self.P = [sum(1 for v in self.y if v == c) for c in self.classes]
        self.ranges = [max(r[j] for r in self.X) - min(r[j] for r in self.X) for j in range(self.d)]

    def rel(self, width, j):
        """Width relative to the training range of feature j, clipped to [0, 1]."""
        if self.ranges[j] > 0:
            return min(1.0, max(0.0, width / self.ranges[j]))
        return 1.0 if width > 0 else 0.0

    def sources(self, q, dedup=True, max_rel_width=None):
        representative = {}  # distinct (description, class) -> its row with the smallest id
        for g in range(self.n):
            key = (tuple(self.X[g]), self.y[g])
            if key not in representative or self.ids[g] < self.ids[representative[key]]:
                representative[key] = g
        out = []
        for g in range(self.n):
            if dedup and representative[(tuple(self.X[g]), self.y[g])] != g:
                continue
            if max_rel_width is not None and any(
                self.rel(abs(self.X[g][j] - q[j]), j) > max_rel_width for j in range(self.d)
            ):
                continue
            out.append(g)
        return out

    def candidate(self, q, s):
        """Box of query and source, its supporters and opposers, counts and all 12 metrics."""
        lo = [min(q[j], self.X[s][j]) for j in range(self.d)]
        hi = [max(q[j], self.X[s][j]) for j in range(self.d)]
        c = self.y[s]
        sup, opp = [], []
        for g in range(self.n):
            if all(lo[j] <= self.X[g][j] <= hi[j] for j in range(self.d)):
                (sup if self.y[g] == c else opp).append(g)
        tp, fp = len(sup), len(opp)
        P, n, C = self.P[self.cidx[c]], self.n, len(self.classes)
        prior = P / n
        prec = tp / (tp + fp)
        loc = 1.0 - sum(self.rel(hi[j] - lo[j], j) for j in range(self.d)) / self.d
        gaps = []
        for j in range(self.d):
            cl_lo = min(self.X[g][j] for g in sup)
            cl_hi = max(self.X[g][j] for g in sup)
            gaps.append(max(0.0, cl_lo - q[j], q[j] - cl_hi))
        prox = 1.0 - sum(self.rel(gaps[j], j) for j in range(self.d)) / self.d
        cov = tp + fp
        p = tp / cov
        wil = (p + Z95**2 / (2 * cov) - Z95 * math.sqrt(p * (1 - p) / cov + Z95**2 / (4 * cov**2))) / (1 + Z95**2 / cov)
        exact_prior = Fraction(P, n)  # exact rationals: the certainty factor is 0 exactly at prior purity
        m_est = (tp + 2 * exact_prior) / (cov + 2)
        cert = float(max(Fraction(0), (m_est - exact_prior) / (1 - exact_prior)))
        metrics = {
            "precision": prec,
            "support": tp / P,
            "lift": prec / prior,
            "locality": loc,
            "qw_precision": prec * loc,
            "qwp_log_support": prec * loc * math.log(1 + tp),
            "laplace": (tp + 1) / (cov + C),
            "wilson": wil,
            "wracc": (cov / n) * (prec - prior),
            "proximity": prox,
            "certainty": cert,
            "graded_hypothesis": cert * prox,
        }
        return {
            "source": s, "id": self.ids[s], "c": self.cidx[c], "lo": lo, "hi": hi, "sup": sup, "opp": opp,
            "tp": tp, "fp": fp, "fn": P - tp, "tn": (n - P) - fp, "loc": loc, "metrics": metrics,
        }

    def candidates(self, q, dedup=True, max_rel_width=None):
        return [self.candidate(q, s) for s in self.sources(q, dedup, max_rel_width)]


def r12(v):
    return round(v, TIE_DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0


def o_rank(cands, scores, eligible):
    """Documented order: score, more supporters, fewer opposers, higher locality, smaller source id."""
    idx = [i for i in range(len(cands)) if eligible[i]]
    return sorted(idx, key=lambda i: (-r12(scores[i]), -cands[i]["tp"], cands[i]["fp"], -r12(cands[i]["loc"]),
                                      cands[i]["id"]))


def o_zscores(cands, scores, eligible, n_classes):
    """Per-class standardisation over eligible candidates; 0 when the class's scores are all tied."""
    z = [0.0] * len(cands)
    for c in range(n_classes):
        members = [i for i in range(len(cands)) if eligible[i] and cands[i]["c"] == c]
        if not members:
            continue
        vals = [scores[i] for i in members]
        if len({r12(v) for v in vals}) == 1:
            continue
        mean = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
        for i in members:
            z[i] = (scores[i] - mean) / sd
    return z


def o_shortlist(cands, m, n_classes):
    keep = set()
    for c in range(n_classes):
        members = sorted((i for i in range(len(cands)) if cands[i]["c"] == c),
                         key=lambda i: (-r12(cands[i]["loc"]), cands[i]["id"]))
        keep.update(members[:m])
    return keep


def o_select(strategy, k, order, cands, n_classes, shortlist=None):
    if strategy in ("all",):
        return list(order)
    if strategy in ("shared", "class_normalized"):
        return order[:k]
    if strategy == "two_stage":
        return [i for i in order if i in shortlist][:k]
    if strategy == "per_class":
        keep = set()
        for c in range(n_classes):
            keep.update([i for i in order if cands[i]["c"] == c][:k])
        return [i for i in order if i in keep]
    if strategy == "per_class_split":
        quota = k // n_classes
        keep = set()
        for c in range(n_classes):
            keep.update([i for i in order if cands[i]["c"] == c][:quota])
        for i in order:
            if len(keep) >= min(k, len(order)):
                break
            keep.add(i)
        return [i for i in order if i in keep]
    raise AssertionError(strategy)


def o_vote(retained, scores, cands, priors, mode, normalize, rule=None):
    """Returns (class index or None, weights, margin)."""
    C = len(priors)
    if not retained:
        if rule is not None:
            return None, [0.0] * C, 0.0
        return max(range(C), key=lambda c: (priors[c], -c)), [0.0] * C, 0.0
    w = [0.0] * C
    cnt = [0] * C
    for i in retained:
        w[cands[i]["c"]] += max(scores[i], 0.0) if mode == "weighted" else 1.0
        cnt[cands[i]["c"]] += 1
    if normalize:
        w = [w[c] / max(cnt[c], 1) for c in range(C)]
    best = max(r12(v) for v in w)
    tied = [c for c in range(C) if r12(w[c]) == best]
    winner = tied[0] if len(tied) == 1 else next(cands[i]["c"] for i in retained if cands[i]["c"] in tied)
    second = max([r12(w[c]) for c in range(C) if c != winner], default=0.0)  # rounded like the winner test
    top = r12(w[winner])
    margin = (top - second) / (top + second) if top + second > 0 else 0.0
    if rule is not None:
        if rule.min_score is not None and max(scores[i] for i in retained) < rule.min_score:
            return None, w, margin
        if rule.min_margin is not None and margin < rule.min_margin:
            return None, w, margin
    return winner, w, margin


def o_decide(oracle, cands, metric, strategy, k, mode, min_support, m=3, rule=None):
    scores = [c["metrics"][metric] for c in cands]
    eligible = [c["tp"] >= min_support for c in cands]
    C = len(oracle.classes)
    if strategy == "class_normalized":
        scores = o_zscores(cands, scores, eligible, C)
    order = o_rank(cands, scores, eligible)
    shortlist = o_shortlist(cands, m, C) if strategy == "two_stage" else None
    retained = o_select(strategy, k, order, cands, C, shortlist)
    priors = [p / oracle.n for p in oracle.P]
    # the unpruned reference is a mean score per class when weighted and a plain headcount when counting
    winner, w, margin = o_vote(retained, scores, cands, priors, mode, strategy == "all" and mode == "weighted", rule)
    return retained, winner, w, margin


# ============================================================================ random cases


def make_case(i):
    """Small randomised context and queries; seeds derive from SEED."""
    r = rng(SEED, 9001, i)
    tiny = i % 3 == 0
    n = int(r.integers(2, 11)) if tiny else int(r.choice([20, 37, 64, 65]))
    d = int(r.integers(1, 7))
    kind = i % 5
    if kind == 0:
        X = r.integers(0, 3, size=(n, d)).astype(float)  # coarse integer grid: heavy ties
    elif kind == 1:
        X = np.round(r.normal(size=(n, d)), 1)  # decimal grid with negative values
    elif kind == 2:
        X = r.integers(-5, 6, size=(n, d)).astype(float)
        X[:, 0] = 7.0  # constant feature
    elif kind == 3:
        X = np.round(r.uniform(-1, 1, size=(n, d)) * 4) / 4
    else:
        X = np.round(r.normal(size=(n, d)) * 3)
    n_classes = 3 if i % 7 == 6 else 2
    minority = 0.15 if i % 4 == 1 else 0.5
    probs = [1 - minority, minority] if n_classes == 2 else [0.5, 0.3, 0.2]
    y = r.choice(n_classes, size=n, p=probs)
    y[: n_classes] = np.arange(n_classes)[: min(n, n_classes)]  # every class present
    if n >= 6:
        X[n - 1] = X[0]  # duplicate with the same label
        y[n - 1] = y[0]
        X[n - 2] = X[1]  # duplicate with a conflicting label
        y[n - 2] = (y[1] + 1) % n_classes
    if i % 2:
        y = np.where(y == 1, 5, y)  # non-contiguous labels
    ids = r.permutation(n) * 10 + 3  # identifiers not in row order
    lo, hi = X.min(axis=0), X.max(axis=0)
    queries = [
        X[int(r.integers(n))].copy(),  # equal to a training object
        np.round(r.uniform(lo - 0.5, hi + 0.5), 1),
        hi + 1.0,  # outside the training range
        np.round(X[int(r.integers(n))] + r.choice([-0.5, 0, 0.5], size=d), 2),
    ]
    return X, y, ids, queries


CASES = [make_case(i) for i in range(N_CASES)]


# ============================================================================ tests: candidates and counts


@pytest.mark.parametrize("case", range(N_CASES))
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("dedup", [True, False])
@pytest.mark.parametrize("max_rel_width", [None, 0.4])
def test_candidates_and_counts_match_oracle(case, backend, dedup, max_rel_width):
    X, y, ids, queries = CASES[case]
    oracle, ctx = Oracle(X, y, ids), IntervalContext(X, y, ids=ids)
    for q in queries:
        want = oracle.candidates(q.tolist(), dedup, max_rel_width)
        cs = generate_candidates(ctx, q, backend=backend, deduplicate=dedup, max_rel_width=max_rel_width)
        assert cs.source.tolist() == [c["source"] for c in want]
        for i, c in enumerate(want):
            assert cs.lo[i].tolist() == c["lo"] and cs.hi[i].tolist() == c["hi"]
            assert (cs.tp[i], cs.fp[i], cs.fn[i], cs.tn[i]) == (c["tp"], c["fp"], c["fn"], c["tn"])
            assert cs.supporters(i).tolist() == [oracle.ids[g] for g in c["sup"]]
            assert cs.opposers(i).tolist() == [oracle.ids[g] for g in c["opp"]]


@pytest.mark.parametrize("case", range(0, N_CASES, 3))
def test_generic_path_matches_oracle(case):
    X, y, ids, queries = CASES[case]
    oracle, ps = Oracle(X, y, ids), IntervalPatternStructure()
    descriptions = [ps.delta(row) for row in X]
    for q in queries:
        got = generate_candidates_generic(ps, ps.delta(q), descriptions, list(y))
        want = oracle.candidates(q.tolist(), dedup=False)
        assert [(c.supporters, c.opposers) for c in got] == [(tuple(w["sup"]), tuple(w["opp"])) for w in want]


@pytest.mark.parametrize("case", range(N_CASES))
def test_all_metrics_match_oracle(case):
    X, y, ids, queries = CASES[case]
    oracle, ctx = Oracle(X, y, ids), IntervalContext(X, y, ids=ids)
    for q in queries:
        want = oracle.candidates(q.tolist())
        cs = generate_candidates(ctx, q)
        for metric in METRIC_NAMES:
            expected = [c["metrics"][metric] for c in want]
            np.testing.assert_allclose(score(cs, metric), expected, rtol=1e-12, atol=1e-12, err_msg=metric)


# ============================================================================ tests: ranking, selection, vote


def _decide_case(case, dedup, min_support, strategies=ORACLE_STRATEGIES):
    X, y, ids, queries = CASES[case]
    oracle, ctx = Oracle(X, y, ids), IntervalContext(X, y, ids=ids)
    failures = []
    for qi, q in enumerate(queries):
        want_cands = oracle.candidates(q.tolist(), dedup)
        cs = generate_candidates(ctx, q, deduplicate=dedup)
        eligible = cs.tp >= min_support if min_support > 1 else None
        shortlist = two_stage_shortlist(cs, 3)
        for metric in METRIC_NAMES:
            ranking = Ranking(cs, score(cs, metric), eligible)
            for strategy in strategies:
                for k in (1, 2, 3, 5, 200):
                    for mode in ("weighted", "count"):
                        retained, _, v = ranking.decide(strategy, k, shortlist=shortlist, mode=mode)
                        o_ret, o_win, o_w, o_margin = o_decide(oracle, want_cands, metric, strategy, k, mode,
                                                               min_support)
                        got = (cs.source[retained].tolist(), v.label_idx)
                        exp = ([want_cands[i]["source"] for i in o_ret], o_win)
                        if got != exp or not np.allclose(v.weights, o_w, atol=1e-9):
                            failures.append((qi, metric, strategy, k, mode, got, exp))
    return failures


@pytest.mark.parametrize("case", range(N_CASES))
@pytest.mark.parametrize("dedup", [True, False])
@pytest.mark.parametrize("min_support", [1, 2])
def test_ranking_selection_vote_match_oracle(case, dedup, min_support):
    strategies = tuple(s for s in ORACLE_STRATEGIES if s != "class_normalized")
    failures = _decide_case(case, dedup, min_support, strategies)
    assert not failures, f"{len(failures)} mismatches, first: {failures[:3]}"


@pytest.mark.parametrize("case", range(N_CASES))
@pytest.mark.parametrize("dedup", [True, False])
@pytest.mark.parametrize("min_support", [1, 2])
def test_class_normalized_matches_oracle(case, dedup, min_support):
    """Separate from the test above: class_normalized has a known defect (equal scores get z = +-1)."""
    failures = _decide_case(case, dedup, min_support, ("class_normalized",))
    assert not failures, f"{len(failures)} mismatches, first: {failures[:3]}"


@pytest.mark.parametrize("case", range(0, N_CASES, 2))
def test_abstention_matches_oracle(case):
    X, y, ids, queries = CASES[case]
    oracle, ctx = Oracle(X, y, ids), IntervalContext(X, y, ids=ids)
    rules = [AbstentionRule(min_score=0.6), AbstentionRule(min_margin=0.3), AbstentionRule(0.5, 0.5)]
    for q in queries:
        want_cands = oracle.candidates(q.tolist())
        cs = generate_candidates(ctx, q)
        for metric in ("precision", "wilson", "graded_hypothesis"):
            ranking = Ranking(cs, score(cs, metric))
            for strategy in ("shared", "per_class", "all"):
                for rule in rules:
                    _, _, v = ranking.decide(strategy, 3, abstention=rule)
                    _, o_win, _, o_margin = o_decide(oracle, want_cands, metric, strategy, 3, "weighted", 1,
                                                     rule=rule)
                    assert v.label_idx == o_win, (metric, strategy, rule)
                    assert v.margin == pytest.approx(o_margin, abs=1e-12)


def test_no_candidate_abstains_or_falls_back_to_prior():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 1, 1, 0])
    clf = LazyTopKClassifier("precision", "shared", 1, max_rel_width=0.1).fit(X, y)
    pred = clf.predict_one([10.0])
    assert pred.n_generated == 0 and pred.label == 0 and pred.reason == "fallback-prior"
    clf.abstention = AbstentionRule(min_score=0.0)
    assert clf.predict_one([10.0]).abstained


# ============================================================================ tests: end to end


@pytest.mark.parametrize("case", range(0, N_CASES, 4))
def test_classifier_end_to_end_matches_oracle(case):
    X, y, ids, queries = CASES[case]
    oracle = Oracle(X, y, ids)
    for metric in ("qw_precision", "certainty", "lift"):
        for strategy in ORACLE_STRATEGIES:
            for mrw, ms in ((None, 1), (0.5, 2)):
                clf = LazyTopKClassifier(metric, strategy, 3, max_rel_width=mrw, min_support=ms, two_stage_m=3)
                clf.fit(X, y, ids=ids)
                for q in queries:
                    cands = oracle.candidates(q.tolist(), True, mrw)
                    _, o_win, _, _ = o_decide(oracle, cands, metric, strategy, 3, "weighted", ms)
                    pred = clf.predict_one(q)
                    expected = oracle.classes[o_win]
                    assert pred.label == expected, (metric, strategy, mrw, ms, q.tolist())


@pytest.mark.parametrize("case", range(0, N_CASES, 5))
@pytest.mark.parametrize(
    "mrw, ms, mode, dedup",
    [(None, 1, "weighted", True), (0.5, 1, "weighted", True), (None, 3, "weighted", True), (0.6, 2, "count", False)],
)
def test_evaluate_grid_equals_classifier(case, mrw, ms, mode, dedup):
    X, y, ids, queries = CASES[case]
    ctx = IntervalContext(X, y, ids=ids)
    strategies = ("shared", "per_class", "per_class_split", "class_normalized", "two_stage", "random", "all")
    grid = evaluate_grid(ctx, queries, metrics=METRIC_NAMES, strategies=strategies, ks=(1, 3, 5),
                         max_rel_width=mrw, min_support=ms, two_stage_m=2, vote_mode=mode, deduplicate=dedup)
    for metric, strategy, k in grid.keys:
        clf = LazyTopKClassifier(metric, strategy, max(k, 1), max_rel_width=mrw, min_support=ms, two_stage_m=2,
                                 vote=mode, deduplicate=dedup)
        clf.fit(X, y, ids=ids)
        for i, q in enumerate(queries):
            pred = clf.predict_one(q, query_key=i)
            assert grid.labels[(metric, strategy, k)][i] == pred.label, (metric, strategy, k, i)
            assert grid.n_retained[(metric, strategy, k)][i] == pred.n_retained, (metric, strategy, k, i)


# ============================================================================ tests: classification scores


@pytest.mark.parametrize("seed", range(30))
def test_classification_scores_match_sklearn(seed):
    r = rng(SEED, 77, seed)
    n = int(r.integers(1, 40))
    y_true = r.integers(0, 2, size=n)
    y_pred = r.integers(0, 2, size=n) if seed % 3 else np.zeros(n, dtype=int)
    got = classification_scores(y_true, y_pred)
    assert got["accuracy"] == pytest.approx(accuracy_score(y_true, y_pred))
    for name, fn in (("precision", precision_score), ("recall", recall_score), ("f1", f1_score)):
        assert got[name] == pytest.approx(fn(y_true, y_pred, pos_label=1, zero_division=0)), name
    assert got["abstention_rate"] == 0.0


def test_classification_scores_count_abstained_positive_as_false_negative():
    got = classification_scores([1, 1, 0], [1, ABSTAIN, 0])
    assert (got["recall"], got["precision"], got["abstention_rate"]) == (0.5, 1.0, pytest.approx(1 / 3))


# ============================================================================ targeted reproductions


def test_class_normalized_treats_float_noise_ties_as_tied():
    """Mathematically equal locality scores differ by one ulp; their z-scores must be 0, not +-1.

    Both class-0 boxes have relative widths {0.1, 0.2, 0.3} in a different
    feature order, so locality is 0.8 for both; the documented rule gives z = 0
    for a class whose scores are all equal.
    """
    X = np.array([[0.1, 0.2, 0.3], [0.3, 0.2, 0.1], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    y = np.array([0, 0, 1, 1])
    cs = generate_candidates(IntervalContext(X, y), [0.0, 0.0, 0.0])
    loc = score(cs, "locality")
    assert round(loc[0], 12) == round(loc[1], 12)
    z, _ = Ranking(cs, loc).normalized
    assert z[0] == 0.0 and z[1] == 0.0, z


def test_class_normalized_prediction_does_not_depend_on_rounding_noise():
    """Smallest flip found by search. Class-0 boxes have wracc 1/8 and 3/4 * (2/3 - 1/2) = 1/8: tied, so z = 0.

    Class 1 has wracc 0 and -1/8, so z = +1 and -1 and the class-1 candidate (source 2) is the top-1.
    """
    X = np.array([[2.0], [0.0], [3.0], [0.0]])
    y = np.array([0, 0, 1, 1])
    pred = LazyTopKClassifier("wracc", "class_normalized", 1).fit(X, y).predict_one([2.0])
    assert pred.candidates.source[pred.retained].tolist() == [2]
    assert pred.label == 1


def test_certainty_is_zero_for_a_box_only_as_pure_as_the_prior():
    """Documented: certainty is 0 at prior purity. tp=1, fp=49, P_c=1, n=50 gives precision = prior = 1/50.

    A tiny positive value instead of 0 makes the vote margin 1.0 ("decisive") instead of 0.
    """
    X = np.arange(50.0)[:, None]
    y = np.zeros(50, dtype=int)
    y[0] = 1
    cs = generate_candidates(IntervalContext(X, y), [49.0])
    i = int(np.flatnonzero(cs.source == 0)[0])
    assert (cs.tp[i], cs.fp[i]) == (1, 49)
    assert score(cs, "certainty")[i] == 0.0
    only_this = cs.source == 0
    _, _, v = Ranking(cs, score(cs, "certainty"), only_this).decide("shared", 1)
    assert v.margin == 0.0


def test_certainty_is_finite_for_a_single_class_context():
    """With one class, N_c = 0; scores must not be NaN, which would make ranking and voting meaningless."""
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([1, 1, 1])
    cs = generate_candidates(IntervalContext(X, y), [1.0])
    for metric in METRIC_NAMES:
        assert np.isfinite(score(cs, metric)).all(), metric
