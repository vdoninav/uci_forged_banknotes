"""Core invariants: meet axioms, backend agreement, metrics, selection, voting."""
import numpy as np
import pytest

from src.candidate_generation import (
    BACKENDS,
    IntervalContext,
    generate_candidates,
    generate_candidates_generic,
    nearest_sources_per_class,
)
from src.config import ABSTAIN, rng
from src.evaluation import classification_scores
from src.descriptions import IntervalDescription
from src.lazy_classifier import RULES, LazyTopKClassifier, evaluate_grid
from src.pattern_structure import IntervalPatternStructure, SetPatternStructure
from src.ranking_metrics import METRIC_NAMES, score
from src.topk_selection import (
    STRATEGIES,
    AbstentionRule,
    Ranking,
    accepted_share_vote,
    class_zscores,
    classical_rule_vote,
    draw_pool,
    random_draw,
    rank_order,
    select,
    two_stage_shortlist,
    vote,
)


def make_data(seed=0, n=120, d=4, duplicates=6):
    """Two overlapping classes on a coarse grid, so ties and duplicate rows occur."""
    r = np.random.default_rng(seed)
    y = r.integers(0, 2, size=n)
    X = np.round(r.normal(size=(n, d)) + y[:, None] * 1.2, 1)
    X[:duplicates] = X[duplicates : 2 * duplicates]  # exact duplicate descriptions
    y[: duplicates // 2] = y[duplicates : duplicates + duplicates // 2]  # some with the same label
    return X, y


# ---------------------------------------------------------------- pattern structures


@pytest.mark.parametrize(
    "structure, a, b, c",
    [
        (IntervalPatternStructure(), (1.0, 5.0), (3.0, 2.0), (0.0, 9.0)),
        (SetPatternStructure(), {"a", "b", "c"}, {"b", "c", "d"}, {"c", "e"}),
    ],
)
def test_meet_is_a_semilattice_operation(structure, a, b, c):
    a, b, c = structure.delta(a), structure.delta(b), structure.delta(c)
    assert structure.meet(a, a) == a
    assert structure.meet(a, b) == structure.meet(b, a)
    assert structure.meet(structure.meet(a, b), c) == structure.meet(a, structure.meet(b, c))
    # the meet generalises both operands, hence covers both objects
    assert structure.subsumes(structure.meet(a, b), a)
    assert structure.subsumes(structure.meet(a, b), b)


def test_set_structure_runs_the_same_lazy_scheme():
    structure = SetPatternStructure()
    train = [structure.delta(s) for s in ({"a", "b", "c"}, {"a", "b"}, {"a", "d"}, {"c", "d"})]
    labels = ["+", "+", "-", "-"]
    candidates = generate_candidates_generic(structure, structure.delta({"a", "b", "d"}), train, labels)
    assert candidates[0].pattern == frozenset({"a", "b"})
    assert candidates[0].supporters == (0, 1) and candidates[0].opposers == ()
    assert candidates[2].pattern == frozenset({"a", "d"})
    assert candidates[2].supporters == (2,) and candidates[2].opposers == ()
    assert candidates[3].pattern == frozenset({"d"})
    assert candidates[3].supporters == (2, 3) and candidates[3].opposers == ()


# ---------------------------------------------------------------- coverage


def test_backends_and_generic_path_agree():
    X, y = make_data()
    context = IntervalContext(X, y)
    structure = IntervalPatternStructure()
    descriptions = [structure.delta(row) for row in X]
    queries = np.round(np.random.default_rng(1).normal(size=(8, X.shape[1])) + 0.6, 1)
    for query in queries:
        sets = {b: generate_candidates(context, query, backend=b, deduplicate=False) for b in BACKENDS}
        generic = generate_candidates_generic(structure, structure.delta(query), descriptions, list(y))
        reference = sets["naive"]
        assert reference.tp.tolist() == [c.tp for c in generic]
        assert reference.fp.tolist() == [c.fp for c in generic]
        for backend in ("numpy", "bitset"):
            assert np.array_equal(sets[backend].tp, reference.tp)
            assert np.array_equal(sets[backend].fp, reference.fp)
            assert np.array_equal(sets[backend].mask, reference.mask)
        assert (reference.tp >= 1).all()  # the source always supports its own candidate
        assert np.array_equal(reference.tp + reference.fn, reference.class_size)
        assert np.array_equal(reference.tp + reference.fp + reference.fn + reference.tn, np.full(len(reference), context.n))


def test_deduplication_keeps_one_source_per_description_and_class():
    X, y = make_data()
    context = IntervalContext(X, y)
    full = generate_candidates(context, X[40] + 0.05, deduplicate=False)
    unique = generate_candidates(context, X[40] + 0.05)
    assert len(unique) < len(full) == context.n
    assert unique.multiplicity.sum() == context.n
    keyed = {tuple(row) for row in np.column_stack([unique.lo, unique.hi, unique.label_idx])}
    assert len(keyed) == len(unique)  # no two candidates share box and class


def test_width_constraint_filters_before_coverage():
    X, y = make_data()
    context = IntervalContext(X, y)
    query = X[10] + 0.05
    wide = generate_candidates(context, query)
    narrow = generate_candidates(context, query, max_rel_width=0.25)
    assert 0 < len(narrow) < len(wide)
    assert (narrow.relative_widths <= 0.25).all()
    kept = np.isin(wide.source, narrow.source)
    assert np.array_equal(wide.tp[kept], narrow.tp) and np.array_equal(wide.fp[kept], narrow.fp)


def test_closure_gaps_describe_the_supporters_bounding_box():
    X, y = make_data()
    context = IntervalContext(X, y)
    cs = generate_candidates(context, X[7] + 0.05)
    for i in range(0, len(cs), 9):
        closure = cs.closure_box(i)
        direction = np.where(cs.query >= context.X[cs.source[i]], 1.0, -1.0)
        towards_query = np.where(direction > 0, closure.hi, closure.lo)
        assert np.allclose(np.abs(cs.query - towards_query), cs.closure_gaps[i])
        assert (cs.closure_gaps[i] <= cs.widths[i] + 1e-12).all()
    assert ((cs.proximity >= cs.locality - 1e-12) & (cs.proximity <= 1.0)).all()
    # a closed, unfalsified, supported candidate is exactly a strict hypothesis covering the query
    strict = cs.strict_hypothesis()
    for i in np.flatnonzero(strict):
        assert cs.closure_box(i) == cs.box(i) and cs.fp[i] == 0 and cs.tp[i] >= 2


# ---------------------------------------------------------------- metrics and selection


def test_metric_values_on_a_hand_checked_candidate():
    # 4 objects of class 1 and 2 of class 0 on a line; query 2.5, source 0.0 (class 1)
    X = np.array([[0.0], [1.0], [2.0], [3.0], [1.5], [10.0]])
    y = np.array([1, 1, 1, 1, 0, 0])
    cs = generate_candidates(IntervalContext(X, y), [2.5])
    (i,) = np.flatnonzero(cs.source_ids == 0)  # box [0, 2.5]: supporters 0, 1, 2; opposer 4
    assert (cs.tp[i], cs.fp[i], cs.fn[i], cs.tn[i]) == (3, 1, 1, 1)
    assert score(cs, "precision")[i] == pytest.approx(0.75)
    assert score(cs, "support")[i] == pytest.approx(0.75)
    assert score(cs, "lift")[i] == pytest.approx(0.75 / (4 / 6))
    assert score(cs, "locality")[i] == pytest.approx(1 - 2.5 / 10)
    assert score(cs, "qw_precision")[i] == pytest.approx(0.75 * 0.75)
    assert score(cs, "qwp_log_support")[i] == pytest.approx(0.75 * 0.75 * np.log(4))
    assert score(cs, "laplace")[i] == pytest.approx(4 / 6)
    assert score(cs, "wracc")[i] == pytest.approx(4 / 6 * (0.75 - 4 / 6))
    assert 0 < score(cs, "wilson")[i] < 0.75
    # nearest supporter towards the query is 2.0, so the closure gap is 0.5 of range 10
    assert score(cs, "proximity")[i] == pytest.approx(0.95)
    # certainty: odds P_c / N_c = 4 / 2, so max(0, 3 - 1 * 2) / (3 + 1 + 2)
    assert score(cs, "certainty")[i] == pytest.approx(1 / 6)
    assert score(cs, "graded_hypothesis")[i] == pytest.approx(1 / 6 * 0.95)
    # a pure candidate of the same context: source 3.0 gives box [2.5, 3] with one supporter
    (j,) = np.flatnonzero(cs.source_ids == 3)
    assert (cs.tp[j], cs.fp[j]) == (1, 0) and score(cs, "certainty")[j] == pytest.approx(1 / 3)


def test_ranking_is_independent_of_training_row_order():
    X, y = make_data()
    ids = np.arange(len(y))
    perm = np.random.default_rng(3).permutation(len(y))
    query = X[20] + 0.05
    a = generate_candidates(IntervalContext(X, y, ids=ids), query, deduplicate=False)
    b = generate_candidates(IntervalContext(X[perm], y[perm], ids=ids[perm]), query, deduplicate=False)
    for metric in METRIC_NAMES:
        top_a = a.source_ids[rank_order(a, score(a, metric))]
        top_b = b.source_ids[rank_order(b, score(b, metric))]
        assert np.array_equal(top_a, top_b), metric


def test_selection_strategies_respect_their_budgets():
    X, y = make_data()
    context = IntervalContext(X, y)
    cs = generate_candidates(context, X[33] + 0.05)
    scores = score(cs, "qw_precision")
    order = rank_order(cs, scores)
    shortlist = two_stage_shortlist(cs, 20)
    for k in (1, 3, 5, 10):
        picks = {
            s: select(
                s, k, order, cs.label_idx, 2, draw=random_draw(draw_pool(cs), k, rng(1, 2, k)), shortlist=shortlist
            )
            for s in STRATEGIES
        }
        assert np.array_equal(picks["shared"], order[:k])
        assert len(picks["per_class"]) == 2 * k
        assert np.bincount(cs.label_idx[picks["per_class"]]).tolist() == [k, k]
        assert len(picks["per_class_split"]) == k
        assert np.bincount(cs.label_idx[picks["per_class_split"]], minlength=2).min() >= k // 2
        assert len(picks["two_stage"]) == k and shortlist[picks["two_stage"]].all()
        assert len(picks["random"]) == k and len(set(picks["random"].tolist())) == k
        assert np.array_equal(picks["all"], order)
        rank_position = np.argsort(order)  # candidate index -> position in the ranking
        for name, chosen in picks.items():  # every strategy returns candidates in ranking order
            assert (np.diff(rank_position[chosen]) > 0).all(), name
    assert np.array_equal(select("per_class_split", 1, order, cs.label_idx, 2), order[:1])
    assert shortlist.sum() == 40


def test_two_stage_with_one_criterion_would_equal_the_shared_pool():
    """Why stage 1 uses locality: filtering per class by the ranking metric itself changes nothing.

    Any candidate in the shared top-k is in the top-k of its own class, hence in
    its class's top-m for m >= k. So "top-m per class, then shared top-k" by one
    and the same score is the shared top-k.
    """
    X, y = make_data()
    cs = generate_candidates(IntervalContext(X, y), X[33] + 0.05)
    for metric in ("precision", "qw_precision", "wilson"):
        order = rank_order(cs, score(cs, metric))
        labels = cs.label_idx[order]
        for m, k in ((20, 10), (10, 10), (5, 3)):
            same_metric_shortlist = np.zeros(len(cs), dtype=bool)
            for c in range(2):
                same_metric_shortlist[order[labels == c][:m]] = True
            literal = select("two_stage", k, order, cs.label_idx, 2, shortlist=same_metric_shortlist)
            assert np.array_equal(literal, order[:k])


def test_class_normalized_standardises_scores_inside_each_class():
    X, y = make_data()
    cs = generate_candidates(IntervalContext(X, y), X[33] + 0.05)
    scores = score(cs, "wilson")
    z = class_zscores(scores, cs.label_idx, 2)
    for c in range(2):
        assert z[cs.label_idx == c].mean() == pytest.approx(0.0, abs=1e-9)
        assert z[cs.label_idx == c].std() == pytest.approx(1.0)
    ranking = Ranking(cs, scores)
    retained, decision_scores, decision = ranking.decide("class_normalized", 5)
    assert np.array_equal(decision_scores, z) and len(retained) == 5
    assert np.array_equal(retained, rank_order(cs, z)[:5])
    assert decision.weights.sum() == pytest.approx(np.maximum(z[retained], 0).sum())
    # a class whose scores are all equal carries no information: its z-scores are 0
    assert not class_zscores(np.ones(len(cs)), cs.label_idx, 2).any()


def test_vote_tie_breaking_and_abstention():
    label_idx = np.array([0, 1, 1, 0])
    scores = np.array([0.9, 0.5, 0.4, 0.2])
    priors = np.array([0.4, 0.6])
    # weighted: class 0 has 1.1, class 1 has 0.9
    v = vote(np.arange(4), scores, label_idx, priors)
    assert v.label_idx == 0 and v.weights.tolist() == pytest.approx([1.1, 0.9]) and v.margin == pytest.approx(0.1)
    # count vote ties 2:2 -> the class of the highest-ranked retained candidate wins
    assert vote(np.arange(4), scores, label_idx, priors, mode="count").label_idx == 0
    assert vote(np.array([1, 0, 3, 2]), scores, label_idx, priors, mode="count").label_idx == 1
    # equal weights: again the first retained candidate decides, whatever the priors
    assert vote(np.array([0, 1]), np.array([0.5, 0.5]), np.array([0, 1]), priors).label_idx == 0
    assert vote(np.array([1, 0]), np.array([0.5, 0.5]), np.array([0, 1]), priors).label_idx == 1
    # all weights zero (negative scores): still decided by the ranking, margin 0
    negative = vote(np.array([1, 0]), np.array([-0.2, -0.1]), np.array([0, 1]), priors)
    assert negative.label_idx == 1 and negative.margin == 0.0
    # no candidates: prior fallback, or abstention when a rule is set
    assert vote(np.array([], dtype=int), scores, label_idx, priors).reason == "fallback-prior"
    assert vote(np.array([], dtype=int), scores, label_idx, priors, abstention=AbstentionRule()).abstained
    assert vote(np.arange(4), scores, label_idx, priors, abstention=AbstentionRule(min_score=0.95)).reason == "weak"
    assert (
        vote(np.arange(4), scores, label_idx, priors, abstention=AbstentionRule(min_margin=0.2)).reason
        == "contradictory"
    )
    assert not vote(np.arange(4), scores, label_idx, priors, abstention=AbstentionRule(0.5, 0.05)).abstained


# ---------------------------------------------------------------- classifier and grid


def test_grid_matches_the_classifier_for_every_configuration():
    X, y = make_data(n=90)
    Xq = np.round(np.random.default_rng(5).normal(size=(12, 4)) + 0.6, 1)
    context = IntervalContext(X, y)
    result = evaluate_grid(context, Xq, seed=7)
    assert len(result.keys) == len(METRIC_NAMES) * (6 * 4 + 1) == 300
    for metric, strategy, k in result.keys:
        clf = LazyTopKClassifier(metric, strategy, k or 1, seed=7).fit(X, y)
        assert np.array_equal(clf.predict(Xq), result.labels[(metric, strategy, k)]), (metric, strategy, k)
    assert (result.n_retained[("precision", "shared", 5)] == 5).all()
    assert (result.n_retained[("precision", "per_class", 5)] == 10).all()
    assert (result.n_generated == len(context.unique_sources)).all()


def test_two_stage_computes_coverage_only_for_the_shortlist():
    X, y = make_data()
    clf = LazyTopKClassifier("qw_precision", "two_stage", 5, two_stage_m=10).fit(X, y)
    prediction = clf.predict_one(X[3] + 0.05)
    assert prediction.n_generated == 20 and prediction.n_retained == 5
    shortlist = nearest_sources_per_class(clf.context_, X[3] + 0.05, 10)
    assert np.array_equal(np.sort(prediction.candidates.source), shortlist)


def test_explanation_is_consistent_with_the_prediction():
    X, y = make_data()
    clf = LazyTopKClassifier("graded_hypothesis", "shared", 3).fit(X, y, feature_names=("a", "b", "c", "d"))
    query = X[15] + 0.05
    explanation = clf.explain(query)
    assert explanation["predicted"] == clf.predict(query[None, :])[0]
    assert [row["rank"] for row in explanation["candidates"]] == [1, 2, 3]
    for row in explanation["candidates"]:
        assert row["tp"] == len(row["supporter_ids"]) and row["fp"] == len(row["opposer_ids"])
        assert row["box"].contains(query) and row["source_id"] in row["supporter_ids"]
        assert row["precision"] == pytest.approx(row["tp"] / (row["tp"] + row["fp"]))
        assert set(row["intervals"]) == {"a", "b", "c", "d"}


def test_scores_count_abstentions_as_errors():
    y_true = np.array([1, 1, 1, 0, 0, 0])
    y_pred = np.array([1, ABSTAIN, 0, 0, ABSTAIN, 1])
    s = classification_scores(y_true, y_pred)
    assert s["accuracy"] == pytest.approx(2 / 6) and s["abstention_rate"] == pytest.approx(2 / 6)
    assert s["precision"] == pytest.approx(0.5) and s["recall"] == pytest.approx(1 / 3)
    assert s["f1"] == pytest.approx(2 * 1 / (2 * 1 + 1 + 2))
    assert s["accuracy_answered"] == pytest.approx(0.5) and s["f1_answered"] == pytest.approx(0.5)


def test_random_draws_are_shared_by_metrics_and_reproduce_single_seed_runs():
    """One pass over several seeds equals separate passes; a draw retains the same candidates for every metric."""
    X, y = make_data()
    context = IntervalContext(X, y)
    queries = X[:12] + 0.05
    seeds = (11, 22, 33)
    metrics = ("precision", "locality", "graded_hypothesis")
    together = evaluate_grid(context, queries, metrics=metrics, strategies=("random",), ks=(1, 3), random_seeds=seeds)
    for d, seed in enumerate(seeds):
        alone = evaluate_grid(context, queries, metrics=metrics, strategies=("random",), ks=(1, 3), seed=seed)
        for key in alone.keys:
            assert np.array_equal(together.draw_labels[key][d], alone.labels[key]), (seed, key)
    for key in together.keys:
        assert np.array_equal(together.labels[key], together.draw_labels[key][0])
    cs = generate_candidates(context, queries[0])
    retained = {
        tuple(sorted(Ranking(cs, score(cs, m)).decide("random", 3, rng=rng(11, 0, 3))[0].tolist())) for m in metrics
    }
    assert len(retained) == 1


def test_rules_without_ranking_in_the_grid_match_the_vote_functions():
    X, y = make_data()
    context = IntervalContext(X, y)
    queries = X[:20] + 0.05
    result = evaluate_grid(context, queries, metrics=("precision",), strategies=("shared",), ks=(1,))
    votes = {"classical": classical_rule_vote, "accepted_share": accepted_share_vote}
    assert tuple(votes) == RULES
    seen = set()
    for i, query in enumerate(queries):
        cs = generate_candidates(context, query)
        accepted = cs.accepted(2)
        assert result.accepted_per_class[i].tolist() == np.bincount(cs.label_idx[accepted], minlength=2).tolist()
        for rule, func in votes.items():
            decision = func(cs, 2)
            expected = ABSTAIN if decision.abstained else context.classes[decision.label_idx]
            assert result.rule_labels[rule][i] == expected
        classical = votes["classical"](cs, 2)
        both = (result.accepted_per_class[i] > 0).all()
        assert (classical.reason == "contradictory") == both  # contradictory evidence is never classified
        seen.add(classical.reason)
    assert "contradictory" in seen  # the case under test occurs in this data


def test_width_constraint_drops_boxes_wider_than_the_training_range():
    context = IntervalContext(np.array([[0.0], [1.0], [2.0]]), np.array([0, 0, 1]))
    far = np.array([5.0])  # outside the training range [0, 2]: every box is at least 1.5 ranges wide
    assert len(generate_candidates(context, far, max_rel_width=1.0)) == 0
    assert len(generate_candidates(context, far)) == 3
    inside = generate_candidates(context, np.array([1.0]), max_rel_width=0.5)
    assert inside.source.tolist() == [0, 1, 2]  # widths 1, 0, 1 of range 2
    assert np.all(inside.locality >= 0) and np.all(generate_candidates(context, far).locality == 0)


def test_interval_bounds_must_be_ordered_numbers():
    with pytest.raises(ValueError):
        IntervalDescription((float("nan"),), (0.0,))
    with pytest.raises(ValueError):
        IntervalDescription((1.0,), (0.0,))
