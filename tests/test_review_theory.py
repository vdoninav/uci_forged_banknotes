"""Independent review of the method core against pattern-structure theory and README.md.

Every expected value here is derived by hand or by brute force from the
definitions (README "Candidate Generation", interval pattern structures, JSM
hypotheses), never copied from the output of the production code. Brute-force
references use only ``IntervalPatternStructure.meet`` / ``meet_all`` and plain
point-in-box checks.
"""
import itertools

import numpy as np
import pytest

from src.candidate_generation import BACKENDS, IntervalContext, generate_candidates, generate_candidates_generic
from src.config import SEED, rng
from src.descriptions import IntervalDescription
from src.pattern_structure import IntervalPatternStructure, SetPatternStructure
from src.ranking_metrics import CERTAINTY_M, certainty, graded_hypothesis, precision
from src.topk_selection import accepted_share_vote, classical_rule_vote

INTERVALS = IntervalPatternStructure()
SETS = SetPatternStructure()


def grid_data(key: int, n: int = 40, d: int = 3, levels: int = 5):
    """Two classes on a coarse integer grid: many ties, duplicates and boundary cases."""
    r = rng(SEED, 901, key)
    y = r.integers(0, 2, size=n)
    X = r.integers(0, levels, size=(n, d)).astype(float) + y[:, None]
    queries = r.integers(0, levels + 1, size=(6, d)).astype(float)
    return X, y, queries


def brute_candidate(X, y, query, source):
    """Box, supporters and opposers of z(q, s, c) using meet and point-in-box checks only."""
    box = INTERVALS.meet(INTERVALS.delta(query), INTERVALS.delta(X[source]))
    covered = [g for g in range(len(X)) if box.contains(X[g])]
    return box, [g for g in covered if y[g] == y[source]], [g for g in covered if y[g] != y[source]]


# ---------------------------------------------------------------- meet and order


@pytest.mark.parametrize("key", range(5))
def test_interval_meet_laws_order_and_coverage(key):
    r = rng(SEED, 902, key)
    boxes = []
    for _ in range(6):
        a, b = r.integers(0, 4, size=(2, 3)).astype(float)
        boxes.append(IntervalDescription.from_bounds(np.minimum(a, b), np.maximum(a, b)))
    for a, b, c in itertools.product(boxes, repeat=3):
        assert INTERVALS.meet(a, a) == a
        assert INTERVALS.meet(a, b) == INTERVALS.meet(b, a)
        assert INTERVALS.meet(INTERVALS.meet(a, b), c) == INTERVALS.meet(a, INTERVALS.meet(b, c))
        # c ⊑ d iff c meet d = c iff box c contains box d
        contains = all(cl <= dl and dh <= ch for cl, ch, dl, dh in zip(a.lo, a.hi, b.lo, b.hi))
        assert INTERVALS.subsumes(a, b) is contains
    for box in boxes:
        for point in r.integers(0, 4, size=(10, 3)).astype(float):
            assert INTERVALS.covers(box, INTERVALS.delta(point)) is box.contains(point)


def test_set_meet_laws_and_order():
    universe = "abcde"
    sets = [frozenset(s) for n in range(4) for s in itertools.combinations(universe, n)][::3]
    for a, b, c in itertools.product(sets, repeat=3):
        assert SETS.meet(a, a) == a
        assert SETS.meet(a, b) == SETS.meet(b, a)
        assert SETS.meet(SETS.meet(a, b), c) == SETS.meet(a, SETS.meet(b, c))
        assert SETS.subsumes(a, b) is (a <= b)  # more general = fewer attributes


# ---------------------------------------------------------------- README reference fixture, all seven sources

ROBOT_IDS = np.array([1, 2, 3, 4, 5, 6, 7])
ROBOT_X = np.array(
    [(3, 6, 2, 100), (2, 6, 3, 200), (3, 6, 3, 200), (2, 4, 2, 100), (3, 6, 1, 200), (1, 2, 1, 300), (2, 6, 1, 100)],
    dtype=float,
)
ROBOT_Y = np.array(["+", "+", "+", "+", "+", "-", "-"])
ROBOT_QUERY = (3, 6, 2, 150)
# source id -> (lo, hi, supporter ids, opposer ids, closure gaps), all worked out by hand
ROBOT_EXPECTED = {
    1: ((3, 6, 2, 100), (3, 6, 2, 150), {1}, set(), (0, 0, 0, 50)),
    2: ((2, 6, 2, 150), (3, 6, 3, 200), {2, 3}, set(), (0, 0, 1, 50)),
    3: ((3, 6, 2, 150), (3, 6, 3, 200), {3}, set(), (0, 0, 1, 50)),
    4: ((2, 4, 2, 100), (3, 6, 2, 150), {1, 4}, set(), (0, 0, 0, 50)),
    5: ((3, 6, 1, 150), (3, 6, 2, 200), {5}, set(), (0, 0, 1, 50)),
    6: ((1, 2, 1, 150), (3, 6, 2, 300), {6}, {5}, (2, 4, 1, 150)),
    7: ((2, 6, 1, 100), (3, 6, 2, 150), {7}, {1}, (1, 0, 1, 50)),
}


@pytest.mark.parametrize("backend", BACKENDS)
def test_fixture_all_seven_sources_by_hand(backend):
    context = IntervalContext(ROBOT_X, ROBOT_Y, ids=ROBOT_IDS)
    cs = generate_candidates(context, ROBOT_QUERY, backend=backend)
    assert sorted(cs.source_ids.tolist()) == list(range(1, 8))
    for i, source_id in enumerate(cs.source_ids.tolist()):
        lo, hi, supporters, opposers, gaps = ROBOT_EXPECTED[source_id]
        assert cs.box(i) == IntervalDescription.from_bounds(lo, hi)
        assert set(cs.supporters(i).tolist()) == supporters
        assert set(cs.opposers(i).tolist()) == opposers
        positives = 5 if ROBOT_Y[source_id - 1] == "+" else 2
        assert (cs.tp[i], cs.fp[i], cs.fn[i], cs.tn[i]) == (
            len(supporters),
            len(opposers),
            positives - len(supporters),
            7 - positives - len(opposers),
        )
        assert cs.closure_gaps[i].tolist() == list(gaps)
    # accepted (tp >= 2, fp = 0): sources 2 and 4, both "+"; none is closed, so none is a strict hypothesis
    assert set(cs.source_ids[cs.accepted(2)].tolist()) == {2, 4}
    assert not cs.closed.any() and not cs.strict_hypothesis().any()
    vote = classical_rule_vote(cs, 2)
    assert context.classes[vote.label_idx] == "+"


def test_fixture_generic_path_all_seven_sources():
    descriptions = [INTERVALS.delta(row) for row in ROBOT_X]
    candidates = generate_candidates_generic(INTERVALS, INTERVALS.delta(ROBOT_QUERY), descriptions, list(ROBOT_Y))
    for candidate in candidates:
        lo, hi, supporters, opposers, _ = ROBOT_EXPECTED[int(ROBOT_IDS[candidate.source])]
        assert candidate.pattern == IntervalDescription.from_bounds(lo, hi)
        assert {int(ROBOT_IDS[g]) for g in candidate.supporters} == supporters
        assert {int(ROBOT_IDS[g]) for g in candidate.opposers} == opposers


# ---------------------------------------------------------------- counts against brute force


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("deduplicate", [False, True])
@pytest.mark.parametrize("key", range(4))
def test_counts_match_brute_force(backend, deduplicate, key):
    X, y, queries = grid_data(key)
    context = IntervalContext(X, y)
    n_pos = {c: int((y == c).sum()) for c in (0, 1)}
    for query in queries:
        cs = generate_candidates(context, query, backend=backend, deduplicate=deduplicate)
        expected_sources = len({(tuple(row), label) for row, label in zip(X, y)}) if deduplicate else len(X)
        assert len(cs) == expected_sources
        for i, source in enumerate(cs.source.tolist()):
            box, supporters, opposers = brute_candidate(X, y, query, source)
            assert cs.box(i) == box
            assert source in supporters  # the source always supports its own candidate
            assert cs.supporters(i).tolist() == supporters and cs.opposers(i).tolist() == opposers
            c = y[source]
            assert (cs.tp[i], cs.fp[i]) == (len(supporters), len(opposers))
            assert (cs.fn[i], cs.tn[i]) == (n_pos[c] - len(supporters), n_pos[1 - c] - len(opposers))


def test_query_is_never_counted_even_inside_every_box():
    # the query sits strictly inside the training cloud; only the 3 training rows can be counted
    X = np.array([[0.0, 0.0], [2.0, 2.0], [1.0, 3.0]])
    y = np.array([0, 0, 1])
    cs = generate_candidates(IntervalContext(X, y), (1.0, 1.0))
    assert (cs.tp + cs.fp <= 3).all()
    assert cs.tp.tolist() == [1, 1, 1] and cs.fp.tolist() == [0, 0, 0]


# ---------------------------------------------------------------- generic path versus production


@pytest.mark.parametrize("key", range(4))
def test_generic_meet_path_equals_production(key):
    X, y, queries = grid_data(key, n=30)
    context = IntervalContext(X, y)
    descriptions = [INTERVALS.delta(row) for row in X]
    for query in queries:
        generic = generate_candidates_generic(INTERVALS, INTERVALS.delta(query), descriptions, list(y))
        cs = generate_candidates(context, query, deduplicate=False)
        assert cs.source.tolist() == [c.source for c in generic]
        for i, candidate in enumerate(generic):
            assert cs.box(i) == candidate.pattern
            assert cs.supporters(i).tolist() == list(candidate.supporters)
            assert cs.opposers(i).tolist() == list(candidate.opposers)


def test_set_lazy_scheme_against_brute_force():
    r = rng(SEED, 903)
    attributes = list("abcdefg")
    train = [frozenset(a for a in attributes if r.random() < 0.5) for _ in range(25)]
    labels = r.integers(0, 2, size=25).tolist()
    for _ in range(5):
        query = frozenset(a for a in attributes if r.random() < 0.6)
        for candidate in generate_candidates_generic(SETS, query, train, labels):
            pattern = query & train[candidate.source]
            covered = [g for g, row in enumerate(train) if pattern <= row]
            assert candidate.pattern == pattern
            assert list(candidate.supporters) == [g for g in covered if labels[g] == candidate.label]
            assert list(candidate.opposers) == [g for g in covered if labels[g] != candidate.label]
            assert candidate.source in candidate.supporters


# ---------------------------------------------------------------- candidate versus strict formal hypothesis


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("key", range(4))
def test_closure_claims_against_meet_all(backend, key):
    X, y, queries = grid_data(key)
    context = IntervalContext(X, y)
    for query in queries:
        cs = generate_candidates(context, query, backend=backend)
        strict = cs.strict_hypothesis(2)
        for i, source in enumerate(cs.source.tolist()):
            box, supporters, opposers = brute_candidate(X, y, query, source)
            # closure in the class context: meet of the supporters' descriptions
            closure = INTERVALS.meet_all(INTERVALS.delta(X[g]) for g in supporters)
            assert cs.closure_box(i) == closure
            assert INTERVALS.subsumes(box, closure)  # the closure is at least as specific as the box
            # it touches the source corner: on every feature, the bound on the source side equals s_j
            s, q = X[source], np.asarray(query)
            source_side = np.where(q >= s, closure.lo, closure.hi)
            assert np.array_equal(source_side, s)
            # gaps are the box-to-closure distances on the query side
            gap = (np.asarray(closure.lo) - np.asarray(box.lo)) + (np.asarray(box.hi) - np.asarray(closure.hi))
            assert np.allclose(cs.closure_gaps[i], gap)
            is_closed = closure == box
            assert bool(cs.closed[i]) is is_closed
            assert bool(cs.proximity[i] == 1.0) is is_closed
            # strict JSM hypothesis covering the query: closed, no counterexample, at least two supporters
            assert bool(strict[i]) is (is_closed and not opposers and len(supporters) >= 2)


def test_strict_rule_leaves_contradictory_queries_unclassified():
    """The classical lazy rule (Kuznetsov): classify q as c iff an unfalsified candidate of class c
    exists and no unfalsified candidate of another class does. Both present = contradiction = undefined.

    Class 1 at 0, 1, 2 and class 0 at 5, 6, query 3. Accepted (tp >= 2, fp = 0): source 0 ([0,3], tp 3),
    source 1 ([1,3], tp 2) for class 1 and source 6 ([3,6], tp 2) for class 0. Both classes have
    accepted candidates, so the classical rule must not classify.
    """
    X = np.array([[0.0], [1.0], [2.0], [5.0], [6.0]])
    y = np.array([1, 1, 1, 0, 0])
    cs = generate_candidates(IntervalContext(X, y), (3.0,))
    accepted = cs.accepted(2)
    assert set(cs.label_idx[accepted].tolist()) == {0, 1}
    decision = classical_rule_vote(cs, 2)
    assert decision.abstained and decision.reason == "contradictory"
    # the relaxation settles the contradiction by the share of accepted training objects: 2/3 against 1/2
    relaxed = accepted_share_vote(cs, 2)
    assert relaxed.label_idx == 1 and np.allclose(relaxed.weights, [0.5, 2 / 3])


def test_no_accepted_candidate_although_a_strict_hypothesis_covers_the_query():
    """Documents a gap between the lazy rule and JSM hypotheses (not a defect of the code).

    Class 1 at 0 and 10, class 0 at 20, query 5. The closed pattern [0, 10] = delta(0) meet delta(10)
    has two supporters, no opposer and covers the query: a strict hypothesis classifies q as 1.
    Each candidate q meet s has only one supporter, so the "two supporters" rule accepts nothing.
    """
    X = np.array([[0.0], [10.0], [20.0]])
    y = np.array([1, 1, 0])
    hypothesis = INTERVALS.meet(INTERVALS.delta(X[0]), INTERVALS.delta(X[1]))
    assert hypothesis.contains((5.0,)) and not hypothesis.contains(X[2])
    cs = generate_candidates(IntervalContext(X, y), (5.0,))
    assert not cs.accepted(2).any() and not cs.strict_hypothesis(2).any()
    assert classical_rule_vote(cs, 2).abstained and accepted_share_vote(cs, 2).abstained


# ---------------------------------------------------------------- own metric


@pytest.mark.parametrize("key", range(4))
def test_graded_hypothesis_properties(key):
    X, y, queries = grid_data(key)
    context = IntervalContext(X, y)
    for query in queries:
        cs = generate_candidates(context, query)
        g = graded_hypothesis(cs)
        assert ((g >= 0) & (g <= 1)).all()
        assert (g[precision(cs) <= cs.prior + 1e-12] == 0).all()  # no purer than the class prior
        assert (cs.proximity >= cs.locality - 1e-12).all()
        assert np.array_equal(cs.proximity == 1.0, cs.closed)
        # certainty factor of the m-estimate, computed directly from its definition
        m = CERTAINTY_M
        p_m = (cs.tp + m * cs.prior) / (cs.tp + cs.fp + m)
        expected = np.maximum((p_m - cs.prior) / (1 - cs.prior), 0.0)
        assert np.allclose(certainty(cs), expected)
        assert (g < 1).all()  # 1 only in the limit of unlimited support


def test_certainty_is_defined_when_the_training_data_has_one_class():
    """With one class there are no opposers and N_c = 0; the m-estimate certainty is tp / (tp + m)."""
    X = np.array([[0.0], [1.0], [2.0]])
    cs = generate_candidates(IntervalContext(X, np.zeros(3, dtype=int)), (1.5,))
    with np.errstate(all="ignore"):
        values = certainty(cs)
    assert np.isfinite(values).all()
    assert np.allclose(values, cs.tp / (cs.tp + CERTAINTY_M))
