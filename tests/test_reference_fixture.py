"""Reference check for interval candidates (README, "Reference check for interval candidates").

Seven labelled robots and one query. The production candidate-generation and
coverage code must reproduce the expected boxes and the expected supporter and
opposer identifiers for sources 2 and 7. The check runs on every coverage
backend and on the generic meet-only path.
"""
import numpy as np
import pytest

from src.candidate_generation import BACKENDS, IntervalContext, generate_candidates, generate_candidates_generic
from src.descriptions import IntervalDescription
from src.pattern_structure import IntervalPatternStructure

# speed, runtime, payload, depth
ROBOTS = {
    1: ((3, 6, 2, 100), "+"),
    2: ((2, 6, 3, 200), "+"),
    3: ((3, 6, 3, 200), "+"),
    4: ((2, 4, 2, 100), "+"),
    5: ((3, 6, 1, 200), "+"),
    6: ((1, 2, 1, 300), "-"),
    7: ((2, 6, 1, 100), "-"),
}
QUERY = (3, 6, 2, 150)  # robot 8, class unknown

IDS = np.array(list(ROBOTS))
X = np.array([ROBOTS[i][0] for i in IDS], dtype=float)
Y = np.array([ROBOTS[i][1] for i in IDS])

EXPECTED = {
    2: {
        "box": IntervalDescription.from_bounds((2, 6, 2, 150), (3, 6, 3, 200)),
        "supporters": {2, 3},
        "opposers": set(),
        "accepted": True,
    },
    7: {
        "box": IntervalDescription.from_bounds((2, 6, 1, 100), (3, 6, 2, 150)),
        "supporters": {7},
        "opposers": {1},
        "accepted": False,
    },
}


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("source_id", sorted(EXPECTED))
def test_production_candidates_match_reference(backend, source_id):
    context = IntervalContext(X, Y, ids=IDS, feature_names=("speed", "runtime", "payload", "depth"))
    candidates = generate_candidates(context, QUERY, backend=backend)
    assert len(candidates) == 7  # one candidate per training robot; the query is not a source

    (i,) = np.flatnonzero(candidates.source_ids == source_id)
    expected = EXPECTED[source_id]
    assert candidates.box(i) == expected["box"]
    assert set(candidates.supporters(i).tolist()) == expected["supporters"]
    assert set(candidates.opposers(i).tolist()) == expected["opposers"]
    assert candidates.tp[i] == len(expected["supporters"])
    assert candidates.fp[i] == len(expected["opposers"])
    # the source example accepts boxes with at least two supporters and zero opposers
    assert bool(candidates.accepted(min_support=2)[i]) is expected["accepted"]


@pytest.mark.parametrize("source_id", sorted(EXPECTED))
def test_generic_meet_path_matches_reference(source_id):
    structure = IntervalPatternStructure()
    descriptions = [structure.delta(row) for row in X]
    candidates = generate_candidates_generic(structure, structure.delta(QUERY), descriptions, list(Y))

    candidate = candidates[int(np.flatnonzero(IDS == source_id)[0])]
    expected = EXPECTED[source_id]
    assert candidate.pattern == expected["box"]
    assert {int(IDS[g]) for g in candidate.supporters} == expected["supporters"]
    assert {int(IDS[g]) for g in candidate.opposers} == expected["opposers"]


def test_accepted_candidate_is_not_a_strict_hypothesis():
    """Source 2 is accepted (2 supporters, 0 opposers) yet its pattern is not closed.

    The meet of its supporters, robots 2 and 3, is [2,3] x [6,6] x [3,3] x [200,200].
    That closed pattern is a formal hypothesis of class "+", but it does not
    cover the query (payload 2, depth 150), so the candidate box built with the
    query is a premise candidate, not a formal hypothesis.
    """
    context = IntervalContext(X, Y, ids=IDS)
    candidates = generate_candidates(context, QUERY)
    (i,) = np.flatnonzero(candidates.source_ids == 2)

    assert candidates.closure_box(i) == IntervalDescription.from_bounds((2, 6, 3, 200), (3, 6, 3, 200))
    assert not candidates.closure_box(i).contains(QUERY)
    assert candidates.closure_gaps[i].tolist() == [0.0, 0.0, 1.0, 50.0]
    assert not candidates.closed[i]
    assert not candidates.strict_hypothesis()[i]
