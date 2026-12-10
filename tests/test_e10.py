"""Notions, decisions and fixtures of experiments/e10_hypotheses.py."""
import numpy as np
import pandas as pd
import pytest

from experiments.e10_hypotheses import (
    answered_note,
    class_evidence,
    closedness_markdown,
    corner_sums,
    duplicate_flags,
    duplicate_quantities,
    evidence_category,
    missed_hypothesis,
    notion_masks,
    query_record,
    robot_candidates,
    rule_decision,
    split_quantities,
)
from src.candidate_generation import IntervalContext, generate_candidates
from src.config import rng
from src.topk_selection import accepted_class_votes, accepted_share_vote, classical_rule_vote


def random_candidates(seed: int):
    gen = rng(seed)
    X = np.round(gen.normal(size=(60, 2)), 1)  # rounding creates ties and duplicates
    y = (X[:, 0] + gen.normal(scale=0.5, size=60) > 0).astype(int)
    return generate_candidates(IntervalContext(X, y), np.round(gen.normal(size=2), 1))


@pytest.mark.parametrize("seed", range(8))
def test_accepted_rules_match_topk_selection(seed):
    cs = random_candidates(seed)
    votes = class_evidence(cs, cs.accepted(2))
    np.testing.assert_array_equal(votes, accepted_class_votes(cs, 2))
    for rule, reference in (("classical", classical_rule_vote), ("share_vote", accepted_share_vote)):
        expected = reference(cs, 2)
        assert rule_decision(votes, cs.context.class_counts, rule) == (-1 if expected.abstained else expected.label_idx)


@pytest.mark.parametrize("seed", range(8))
def test_notions_are_nested(seed):
    masks = notion_masks(random_candidates(seed))
    assert not (masks["accepted"] & ~masks["unfalsified"]).any()
    np.testing.assert_array_equal(masks["strict"], masks["accepted"] & masks["closed"])


def test_rule_decision_cases():
    counts = np.array([10, 5])
    assert rule_decision(np.array([0, 0]), counts, "classical") == -1
    assert rule_decision(np.array([3, 0]), counts, "classical") == 0
    assert rule_decision(np.array([3, 1]), counts, "classical") == -1
    assert rule_decision(np.array([3, 1]), counts, "share_vote") == 0  # 0.3 > 0.2
    assert rule_decision(np.array([2, 1]), counts, "share_vote") == -1  # 0.2 == 0.2
    with pytest.raises(ValueError):
        rule_decision(np.array([1, 0]), counts, "majority")


def test_evidence_category():
    assert [evidence_category(a, b) for a, b in ((1, 1), (1, 0), (0, 1), (0, 0))] == [
        "both", "true_only", "wrong_only", "neither",
    ]  # fmt: skip


def test_robot_fixture_has_two_accepted_and_no_strict_hypothesis():
    cs = robot_candidates()
    assert len(cs) == 7
    assert sorted(cs.source_ids[cs.accepted(2)].tolist()) == [2, 4]
    assert not cs.strict_hypothesis(2).any()
    (i,) = np.flatnonzero(cs.source_ids == 2)
    np.testing.assert_array_equal(cs.closure_gaps[i], [0, 0, 1, 50])


def test_missed_hypothesis_example():
    cs, hypothesis = missed_hypothesis()
    assert len(cs) == 3 and not cs.accepted(2).any()
    assert (hypothesis["tp"], hypothesis["fp"], hypothesis["contains_query"]) == (2, 0, True)
    assert hypothesis["lo"].tolist() == [0.0] and hypothesis["hi"].tolist() == [10.0]


def test_query_record_and_split_quantities():
    cs = robot_candidates()
    true_idx = int(np.flatnonzero(cs.context.classes == "+")[0])
    record, proximity = query_record(cs, true_idx)
    assert record["n_generated"] == 7 and record["n_accepted"] == 2
    assert record["share:accepted:true_class"] == pytest.approx(2 / 5)
    assert record["share:unfalsified:wrong_class"] == 0.0
    assert record["evidence:accepted"] == "true_only" and record["evidence:strict"] == "neither"
    assert len(proximity) == 2 and (proximity < 1).all()
    quantities = split_quantities(pd.DataFrame([record]), proximity)
    assert quantities[("evidence_accepted", "one_class", "queries")] == 1.0
    assert quantities[("proximity_accepted", "share_closed", "pooled")] == 0.0


@pytest.mark.parametrize("seed", range(8))
def test_closed_iff_query_value_attained_by_a_supporter(seed):
    """Closed <=> in every feature where the source differs from the query, a supporter equals the query value."""
    cs = random_candidates(seed)
    for i in range(len(cs)):
        supporters = cs.context.X[cs.supporter_mask[i]]
        source = cs.context.X[cs.source[i]]
        differing = np.flatnonzero(source != cs.query)
        condition = all((supporters[:, j] == cs.query[j]).any() for j in differing)
        assert bool(cs.closed[i]) == condition


def test_duplicate_query_closes_every_candidate_of_its_class():
    X = np.array([[0.0, 0.0], [1.0, 2.0], [3.0, 1.0], [2.0, 2.5], [4.0, 4.0]])
    y = np.array([1, 1, 1, 0, 0])
    cs = generate_candidates(IntervalContext(X, y), X[1])
    flags = duplicate_flags(cs, true_idx=1)
    assert flags["duplicate"] and flags["duplicate_same_class"] and not flags["duplicate_other_class"]
    assert flags["all_features_tied"] and flags["tied_feature_share"] == 1.0
    own = cs.label_idx == 1
    assert cs.closed[own].all() and (cs.fp[~own] > 0).all()
    other = duplicate_flags(cs, true_idx=0)  # the same query with the other true label
    assert other["duplicate_other_class"] and not other["duplicate_same_class"]
    fresh = duplicate_flags(generate_candidates(IntervalContext(X, y), np.array([0.5, 2.5])), true_idx=1)
    assert not fresh["duplicate"] and fresh["tied_feature_share"] == 0.5 and not fresh["all_features_tied"]


def test_corner_sums_count_and_width():
    cs = robot_candidates()
    same = cs.labels == "+"
    sums = corner_sums(cs, cs.accepted(2), same)
    assert sums["corner:n:all:true_class"] == 5 and sums["corner:n:all:wrong_class"] == 2
    assert sums["corner:n:accepted:true_class"] == 2 and sums["corner:n:accepted:wrong_class"] == 0
    width = cs.relative_widths.mean(axis=1)
    assert sums["corner:width:accepted:true_class"] == pytest.approx(width[cs.accepted(2)].sum())


def test_duplicate_quantities_split_by_duplicate_flag():
    cs = robot_candidates()
    true_idx = int(np.flatnonzero(cs.context.classes == "+")[0])
    record, _ = query_record(cs, true_idx)
    duplicate = record | {"duplicate": True, "duplicate_same_class": True, "n_closed": 3, "n_strict": 2,
                          "share:closed:all": 0.5, "evidence:strict": "true_only"}  # fmt: skip
    out = duplicate_quantities(pd.DataFrame([record, duplicate]))
    assert out[("query_flags", "duplicate", "queries")] == 0.5
    assert out[("crosstab_queries", "with_strict", "duplicate")] == 1.0
    assert out[("crosstab_queries", "without_strict", "non_duplicate")] == 1.0
    assert out[("crosstab_queries", "with_closed", "non_duplicate")] == 0.0
    assert out[("query_group", "share_closed", "duplicate")] == 0.5
    assert out[("query_group", "evidence_strict_neither", "non_duplicate")] == 1.0
    assert np.isnan(out[("query_group", "share_closed", "duplicate_other_class")])
    assert out[("corner_accepted", "share_of_candidates", "true_class")] == 1.0
    assert np.isnan(out[("corner_accepted", "mean_relative_width", "wrong_class")])


def test_answered_note():
    base = {"answered_total": 13, "answered_duplicate_total": 13, "answered_positive_total": 0}
    note = answered_note(base | {"answered_correct_total": 13})
    assert "only test queries whose description equals a training object" in note
    assert "F1 = 0 (all answers correct)" in note
    assert answered_note(base | {"answered_total": 0, "answered_duplicate_total": 0,
                                 "answered_correct_total": 0}) == "no query answered"  # fmt: skip
    assert answered_note({"answered_total": 5, "answered_duplicate_total": 1, "answered_positive_total": 2,
                          "answered_correct_total": 4}) == ""  # fmt: skip


def test_closedness_markdown_lists_every_dataset():
    rows = [("query_flags", "duplicate", "queries", 0.03), ("query_group", "share_closed", "duplicate", np.nan),
            ("corner_accepted", "mean_relative_width", "wrong_class", 0.3),
            ("corner_accepted", "mean_relative_width", "true_class", 0.2),
            ("corner_all", "mean_relative_width", "wrong_class", 0.1)]  # fmt: skip
    table = pd.DataFrame([{"dataset": name, "section": a, "quantity": b, "group": c, "mean": v}
                          for name in ("d1", "d2") for a, b, c, v in rows])  # fmt: skip
    text = "\n".join(closedness_markdown(table))
    assert "| d1 | d2 |" in text and "0.03" in text and "| n/a | n/a |" in text and "nan" not in text
    assert "g_j = q_j" in text
    assert "* d1: accepted wrong-class boxes are 1.5 times as wide as accepted true-class boxes and 3 times" in text
