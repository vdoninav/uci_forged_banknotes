"""Explanation rendering (src/explanations.py) and object selection (experiments/e06_explanations.py).

Uses the README robot fixture (rows 1-7, query 8) and small synthetic tables; runs in well under a second.
"""
import json

import numpy as np
import pandas as pd
import pytest
from experiments.common import plt

from experiments.e06_explanations import (
    ROBOT_FEATURES,
    ROBOT_LABELS,
    ROBOT_QUERY,
    ROBOTS,
    SELECTION_RULES,
    draw_candidate_box,
    example_rules,
    explanation_stats,
    extreme,
    first_id,
    query_outcomes,
    select_banknote_objects,
    select_box_example,
)
from src.candidate_generation import IntervalContext
from src.config import K_VALUES
from src.explanations import (
    annotate,
    compare_k,
    describe_candidate,
    format_ids,
    render_explanation,
    render_k_comparison,
    to_jsonable,
)
from src.lazy_classifier import LazyTopKClassifier

IDS = np.arange(1, 8)


@pytest.fixture(scope="module")
def robot_model():
    model = LazyTopKClassifier("qw_precision", "shared", 7)
    return model.fit(ROBOTS, ROBOT_LABELS, ids=IDS, feature_names=ROBOT_FEATURES)


@pytest.fixture(scope="module")
def robot_explanation(robot_model):
    return annotate(robot_model.explain(ROBOT_QUERY), robot_model.context_)


def by_source(explanation, source):
    return next(c for c in explanation["candidates"] if c["source_id"] == source)


def test_reference_sources_are_annotated_as_in_the_readme(robot_explanation):
    two, seven = by_source(robot_explanation, 2), by_source(robot_explanation, 7)
    assert two["supporter_ids"] == [2, 3] and two["opposer_ids"] == []
    assert two["accepted"] and not two["closed"] and not two["closure_contains_query"]
    assert seven["supporter_ids"] == [7] and seven["opposer_ids"] == [1]
    assert not seven["accepted"]
    assert seven["contrast"]["feature"] == "speed"  # robot 1 has speed 3, robot 7 speed 2
    assert seven["contrast"]["opposer_mean"] == 3.0 and seven["contrast"]["supporter_mean"] == 2.0


def test_relative_widths_and_trivial_candidates(robot_explanation):
    one = by_source(robot_explanation, 1)  # box [3,3] x [6,6] x [2,2] x [100,150], covers robot 1 only
    assert one["covers_only_source"] and one["multiplicity"] == 1
    assert one["relative_widths"] == {"speed": 0.0, "runtime": 0.0, "payload": 0.0, "depth": 0.25}
    assert not by_source(robot_explanation, 2)["covers_only_source"]
    assert robot_explanation["class_sizes"] == {"+": 5, "-": 2}


def test_describe_candidate_states_the_shown_numbers(robot_explanation):
    text = describe_candidate(by_source(robot_explanation, 2), robot_explanation)
    assert "2 training objects of its class" in text and "40.0% of that class" in text
    assert "no counterexample" in text and "precision 1.000 x locality 0.688" in text
    text = describe_candidate(by_source(robot_explanation, 7), robot_explanation)
    assert "1 training object of its class" in text and "1 counterexample of another class" in text
    assert "differ from its supporters most on speed" in text


def test_render_explanation_lists_every_candidate_and_its_evidence(robot_explanation):
    text = render_explanation(robot_explanation, title="robots", true_label="+")
    assert text.count("**Candidate") == 7
    assert "Supporters {2, 3}; opposers none." in text and "Supporters {7}; opposers {1}." in text
    assert "true class +" in text and "the retained candidates disagree" in text


def test_format_ids_truncates_long_lists():
    assert format_ids([]) == "none"
    assert format_ids([1, 2]) == "{1, 2}"
    assert format_ids(list(range(20)), limit=3) == "{0, 1, 2, ...} (17 more, 20 in total)"


def test_compare_k_does_not_change_the_classifier(robot_model):
    rows = compare_k(robot_model, ROBOT_QUERY)
    assert [r["k"] for r in rows] == list(K_VALUES) and robot_model.k == 7
    assert rows[0]["retained_classes"] == ["+"] and rows[0]["unanimous"]
    assert len(rows[-1]["retained_classes"]) == 7 and not rows[-1]["unanimous"]  # k = 10 > 7 candidates
    table = render_k_comparison(rows, "qw_precision", "+")
    assert table.count("\n") == 2 + len(K_VALUES)


def test_json_form_is_plain_and_deterministic(robot_explanation):
    payload = to_jsonable(robot_explanation)
    assert by_source(payload, 2)["box"] == {"lo": [2.0, 6.0, 2.0, 150.0], "hi": [3.0, 6.0, 3.0, 200.0]}
    assert json.dumps(payload) == json.dumps(to_jsonable(robot_explanation))


def test_query_outcomes_and_stats_on_the_fixture():
    context = IntervalContext(ROBOTS, ROBOT_LABELS, ids=IDS, feature_names=ROBOT_FEATURES)
    outcomes = query_outcomes(context, ROBOT_QUERY[None, :], [8], ("qw_precision",), (1, 10))
    stats = explanation_stats("robots", outcomes, pd.Series(["+"], index=[8]))
    k1, k10 = stats.iloc[0], stats.iloc[1]
    assert k1["mean_retained"] == 1 and k1["share_trivial"] == 1.0 and k1["share_unanimous"] == 1.0
    assert k10["mean_retained"] == 7 and k10["mean_opposers"] == pytest.approx(2 / 7)
    assert k10["share_accepted"] == pytest.approx(2 / 7)  # sources 2 and 4
    assert k10["share_trivial"] == pytest.approx(3 / 7)  # sources 1, 3, 5


def outcome_table(rows, opposers=None):
    """Outcome rows; ``opposers`` maps (id, metric) to the opposers of the retained candidates (default 0)."""
    columns = ["id", "metric", "k", "predicted", "margin", "win_weight", "unanimous"]
    frame = pd.DataFrame(rows, columns=columns)
    counts = opposers or {}
    frame["opposers"] = [counts.get((i, m), 0) for i, m in zip(frame["id"], frame["metric"])]
    return frame


def test_selection_rules_are_deterministic_and_disjoint():
    rows = []
    margins = {1: 1.0, 2: 1.0, 3: 0.4, 4: 1.0, 5: 0.2}
    truth = pd.Series([0, 1, 0, 1, 1], index=[1, 2, 3, 4, 5])
    for metric in ("qw_precision", "graded_hypothesis"):
        for k in K_VALUES:
            for i, m in margins.items():
                wrong = metric == "graded_hypothesis" and i == 4
                rows.append((i, metric, k, 1 - truth[i] if wrong else truth[i], m, 5.0 - i * 0.1, i != 5))
    margins[6] = 1.0
    truth[6] = 0
    for metric in ("qw_precision", "graded_hypothesis"):
        for k in K_VALUES:
            rows.append((6, metric, k, 0, 0.7 if metric == "graded_hypothesis" else 1.0, 4.0, True))
    opposers = {(6, "graded_hypothesis"): 3, (3, "graded_hypothesis"): 9, (6, "qw_precision"): 50}
    chosen = select_banknote_objects(outcome_table(rows, opposers), truth)
    assert [c["rule"] for c in chosen] == [key for key, _ in SELECTION_RULES]
    assert [c["id"] for c in chosen] == [1, 2, 5, 4, 3, 6]
    assert chosen[3]["n_wrong"] == 4
    # object 5 is taken by an earlier rule, so "disagreement" has no object with retained candidates of both
    # classes left under either metric and falls back to the smallest primary margin (object 3)
    assert "no object qualifies" in chosen[4]["fallback"] and chosen[4]["margin"] == 0.4
    # "opposers": object 3 has more opposers but is taken; object 6 is shown with the second metric's margin
    assert chosen[5]["margin"] == 0.7 and chosen[5]["fallback"].startswith("3 opposers")


def test_disagreement_fallback_uses_the_margin_of_the_second_metric():
    """No object is mixed under the primary metric; the pick and the shown margin come from the second one."""
    truth = pd.Series([0, 0, 1, 1, 0, 1], index=[1, 2, 3, 4, 5, 6])
    second_margin = {1: 0.9, 2: 0.8, 3: 0.7, 4: 0.6, 5: 0.30, 6: 0.25}
    mixed_under_second = {5, 6}
    rows = []
    for k in K_VALUES:
        for i in truth.index:
            rows.append((i, "qw_precision", k, truth[i], 1.0, 2.0, True))
            rows.append((i, "graded_hypothesis", k, truth[i], second_margin[i], 3.0, i not in mixed_under_second))
    chosen = {c["rule"]: c for c in select_banknote_objects(outcome_table(rows), truth)}
    pick = chosen["disagreement"]
    assert pick["id"] == 6 and pick["margin"] == 0.25 and pick["win_weight"] == 3.0  # not the smaller id 5
    assert "graded_hypothesis" in pick["fallback"] and "none under qw_precision" in pick["fallback"]
    assert "no object qualifies" in chosen["opposers"]["fallback"]  # nobody has opposers in this table


def test_example_rules_fall_back_when_nothing_is_wrong():
    truth = pd.Series([1, 0, 1], index=[10, 11, 12])
    outcomes = outcome_table([(i, "m", 1, truth[i], m, 1.0, True) for i, m in zip(truth.index, (0.5, 0.9, 0.8))])
    picks = example_rules(outcomes, truth, positive=1)
    assert picks[0]["id"] == 12 and picks[1]["id"] == 10
    assert "no misclassified object" in picks[1]["rule_text"]


def test_first_id_and_extreme_break_ties_explicitly():
    frame = pd.DataFrame({"id": [7, 3, 5], "margin": [0.5, 0.5, 0.9]})
    assert first_id(frame, ["margin"], [True]) == 3
    assert first_id(frame.iloc[:0], ["margin"], [True]) is None
    assert extreme(pd.Series([0.9, 0.9, 0.1], index=["a", "b", "c"]), max) == "`a`, `b` (0.9000)"


def test_box_example_rule_and_drawing_use_the_production_counts():
    """Rule of select_box_example: queries in id order, sources of the query's class in id order, first match."""
    points = [(0.2, 0.2), (1.0, 1.0), (0.8, 0.1), (0.1, 0.9), (0.6, 0.4), (0.9, 0.9), (0.5, 0.5)]
    labels = [0, 0, 0, 0, 0, 0, 1]
    ids = [9, 10, 11, 12, 13, 14, 20]
    context = IntervalContext(np.array(points), np.array(labels), ids=np.array(ids), feature_names=("a", "b"))
    queries = np.array([(0.0, 0.0), (0.0, 0.0), (0.05, 0.0)])
    # query 1 (class 1) has only one class-1 source (tp = 1) and is skipped; query 3 precedes query 7;
    # source 9 gives the box [0, 0.2]^2 (tp = 1) and is skipped; source 10 spans everything: tp 6, fp 1.
    example = select_box_example(context, queries, [7, 3, 1], [0, 0, 1])
    cs, i = example["candidates"], example["index"]
    assert (example["query_id"], example["source_id"], cs.tp[i], cs.fp[i]) == (3, 10, 6, 1)
    fig = draw_candidate_box(context, example, n_features=4)
    assert "2 of 4 features, tp = 6, fp = 1" in fig.axes[0].get_title()
    plt.close(fig)
    assert select_box_example(context, queries[2:], [1], [1]) is None
