"""Tests of experiments.e09_abstention: post-hoc thresholds, operating points, the validated rule."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.common import context_for
from experiments.e09_abstention import (
    MIN_COVERAGE,
    THRESHOLDS,
    abstained,
    choose_threshold,
    criterion_values,
    operating_point,
    run_grid,
)
from src.config import ABSTAIN
from src.data import fixed_split, load_dataset
from src.lazy_classifier import LazyTopKClassifier
from src.topk_selection import AbstentionRule


def test_abstained_refuses_values_below_threshold_and_undefined_values():
    values = np.array([0.2, 0.5, 0.7, np.nan])
    assert abstained(values, 0.5).tolist() == [True, False, False, True]
    assert abstained(values, 0.0).tolist() == [False, False, False, True]


def test_operating_point_counts_errors_of_abstained_and_answered_objects():
    y = np.array([1, 1, 0, 0, 1])
    labels = np.array([1, 0, 0, 1, 1])  # wrong on objects 1 and 3
    values = np.array([0.9, 0.1, 0.8, 0.2, 0.9])  # objects 1 and 3 are refused at 0.5
    point = operating_point(y, labels, values, 0.5)
    assert point["coverage"] == pytest.approx(0.6)
    assert point["error_rate_abstained"] == 1.0 and point["error_rate_answered"] == 0.0
    assert point["accuracy_answered"] == 1.0 and point["f1_answered"] == 1.0
    assert point["f1"] == pytest.approx(2 * 2 / (2 * 2 + 1))  # the refused positive is a false negative
    assert np.isnan(operating_point(y, labels, values, 0.0)["error_rate_abstained"])


def test_accuracy_all_charges_every_abstention():
    y = np.array([1, 1, 0, 0, 1])
    labels = np.array([1, 0, 0, 1, 1])
    values = np.array([0.9, 0.1, 0.8, 0.2, 0.9])  # objects 1 and 3 are refused at 0.5
    assert operating_point(y, labels, values, 0.5)["accuracy_all"] == pytest.approx(3 / 5)  # answered 3, all right
    assert operating_point(y, labels, values, 0.0)["accuracy_all"] == pytest.approx(3 / 5)  # nothing refused, 2 wrong


def test_choose_threshold_respects_coverage_and_prefers_the_smallest_threshold():
    y = np.array([1] * 10 + [0] * 10)
    labels = y.copy()
    labels[0] = 0  # one error, on the object with the weakest evidence
    values = np.linspace(0.0, 1.0, 20)
    chosen = choose_threshold(y, labels, values)
    assert chosen["val_coverage"] >= MIN_COVERAGE
    assert chosen["threshold"] == min(t for t in THRESHOLDS if t > 0.0)  # removes the error at once
    assert choose_threshold(y, y, values)["threshold"] == 0.0  # nothing to gain: no abstention


@pytest.mark.parametrize("criterion", ["margin", "score"])
def test_post_hoc_threshold_equals_the_classifier_abstention_rule(criterion):
    """Post-hoc thresholds on GridResult equal LazyTopKClassifier(abstention=AbstentionRule(...))."""
    dataset = load_dataset("transfusion")
    train, test = fixed_split(dataset.y)
    queries = test[:25]
    result = run_grid(dataset, train, queries)
    context = context_for(dataset, train)
    refusals = 0
    for key in [("qw_precision", "shared", 3), ("graded_hypothesis", "shared", 5), ("qw_precision", "per_class", 5)]:
        values = criterion_values(result, key, criterion)
        for threshold in (0.3, 0.8):
            rule = AbstentionRule(**{"min_margin" if criterion == "margin" else "min_score": threshold})
            clf = LazyTopKClassifier(*key, abstention=rule)
            clf.fit(context.X, context.y, ids=context.ids, feature_names=context.feature_names)
            predicted = clf.predict(dataset.X[queries])
            expected = np.where(abstained(values, threshold), ABSTAIN, result.labels[key])
            assert np.array_equal(predicted, expected), (key, threshold)
            refusals += int((predicted == ABSTAIN).sum())
    assert refusals > 0  # the check is not vacuous
