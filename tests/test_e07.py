"""Constraint passes, feature ranking, value choice and a tiny end-to-end run of experiments/e07_constraints.py."""
import numpy as np
import pandas as pd

from experiments.e07_constraints import (
    CONFIG,
    CORNER_COLUMNS,
    SUPPORTS,
    attach_test,
    choose_values,
    corner_diagnostics,
    evaluate_pass,
    run_dataset,
    top_features,
)
from src.candidate_generation import IntervalContext, generate_candidates
from src.config import K_VALUES, rng
from src.data import Dataset
from src.lazy_classifier import evaluate_grid
from src.ranking_metrics import score
from src.topk_selection import Ranking


def toy(n=60, d=3, seed=0):
    """Two shifted Gaussian classes; only the first feature is informative."""
    generator = rng(seed)
    y = np.repeat([0, 1], n // 2)
    X = generator.normal(size=(n, d))
    X[:, 0] += 2.0 * y
    return X, y.astype(np.int64)


def test_pass_matches_evaluate_grid():
    X, y = toy()
    context = IntervalContext(X[:40], y[:40])
    metrics = ("qw_precision", "graded_hypothesis")
    for width in (None, 0.3):
        result = evaluate_pass(context, X[40:], max_rel_width=width, supports=(1, 3))
        for min_support in (1, 3):
            grid = evaluate_grid(context, X[40:], metrics=metrics, strategies=("shared", "all"),
                                 max_rel_width=width, min_support=min_support)  # fmt: skip
            for (metric, strategy, k), labels in grid.labels.items():
                key = (metric, strategy, k, min_support)
                assert np.array_equal(result["labels"][key], labels)
                assert np.array_equal(result["retained"][key], grid.n_retained[(metric, strategy, k)])
        assert np.array_equal(result["rules"]["classical_rule"], grid.rule_labels["classical"])
        assert np.array_equal(result["rules"]["accepted_share"], grid.rule_labels["accepted_share"])
        assert np.array_equal(result["n_generated"], grid.n_generated)


def test_pass_records_top1_and_accepted_candidates():
    X, y = toy()
    context = IntervalContext(X[:40], y[:40])
    result = evaluate_pass(context, X[40:])
    for i, query in enumerate(X[40:]):
        cs = generate_candidates(context, query)
        assert np.array_equal(result["accepted"][i], np.bincount(cs.label_idx[cs.accepted()], minlength=2))
        for metric in ("qw_precision", "graded_hypothesis"):
            kept, _, _ = Ranking(cs, score(cs, metric)).decide("shared", 1)
            assert result["top1_class"][metric][i] == cs.label_idx[kept[0]]
            assert result["top1_tp"][metric][i] == cs.tp[kept[0]]


def test_corner_diagnostics_by_hand():
    result = {
        "classes": np.array([0, 1]),
        "top1_class": {"m": np.array([1, 0, -1])},
        "top1_tp": {"m": np.array([2, 5, -1])},
        "accepted": np.array([[1, 3], [0, 0], [2, 0]]),
        "n_generated": np.array([10, 5, 5]),
    }
    out = corner_diagnostics(result, np.array([0, 0, 1]), "m")
    assert out["top1_mean_supporters"] == 3.5 and out["top1_true_class_share"] == 0.5  # query 2 has no top-1
    assert out["accepted_share"] == 6 / 20 and out["accepted_true_class_share"] == 1 / 6


def test_own_source_share_counts_isolated_boxes():
    X = np.array([[0.0, 0.0], [10.0, 10.0], [10.0, 10.0]])
    context = IntervalContext(X, np.array([0, 1, 1]))
    result = evaluate_pass(context, np.array([[0.0, 0.0]]))
    # source 0 covers only itself; the box with the duplicated pair covers the whole data
    assert result["n_generated"][0] == 2 and result["own_source"][0] == 1


def test_top_features_uses_given_rows_and_keeps_column_order():
    X, y = toy(d=4)
    X[:, 3] = 5.0 * y + 0.01 * X[:, 3]  # most informative, placed last
    assert top_features(X, y, 1).tolist() == [3]
    assert top_features(X, y, 2).tolist() == [0, 3]
    constant = np.column_stack([np.ones(len(y)), X[:, 0]])
    assert top_features(constant, y, 1).tolist() == [1]  # an undefined F never wins


def validation_table(values):
    rows = [(0, "width", v, level, "qw_precision", "shared", 1, f) for level, (v, f) in enumerate(values)]
    return pd.DataFrame(rows, columns=["split", "constraint", "value", "level", *CONFIG, "val_f1"])


def test_choice_prefers_higher_f1_then_least_restrictive():
    chosen = choose_values(validation_table([("none", 0.8), ("0.5", 0.9), ("0.3", 0.9)])).iloc[0]
    assert chosen["chosen_value"] == "0.5" and chosen["n_tied"] == 2
    chosen = choose_values(validation_table([("none", 0.9), ("0.5", 0.9)])).iloc[0]
    assert chosen["chosen_value"] == "none" and chosen["chosen_level"] == 0


def test_test_scores_are_only_looked_up():
    validation = validation_table([("none", 0.8), ("0.5", 0.9), ("0.3", 0.7)])
    test = validation.drop(columns="val_f1").assign(f1=[0.5, 0.6, 1.0], fallback_rate=[0.0, 0.0, 0.2])
    out = attach_test(choose_values(validation), test).iloc[0]
    assert out["chosen_value"] == "0.5" and out["test_f1_chosen"] == 0.6
    assert out["test_f1_unconstrained"] == 0.5 and np.isclose(out["test_f1_gain"], 0.1)


def test_end_to_end_tiny_and_worker_independent():
    X, y = toy(n=50)
    dataset = Dataset(
        name="toy", title="toy", X=X, y=y, ids=np.arange(len(y)), feature_names=("a", "b", "c"),
        target_name="y", positive_label=1, class_names={0: "zero", 1: "one"},
    )  # fmt: skip
    tables = run_dataset(dataset, n_splits=2, jobs=1)
    test, validated = tables["test"], tables["validated"]
    assert set(test["constraint"]) == {"width", "support", "length"}
    assert not ((test["constraint"] == "support") & (test["metric"] == "-")).any()  # rules unaffected by support
    shared = validated[validated["strategy"] == "shared"]
    assert len(shared) == 2 * 3 * 2 * len(K_VALUES)  # splits x constraints x metrics x k
    assert validated["test_f1_chosen"].notna().all() and (validated["n_tied"] >= 1).all()
    assert test["fallback_rate"].dropna().between(0, 1).all()
    assert "f1_answered" in test and "f1_fallback_abstain" not in test
    assert set(test.loc[test["constraint"] == "support", "value"]) == {str(s) for s in SUPPORTS}
    corner = (test["constraint"] == "length") & (test["strategy"] == "shared") & (test["k"] == 1)
    assert test.loc[corner, list(CORNER_COLUMNS)].notna().all().all()
    assert test.loc[~corner, list(CORNER_COLUMNS)].isna().all().all()
    assert test.loc[corner, ["top1_true_class_share", "accepted_share"]].stack().between(0, 1).all()
    again = run_dataset(dataset, n_splits=2, jobs=2)
    pd.testing.assert_frame_equal(validated, again["validated"])
    pd.testing.assert_frame_equal(test, again["test"])
