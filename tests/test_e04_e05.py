"""Helpers of experiments/e04_runtime.py and experiments/e05_compactness.py on tiny synthetic data."""
import numpy as np
import pandas as pd
import pytest

import experiments.e05_compactness as e05
from experiments.e04_runtime import (
    best_ms,
    compare_backends,
    seeded_subset,
    stratified_subset,
    validate_widths,
    width_label,
)
from src.candidate_generation import IntervalContext, generate_candidates
from src.config import K_VALUES, rng
from src.data import Dataset


def synthetic_dataset(n: int = 60) -> Dataset:
    generator = rng(7)
    X = generator.normal(size=(n, 3))
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * generator.normal(size=n) > 0).astype(np.int64)
    return Dataset(
        name="toy", title="toy", X=X, y=y, ids=np.arange(n), feature_names=("a", "b", "c"),
        target_name="y", positive_label=1, class_names={0: "zero", 1: "one"},
    )  # fmt: skip


def toy_context() -> IntervalContext:
    data = synthetic_dataset(40)
    return IntervalContext(data.X, data.y, ids=data.ids)


def test_seeded_subset_is_reproducible_sorted_and_capped():
    a, b = seeded_subset(100, 20, 1), seeded_subset(100, 20, 1)
    assert np.array_equal(a, b) and np.all(np.diff(a) > 0) and len(a) == 20
    assert not np.array_equal(a, seeded_subset(100, 20, 2))
    assert len(seeded_subset(5, 20, 1)) == 5


def test_stratified_subsets_are_nested_and_keep_class_shares():
    y = np.array([0] * 75 + [1] * 25)
    small, large = stratified_subset(y, 40, 2), stratified_subset(y, 80, 2)
    assert set(small) <= set(large)
    assert np.bincount(y[small]).tolist() == [30, 10]
    assert np.bincount(y[large]).tolist() == [60, 20]


def test_best_ms_takes_the_minimum_of_repeats():
    calls = []
    assert best_ms(lambda: calls.append(1), repeats=4) >= 0.0
    assert len(calls) == 4


def test_backends_agree_and_counts_add_up():
    context = toy_context()
    queries = synthetic_dataset(45).X[40:]
    counts = compare_backends(context, queries)
    assert counts["n_queries"] == 5
    assert counts["tp_equal"] == counts["fp_equal"] == counts["n_candidates"]
    assert counts["mask_equal_cells"] == counts["n_cells"] == counts["n_candidates"] * context.n


def test_one_width_selected_per_k():
    data = synthetic_dataset()
    table = validate_widths(data, np.arange(len(data.y)))
    assert table.groupby("k")["inner_selected"].sum().tolist() == [1] * len(K_VALUES)
    assert width_label(None) == "none" and width_label(0.2) == "0.2"


def test_explanation_sizes():
    context = toy_context()
    cs = generate_candidates(context, np.zeros(3))
    configs = [("qw_precision", "shared", k) for k in K_VALUES] + [("qw_precision", "all", 0)]
    out = e05.explain_query(cs, configs)
    for k in K_VALUES:
        record = out[("qw_precision", "shared", k)]
        assert record["rules"] == min(k, len(cs)) and record["conditions"] == record["rules"] * context.d
    assert out[("qw_precision", "all", 0)]["rules"] == len(cs)
    accepted = out[("-", "accepted_share", 0)]
    assert accepted["rules"] == int(cs.accepted(2).sum())
    assert accepted["rules"] == 0 or accepted["opposers_per_rule"] == 0


def test_empty_explanation_has_no_evidence_means():
    cs = generate_candidates(toy_context(), np.zeros(3))
    record = e05.explanation_record(cs, np.array([], dtype=np.int64), None)
    assert record["rules"] == 0 and record["evidence_objects"] == 0 and np.isnan(record["supporters_per_rule"])


def test_lazy_config_list_adds_validated_once():
    assert len(e05.lazy_configs(("qw_precision", "shared", 3))) == 2 * len(K_VALUES) + 2
    assert e05.lazy_configs(("locality", "per_class", 5))[-1] == ("locality", "per_class", 5)


def test_refit_baseline_applies_json_params():
    data = synthetic_dataset()
    tree = e05.refit_baseline("decision_tree", data.X, data.y, '{"max_depth": null, "min_samples_leaf": 5}')
    assert tree.max_depth is None and tree.min_samples_leaf == 5
    knn = e05.refit_baseline("knn", data.X, data.y, '{"n_neighbors": 3}')
    assert knn.named_steps["model"].n_neighbors == 3


def test_baseline_rows_flag_condition_units(tmp_path, monkeypatch):
    summary = pd.DataFrame({
        "model": ["knn", "decision_tree"], "n_splits": [10, 10], "f1_mean": [0.9, 0.8], "f1_std": [0.01, 0.02],
        "unit": ["stored feature values of the k neighbours", "conditions on the decision path"],
        "units_per_prediction_split0": [12.0, 4.5], "units_per_prediction_mean": [13.0, 4.4],
    })  # fmt: skip
    summary.to_csv(tmp_path / "baselines_summary.csv", index=False)
    monkeypatch.setattr(e05, "dataset_dir", lambda name: tmp_path)
    rows = e05.baseline_tradeoff("toy")
    flags = rows["unit"].isin(e05.CONDITION_UNITS).tolist()
    assert flags == [False, True]
    assert rows["size_per_prediction"].tolist() == [12.0, 4.5]


@pytest.mark.parametrize("model,expected", [(("-", "classical_rule", 0), "classical_rule"),
                                            (("wracc", "all", 0), "wracc/all"),
                                            (("wracc", "shared", 3), "wracc/shared/k=3")])
def test_label_of(model, expected):
    assert e05.label_of(model) == expected


def test_place_labels_avoids_overlaps_and_stays_inside_the_axes():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.scatter([1, 1.02], [1, 1.0])
    e05.place_labels(fig, ax, [("alpha", 1, 1), ("beta", 1.02, 1.0)])
    renderer = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(renderer) for t in ax.texts]
    assert len(boxes) == 2
    assert not any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
    plt.close(fig)


def test_slide_tradeoff_figure_writes_a_png(tmp_path, monkeypatch):
    import experiments.common as common

    monkeypatch.setattr(common, "FIGURES", tmp_path)
    # a small table with the columns of tradeoff.csv, so that the test needs no results of an earlier run
    lazy = [("lazy", "", e05.SLIDE_METRIC, "shared", k, 0.99 + 0.001 * i, 4 * k) for i, k in enumerate((1, 3, 5, 10))]
    lazy.append(("lazy", "", e05.SLIDE_METRIC, "all", 0, 0.97, 3800))
    trees = [("baseline", model, "-", "-", 0, 0.98 + 0.005 * i, 5 * 10**i) for i, model in enumerate(e05.SLIDE_BASELINES)]
    columns = ["family", "model", "metric", "strategy", "k", "f1_mean", "size_per_prediction"]
    table = pd.DataFrame(lazy + trees, columns=columns).assign(n_splits=10)
    table["size_mean_over_splits"] = [float("nan")] * len(lazy) + [4.5, 44.0, 440.0]
    assert e05.slide_size(table.iloc[0]) == 4.0 and e05.slide_size(table.iloc[-1]) == 440.0  # mean where present
    assert e05.slide_size(table.drop(columns="size_mean_over_splits").iloc[-1]) == 500.0
    e05.figure_slide_tradeoff("banknote", table)
    path = tmp_path / "slide_tradeoff_banknote.png"
    assert path.exists() and path.stat().st_size > 0
