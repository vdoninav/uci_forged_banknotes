"""Selection logic and a tiny end-to-end run of experiments/e03_lazy_grid.py."""
import numpy as np
import pandas as pd

from experiments.e03_lazy_grid import (
    SCOPES,
    attach_test_scores,
    best_config,
    grid_summary,
    run_dataset,
    select_configs,
    topk_vs_unpruned,
    validated_summary,
)
from src.config import K_VALUES, rng
from src.data import Dataset
from src.ranking_metrics import METRIC_NAMES
from src.topk_selection import STRATEGIES


def table(rows):
    return pd.DataFrame(rows, columns=["metric", "strategy", "k", "val_f1"])


def chosen(row):
    return row["metric"], row["strategy"], int(row["k"])


def test_tie_prefers_smaller_k():
    rows = table([("qw_precision", "shared", 5, 0.9), ("qw_precision", "shared", 3, 0.9)])
    assert chosen(best_config(rows)) == ("qw_precision", "shared", 3)


def test_tie_prefers_strategy_order_then_metric_order():
    later_strategy = STRATEGIES[1]
    rows = table([("precision", later_strategy, 3, 0.9), ("lift", "shared", 3, 0.9)])
    assert chosen(best_config(rows)) == ("lift", "shared", 3)
    rows = table([(METRIC_NAMES[3], "shared", 3, 0.9), (METRIC_NAMES[1], "shared", 3, 0.9)])
    assert chosen(best_config(rows)) == (METRIC_NAMES[1], "shared", 3)


def test_higher_f1_beats_tie_breakers():
    rows = table([("precision", "shared", 1, 0.80), ("wracc", "two_stage", 10, 0.81)])
    assert chosen(best_config(rows)) == ("wracc", "two_stage", 10)


def test_random_and_all_never_selected():
    rows = table([("precision", "random", 1, 1.0), ("precision", "all", 0, 1.0), ("lift", "per_class", 5, 0.5)])
    selected = select_configs(rows)
    topk_scopes = selected[selected["scope"] != "unpruned"]
    assert not topk_scopes["strategy"].isin(["random", "all"]).any()
    assert not selected["strategy"].eq("random").any()
    assert chosen(selected[selected["scope"] == "overall"].iloc[0]) == ("lift", "per_class", 5)


def test_unpruned_scope_chooses_only_among_the_votes_of_all_candidates():
    rows = table(
        [
            ("precision", "all", 0, 0.6), ("wracc", "all", 0, 0.8), ("lift", "all", 0, 0.8),
            ("precision", "shared", 1, 0.99), ("precision", "random", 1, 1.0),
        ]
    )  # fmt: skip
    selected = select_configs(rows)
    unpruned = selected[selected["scope"] == "unpruned"]
    assert len(unpruned) == 1 and unpruned["scope_value"].iloc[0] == "-"
    first_in_order = min(("wracc", "lift"), key=METRIC_NAMES.index)  # the tie goes to the metric order
    assert chosen(unpruned.iloc[0]) == (first_in_order, "all", 0)
    assert unpruned["n_tied"].iloc[0] == 2 and unpruned["val_f1"].iloc[0] == 0.8


def test_topk_vs_unpruned_pairs_the_two_validated_choices_per_split():
    parts = []
    for split, (top_f1, full_f1) in enumerate([(0.9, 0.8), (0.7, 0.75)]):
        validation = table([("precision", "shared", 1, 0.9), ("lift", "all", 0, 0.5), ("wracc", "all", 0, 0.6)])
        selected = select_configs(validation)
        selected.insert(0, "split", split)
        grid = table([("precision", "shared", 1, top_f1), ("lift", "all", 0, 0.1), ("wracc", "all", 0, full_f1)])
        grid = grid.rename(columns={"val_f1": "f1"}).assign(accuracy=0.5, precision=0.5, recall=0.5, mean_retained=1.0)
        parts.append(attach_test_scores(selected, grid))
    paired = topk_vs_unpruned(pd.concat(parts, ignore_index=True))
    assert list(paired["split"]) == [0, 1]
    assert list(paired["topk_metric"]) == ["precision", "precision"] and list(paired["unpruned_metric"]) == ["wracc"] * 2
    np.testing.assert_allclose(paired["f1_difference"], [0.1, -0.05])


def test_scopes_and_test_score_is_only_looked_up():
    rows = [(m, s, k, 0.5) for m in ("precision", "qw_precision") for s in ("shared", "per_class") for k in K_VALUES]
    rows += [(m, "all", 0, 0.4) for m in ("precision", "qw_precision")]
    validation = table(rows)
    validation.loc[(validation["metric"] == "qw_precision") & (validation["k"] == 3), "val_f1"] = 0.7
    selected = select_configs(validation)
    assert set(selected["scope"]) == set(SCOPES)
    overall = selected[selected["scope"] == "overall"].iloc[0]
    assert chosen(overall) == ("qw_precision", "shared", 3)
    k1 = selected[(selected["scope"] == "per_k_shared") & (selected["scope_value"] == "1")].iloc[0]
    assert chosen(k1) == ("precision", "shared", 1)  # all tie at k = 1: first metric wins

    # a test table in which another configuration is far better must not change the choice
    test = validation.rename(columns={"val_f1": "f1"})
    test = test.assign(accuracy=0.0, precision=0.0, recall=0.0, mean_retained=1.0)
    test.loc[test["k"] == 10, "f1"] = 1.0
    with_test = attach_test_scores(selected, test)
    assert chosen(with_test[with_test["scope"] == "overall"].iloc[0]) == ("qw_precision", "shared", 3)
    assert with_test[with_test["scope"] == "overall"]["test_f1"].iloc[0] == 0.7


def synthetic_dataset(n=80):
    """Two shifted Gaussian classes in three dimensions."""
    generator = rng(0)
    y = np.repeat([0, 1], n // 2)
    X = generator.normal(size=(n, 3)) + y[:, None] * 1.5
    return Dataset(
        name="toy", title="toy", X=X, y=y.astype(np.int64), ids=np.arange(n), feature_names=("a", "b", "c"),
        target_name="y", positive_label=1, class_names={0: "zero", 1: "one"},
    )  # fmt: skip


def test_end_to_end_tiny():
    dataset = synthetic_dataset()
    tables = run_dataset(dataset, n_splits=2, jobs=1, n_draws=2)
    grid = tables["grid"]
    assert set(grid["split"]) == {0, 1}
    for rule in ("classical_rule", "accepted_share"):
        assert ((grid["strategy"] == rule) & (grid["k"] == 0)).sum() == 2
    assert np.allclose(tables["rules"][["frac_no_accepted", "frac_one_class", "frac_contradictory"]].sum(axis=1), 1)
    assert (tables["validated"]["n_tied"] >= 1).all()
    random = grid[grid["strategy"] == "random"]
    assert random["f1_std_draws"].notna().all() and grid[grid["strategy"] != "random"]["f1_std_draws"].isna().all()
    assert not tables["validation"]["strategy"].eq("random").any()
    assert grid["f1"].between(0, 1).all()
    predictions = tables["predictions"]
    assert len(predictions) == 24 and predictions.columns[:2].tolist() == ["id", "y_true"]
    assert set(tables["ablation"].columns) == {"split", "metric", "k", "f1_weighted", "f1_count"}
    assert len(grid_summary(grid)) == len(grid) // 2
    assert len(validated_summary(tables["validated"])) == len(tables["validated"]) // 2

    again = run_dataset(dataset, n_splits=2, jobs=2, n_draws=2)  # worker count must not matter
    pd.testing.assert_frame_equal(grid, again["grid"])
    pd.testing.assert_frame_equal(tables["validated"], again["validated"])


def test_slide_figure_writes_a_png(tmp_path, monkeypatch):
    """Synthetic tables with the columns of the saved ones: the test must not need results of an earlier run."""
    import experiments.common as common
    from experiments.e03_lazy_grid import FIGURE_METRIC, figure_slide_f1_vs_k, slide_bars

    monkeypatch.setattr(common, "FIGURES", tmp_path)
    rows = [(FIGURE_METRIC, "shared", k, 0.99 - 0.001 * i) for i, k in enumerate(K_VALUES)]
    rows += [(FIGURE_METRIC, "random", k, 0.45 + 0.05 * i) for i, k in enumerate(K_VALUES)]
    rows += [(FIGURE_METRIC, "all", 0, 0.97), ("precision", "shared", 1, 0.5)]
    summary = pd.DataFrame(rows, columns=["metric", "strategy", "k", "f1_mean"]).assign(n_splits=10)
    baselines = pd.DataFrame({"model": ["knn", "svm_rbf", "decision_tree"], "f1_mean": [0.998, 1.0, 0.98]})
    validated = pd.DataFrame({"scope": ["overall", "unpruned"], "test_f1_mean": [0.9986, 0.9956]})

    bars = slide_bars(summary, baselines, validated, FIGURE_METRIC)
    assert len(bars) == len(K_VALUES) + 4 and all(0.0 <= value <= 1.0 for _, value, _ in bars)
    values = {label: value for label, value, _ in bars}
    assert values["all candidates, metric chosen by validation"] == 0.9956  # the scope "unpruned", not "overall"
    assert values[f"all candidates, {FIGURE_METRIC} weights"] == 0.97
    assert values[f"random top-{K_VALUES[-1]} (best k), same weights"] == 0.45 + 0.05 * (len(K_VALUES) - 1)
    assert values["best baseline (svm_rbf)"] == 1.0
    assert len(slide_bars(summary, None, None, FIGURE_METRIC)) == len(K_VALUES) + 2  # optional tables left out

    for name in ("banknote", "transfusion", "wdbc"):  # the slide uses banknote; the others must not fail
        figure_slide_f1_vs_k(name, summary, baselines, validated)
        path = tmp_path / f"slide_f1_vs_k_{name}.png"
        assert path.exists() and path.stat().st_size > 0
    first = (tmp_path / "slide_f1_vs_k_banknote.png").read_bytes()
    figure_slide_f1_vs_k("banknote", summary)  # without the optional tables the figure still draws
    figure_slide_f1_vs_k("banknote", summary, baselines, validated)
    assert (tmp_path / "slide_f1_vs_k_banknote.png").read_bytes() == first  # deterministic drawing