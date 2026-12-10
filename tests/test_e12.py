"""Comparison table of experiments/e12_extensions.py: cross-checks, settings, rows and rendering on a toy dataset."""
import numpy as np
import pandas as pd
import pytest

import experiments.e12_extensions as e12
from experiments.e11_own_metric import M_VALUES
from src.config import K_VALUES, rng
from src.data import Dataset, repeated_splits
from src.evaluation import classification_scores
from src.lazy_classifier import LazyTopKClassifier


def toy_dataset(n: int = 80) -> Dataset:
    generator = rng(3)
    y = np.repeat([0, 1], n // 2)
    X = np.round(generator.normal(size=(n, 3)) + y[:, None] * 1.2, 1)  # rounding creates ties
    return Dataset(
        name="toy", title="toy", X=X, y=y.astype(np.int64), ids=np.arange(n), feature_names=("a", "b", "c"),
        target_name="y", positive_label=1, class_names={0: "zero", 1: "one"},
    )  # fmt: skip


@pytest.fixture(scope="module")
def toy_parts():
    dataset = toy_dataset()
    return dataset, {part: e12.compute(dataset, part)[2] for part in e12.PARTS}


@pytest.fixture
def toy_table(toy_parts, tmp_path, monkeypatch):
    """Table of the toy dataset with its stored grid in a temporary results directory."""
    dataset, parts = toy_parts
    monkeypatch.setattr(e12, "dataset_dir", lambda name: tmp_path / name)
    (tmp_path / dataset.name).mkdir()
    parts["grid"].to_csv(tmp_path / dataset.name / "lazy_grid_splits.csv", index=False)
    return dataset, parts, e12.assemble(dataset.name, parts)


def test_close_is_relative_above_one():
    assert e12.close(448.4444444, 448.44444444444)  # 10 significant digits, as stored by save_table
    assert e12.close(0.5, 0.5 + 5e-10)
    assert not e12.close(0.5, 0.5 + 5e-9)


def test_check_grid_detects_a_difference(toy_parts):
    _, parts = toy_parts
    grid = parts["grid"]
    e12.check_grid(grid, grid.copy())
    changed = grid.copy()
    changed.loc[changed.index[0], "f1"] += 1e-6
    with pytest.raises(RuntimeError, match="f1"):
        e12.check_grid(grid, changed)


def test_constraint_settings_start_unconstrained():
    settings = e12.constraint_settings(toy_dataset())
    for constraint, unconstrained in (("width", None), ("support", 1), ("length", 3)):
        values = [(value, level) for name, value, level, _ in settings if name == constraint]
        assert values[0] == (unconstrained, 0)
        assert [level for _, level in values] == list(range(len(values)))
    assert [v for name, v, _, _ in settings if name == "length"] == [3, 2, 1]


def test_initial_version_matches_the_naive_classifier(toy_parts):
    dataset, parts = toy_parts
    train, test = repeated_splits(dataset.y)[0]
    for k in K_VALUES:
        model = LazyTopKClassifier("qw_precision", "shared", k, backend="naive").fit(dataset.X[train], dataset.y[train])
        expected = classification_scores(dataset.y[test], model.predict(dataset.X[test]))
        assert parts["backends"][("qw_precision", k)]["f1"] == pytest.approx(expected["f1"], abs=1e-12)


def test_own_metric_retained_and_choice(toy_parts):
    _, parts = toy_parts
    for item in parts["own"]:
        assert item["m"] in M_VALUES
        assert item["outcome"]["mean_retained"] <= item["k"]


def test_table_rows_and_columns(toy_table):
    _, parts, table = toy_table
    assert list(table.columns) == e12.COLUMNS
    assert set(table["tier"]) == {"good", "excellent"}
    numeric = table[table["source"] != "pointer"]
    assert np.allclose(numeric["delta_f1"], numeric["ext_f1"] - numeric["initial_f1"])
    reference = parts["grid"].set_index(["metric", "strategy", "k"])
    for row in numeric.itertuples():
        expected_k = row.k if row.k in K_VALUES else e12.REFERENCE_K
        assert row.initial_f1 == pytest.approx(reference.loc[("qw_precision", "shared", expected_k), "f1"])
    metrics = table[table["extension"] == "more than five ranking metrics"]
    assert len(metrics) == len(e12.METRIC_NAMES) * len(K_VALUES)
    qwp = metrics[metrics["extended_config"].str.startswith("qw_precision/")]
    assert (qwp["delta_f1"] == 0).all()  # the reference compared with itself


def test_data_dependent_settings_use_inner_folds(toy_table):
    _, _, table = toy_table
    chosen = table[table["extension"].isin(["description-size constraint", "abstention"])]
    assert len(chosen) == 3 * len(K_VALUES) + 1
    assert chosen["setting_choice"].str.contains("inner folds of the training part").all()
    assert chosen["setting_choice"].str.contains("test part not used").all()
    assert chosen["chosen_setting"].notna().all()
    abstention = table[table["extension"] == "abstention"].iloc[0]
    assert 0.0 <= abstention["ext_abstention_rate"] <= 1.0


def test_cross_check_rejects_a_different_choice(toy_parts, tmp_path, monkeypatch):
    dataset, parts = toy_parts
    monkeypatch.setattr(e12, "dataset_dir", lambda name: tmp_path / name)
    (tmp_path / dataset.name).mkdir()
    rows = parts["constraints"]
    stored = pd.DataFrame(
        [{"split": 0, "constraint": r["constraint"], "metric": "qw_precision", "strategy": "shared", "k": r["k"],
          "chosen_value": r["value"], "test_f1_chosen": r["outcome"]["f1"]} for r in rows]
    )  # fmt: skip
    stored.to_csv(tmp_path / dataset.name / "constraints_validated.csv", index=False)
    assert e12.check_constraints(dataset.name, rows).startswith("choice and test F1 equal")
    stored.loc[0, "test_f1_chosen"] += 0.01
    stored.to_csv(tmp_path / dataset.name / "constraints_validated.csv", index=False)
    with pytest.raises(RuntimeError):
        e12.check_constraints(dataset.name, rows)


def test_markdown_groups_by_tier(toy_table):
    dataset, _, table = toy_table
    text = e12.markdown(dataset.name, table, n_test=24, n_train=56)
    assert text.index("## Good tier") < text.index("## Excellent tier")
    for extension in table["extension"].unique():
        assert f"### {extension}" in text
    assert "split 0" in text and "naive coverage backend" in text
