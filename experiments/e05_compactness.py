"""Explanation compactness of lazy top-k against baselines, and the F1 / size / time trade-off.

Wall-clock values in ``results/runtime/`` vary between runs by up to about 30% under machine load.

1. Compactness of the lazy classifier on the fixed split (split 0), per test
   prediction: retained candidates (rules), interval conditions (rules x number
   of features: every candidate box has one interval per feature), and the
   evidence a reader may inspect (supporters and opposers per retained
   candidate, and their sum over the retained candidates). Configurations:
   ``qw_precision`` (precision x locality, the README hybrid) and
   ``graded_hypothesis`` with strategy ``shared`` for every k, both with
   strategy ``all`` (no pruning), the configuration chosen by inner validation
   on split 0 (scope "overall" of ``lazy_validated.csv``), and the two rules
   without ranking, whose explanation is the set of accepted candidates (no
   opposers, at least two supporters). The fixed-split labels are recomputed
   and asserted equal to ``predictions_fixed_split.csv`` / ``lazy_grid_splits.csv``
   of experiment e03, so the sizes belong to exactly the evaluated predictions.
2. Trade-off table: one row per lazy configuration and per baseline with the
   mean and std of test F1 over the 10 splits (read from ``lazy_grid_summary.csv``,
   ``lazy_validated_summary.csv`` and ``baselines_summary.csv``; no F1 is
   recomputed here) and the explanation size per prediction on the fixed split.
   Baseline sizes come from ``baselines_summary.csv`` (``units_per_prediction``):
   decision-path conditions for the tree, conditions summed over all trees for
   the forest and XGBoost, stored neighbour values for kNN, coefficients for
   logistic regression, support vectors for the SVM. Units differ between model
   families; only rows whose unit is a count of single-feature conditions
   (lazy top-k, decision tree, random forest, XGBoost) are like-for-like
   (``conditions_unit``). The validated configuration may differ between
   splits; its size is that of the split-0 choice.
3. Prediction time per query for the same rows on the fixed split: lazy
   configurations with ``LazyTopKClassifier.predict_one`` (rules without
   ranking: candidate generation + rule vote), baselines refitted on the split-0
   training part with the parameters e02 chose by inner validation
   (``baselines_splits.csv``), timed both as a batch (``predict`` of the whole
   test part / n) and one row at a time. Best of ``REPEATS``.

Outputs
-------
* ``results/<dataset>/compactness.csv``  lazy explanation sizes on the fixed split (deterministic).
* ``results/<dataset>/tradeoff.csv``     F1 over splits, size and unit per model (deterministic).
* ``results/runtime/tradeoff_timing.csv`` prediction ms per query (wall clock).
* ``reports/figures/tradeoff_<dataset>.png`` F1 against explanation size (log x); for banknote also the
  slide version ``slide_tradeoff_banknote.png``.

Run: ``.venv/bin/python -m experiments.e05_compactness [--datasets banknote wdbc]``
"""
from __future__ import annotations

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import RUNTIME, context_for, dataset_dir, save_figure, save_table
from experiments.e03_lazy_grid import (
    GRID, INK, MUTED, PALETTE, RULE_STRATEGY, SLIDE_DATASET, SLIDE_FONT, SLIDE_SIZE, config_label,
)  # fmt: skip
from experiments.e04_runtime import best_ms, seeded_subset
from src.baselines import BASELINE_NAMES, BASELINES, MODEL_STEP
from src.candidate_generation import generate_candidates
from src.config import ABSTAIN, K_VALUES, SEED, TWO_STAGE_M
from src.data import DATASET_NAMES, Dataset, fixed_split, load_dataset
from src.evaluation import classification_scores
from src.lazy_classifier import LazyTopKClassifier
from src.ranking_metrics import score
from src.topk_selection import Ranking, accepted_share_vote, classical_rule_vote, two_stage_shortlist

REPEATS = 3
FIXED_METRICS = ("qw_precision", "graded_hypothesis")  # configurations fixed in advance
RULE_MIN_SUPPORT = 2  # acceptance rule of the reference example
RULE_VOTES = {"classical_rule": classical_rule_vote, "accepted_share": accepted_share_vote}
assert set(RULE_VOTES) == set(RULE_STRATEGY.values())
N_LATENCY_ROWS = 50  # baseline single-row latency: seeded test rows
LATENCY_KEY = 5  # key of that subset in rng(SEED, ...)
CONDITION_UNITS = {"conditions on the decision path", "conditions on the decision paths of all trees"}
LAZY_UNIT = "interval conditions of the retained candidates"
RULE_UNIT = "interval conditions of the accepted candidates"


# ---------------------------------------------------------------------------- configurations


def lazy_configs(validated: tuple[str, str, int]) -> list[tuple[str, str, int]]:
    """Ranked configurations measured here: fixed metrics x shared x k, fixed metrics x all, the validated one."""
    configs = [(m, "shared", k) for m in FIXED_METRICS for k in K_VALUES]
    configs += [(m, "all", 0) for m in FIXED_METRICS]
    return configs + ([validated] if validated not in configs else [])


def validated_config(name: str) -> tuple[str, str, int]:
    """Split-0 choice of scope "overall" in ``lazy_validated.csv`` (inner validation, training data only)."""
    table = pd.read_csv(dataset_dir(name) / "lazy_validated.csv")
    row = table[(table["split"] == 0) & (table["scope"] == "overall")].iloc[0]
    return row["metric"], row["strategy"], int(row["k"])


# ---------------------------------------------------------------------------- 1. compactness


def explanation_record(cs, chosen: np.ndarray, label) -> dict:
    """Size of one explanation: rules, conditions and the evidence of the chosen candidates."""
    tp, fp = cs.tp[chosen], cs.fp[chosen]
    return {"label": label, "rules": len(chosen), "conditions": len(chosen) * cs.context.d,
            "supporters_per_rule": float(tp.mean()) if len(chosen) else np.nan,
            "opposers_per_rule": float(fp.mean()) if len(chosen) else np.nan,
            "evidence_objects": int(tp.sum() + fp.sum())}


def explain_query(cs, configs) -> dict:
    """Explanation records of one candidate set under every ranked configuration and both rules."""
    out, scores = {}, {}
    shortlist = two_stage_shortlist(cs, TWO_STAGE_M)
    for metric, strategy, k in configs:
        if metric not in scores:
            scores[metric] = score(cs, metric)
        retained, _, decision = Ranking(cs, scores[metric]).decide(strategy, k, shortlist=shortlist)
        out[(metric, strategy, k)] = explanation_record(cs, retained, cs.context.classes[decision.label_idx])
    accepted = np.flatnonzero(cs.accepted(RULE_MIN_SUPPORT))
    for strategy, rule_vote in RULE_VOTES.items():
        decision = rule_vote(cs, RULE_MIN_SUPPORT)
        label = None if decision.abstained else cs.context.classes[decision.label_idx]
        out[("-", strategy, 0)] = explanation_record(cs, accepted, label)
    return out


def summarize_records(records: list[dict], d: int) -> dict:
    """Mean / median / max sizes over queries; evidence means skip queries without chosen candidates."""
    table = pd.DataFrame(records)
    return {"rules_mean": table["rules"].mean(), "rules_median": table["rules"].median(),
            "rules_max": int(table["rules"].max()), "conditions_mean": table["rules"].mean() * d,
            "supporters_per_rule_mean": table["supporters_per_rule"].mean(),
            "opposers_per_rule_mean": table["opposers_per_rule"].mean(),
            "evidence_objects_mean": table["evidence_objects"].mean(),
            "frac_empty_explanation": float((table["rules"] == 0).mean())}


def compactness(dataset: Dataset, train, test, configs) -> tuple[pd.DataFrame, dict]:
    """Per configuration: explanation sizes over the fixed-split test queries, F1 and abstention rate.

    Also returns the predicted labels of every row (model name -> array), ABSTAIN for abstentions.
    """
    context = context_for(dataset, train)
    per_query = [explain_query(generate_candidates(context, q), configs) for q in dataset.X[test]]
    rows, all_labels = [], {}
    for key in per_query[0]:
        records = [q[key] for q in per_query]
        labels = np.array([ABSTAIN if r["label"] is None else r["label"] for r in records])
        all_labels[label_of(key)] = labels
        scores = classification_scores(dataset.y[test], labels)
        rows.append({"dataset": dataset.name, "model": label_of(key), "metric": key[0], "strategy": key[1],
                     "k": key[2], "n_queries": len(records), "n_features": context.d,
                     **summarize_records(records, context.d), "f1_split0": scores["f1"],
                     "abstention_rate_split0": scores["abstention_rate"]})
    return pd.DataFrame(rows), all_labels


def label_of(key: tuple[str, str, int]) -> str:
    """Readable row name: ``metric/strategy/k=..``, ``metric/all`` or the rule name."""
    metric, strategy, k = key
    if metric == "-":
        return strategy
    return f"{metric}/all" if strategy == "all" else config_label(metric, strategy, k)


def check_against_e03(name: str, table: pd.DataFrame, labels: dict, validated: tuple[str, str, int]) -> None:
    """Assert that recomputed fixed-split labels and F1 equal those stored by e03."""
    predictions = pd.read_csv(dataset_dir(name) / "predictions_fixed_split.csv")
    grid = pd.read_csv(dataset_dir(name) / "lazy_grid_splits.csv")
    grid = grid[grid["split"] == 0]
    for row in table.itertuples():
        column = row.model if row.model in predictions else None
        if (row.metric, row.strategy, row.k) == validated:
            column = f"validated_overall:{config_label(*validated)}"
        if column is not None:
            assert np.array_equal(predictions[column].to_numpy(), labels[row.model]), f"{name} {row.model} labels"
        stored = grid[(grid["metric"] == row.metric) & (grid["strategy"] == row.strategy) & (grid["k"] == row.k)]
        assert len(stored) == 1 and np.isclose(stored["f1"].iloc[0], row.f1_split0), f"{name} {row.model} F1"


# ---------------------------------------------------------------------------- 2. trade-off table


def lazy_tradeoff(name: str, compact: pd.DataFrame, validated: tuple[str, str, int]) -> pd.DataFrame:
    """Lazy rows: F1 over splits from e03 summaries, size from ``compact``."""
    grid = pd.read_csv(dataset_dir(name) / "lazy_grid_summary.csv")
    overall = pd.read_csv(dataset_dir(name) / "lazy_validated_summary.csv").query("scope == 'overall'").iloc[0]
    rows = []
    for row in compact.itertuples():
        stats = grid[(grid["metric"] == row.metric) & (grid["strategy"] == row.strategy) & (grid["k"] == row.k)]
        rows.append({"model": row.model, "family": "lazy", "metric": row.metric, "strategy": row.strategy,
                     "k": row.k, "f1_mean": stats["f1_mean"].iloc[0], "f1_std": stats["f1_std"].iloc[0],
                     "n_splits": int(stats["n_splits"].iloc[0]), "f1_source": "lazy_grid_summary.csv",
                     "size_per_prediction": row.conditions_mean,
                     "unit": RULE_UNIT if row.metric == "-" else LAZY_UNIT, "rules_per_prediction": row.rules_mean})
    validated_row = compact[compact["model"] == config_label(*validated)].iloc[0]
    rows.append({"model": f"validated (split 0: {config_label(*validated)})", "family": "lazy validated",
                 "metric": validated[0], "strategy": validated[1], "k": validated[2],
                 "f1_mean": overall["test_f1_mean"], "f1_std": overall["test_f1_std"],
                 "n_splits": int(overall["n_splits"]), "f1_source": "lazy_validated_summary.csv (scope overall)",
                 "size_per_prediction": validated_row["conditions_mean"], "unit": LAZY_UNIT,
                 "rules_per_prediction": validated_row["rules_mean"]})
    return pd.DataFrame(rows)


def baseline_tradeoff(name: str) -> pd.DataFrame:
    """Baseline rows from ``baselines_summary.csv``; size is the split-0 value, like the lazy sizes."""
    summary = pd.read_csv(dataset_dir(name) / "baselines_summary.csv")
    return pd.DataFrame({
        "model": summary["model"], "family": "baseline", "metric": "-", "strategy": "-", "k": 0,
        "f1_mean": summary["f1_mean"], "f1_std": summary["f1_std"], "n_splits": summary["n_splits"],
        "f1_source": "baselines_summary.csv", "size_per_prediction": summary["units_per_prediction_split0"],
        "unit": summary["unit"], "rules_per_prediction": np.nan,
        "size_mean_over_splits": summary["units_per_prediction_mean"],
    })


def tradeoff_table(name: str, compact: pd.DataFrame, validated) -> pd.DataFrame:
    """Lazy and baseline rows with a flag for condition-count units (the like-for-like comparison)."""
    table = pd.concat([lazy_tradeoff(name, compact, validated), baseline_tradeoff(name)], ignore_index=True)
    table["conditions_unit"] = table["unit"].isin(CONDITION_UNITS | {LAZY_UNIT, RULE_UNIT})
    table.insert(0, "dataset", name)
    return table


# ---------------------------------------------------------------------------- 3. timing


def refit_baseline(name: str, X_train, y_train, params_json: str):
    """Baseline ``name`` with the parameters e02 chose by inner validation, refitted on the training part."""
    spec = BASELINES[name]
    prefix = f"{MODEL_STEP}__" if spec.scaled else ""
    params = {prefix + key: value for key, value in json.loads(params_json).items()}
    return spec.factory(SEED).set_params(**params).fit(X_train, y_train)


def lazy_timing(dataset: Dataset, train, test, configs) -> list[dict]:
    """Mean and median ms per query of ``predict_one`` (rules: generation + rule vote)."""
    X_train, y_train, X_test = dataset.X[train], dataset.y[train], dataset.X[test]
    rows = []
    for metric, strategy, k in configs:
        model = LazyTopKClassifier(metric, strategy, max(k, 1)).fit(X_train, y_train, ids=dataset.ids[train])
        ms = [best_ms(lambda q=q: model.predict_one(q), REPEATS) for q in X_test]
        rows.append({"model": label_of((metric, strategy, k)), "single_query_mean_ms": np.mean(ms),
                     "single_query_median_ms": np.median(ms)})
    context = context_for(dataset, train)
    for strategy, rule_vote in RULE_VOTES.items():
        ms = [best_ms(lambda q=q: rule_vote(generate_candidates(context, q), RULE_MIN_SUPPORT), REPEATS)
              for q in X_test]
        rows.append({"model": strategy, "single_query_mean_ms": np.mean(ms), "single_query_median_ms": np.median(ms)})
    return rows


def baseline_timing(dataset: Dataset, train, test) -> list[dict]:
    """Batch and single-row prediction ms per query of the refitted split-0 baselines; checks their split-0 F1."""
    splits = pd.read_csv(dataset_dir(dataset.name) / "baselines_splits.csv").query("split == 0").set_index("model")
    X_test = dataset.X[test]
    rows_idx = seeded_subset(len(test), N_LATENCY_ROWS, LATENCY_KEY)
    rows = []
    for name in BASELINE_NAMES:
        model = refit_baseline(name, dataset.X[train], dataset.y[train], splits.loc[name, "params"])
        f1 = classification_scores(dataset.y[test], model.predict(X_test))["f1"]
        assert np.isclose(f1, splits.loc[name, "f1"]), f"{dataset.name} {name}: refit F1 differs from e02"
        single = [best_ms(lambda i=i: model.predict(X_test[i:i + 1]), REPEATS) for i in rows_idx]
        rows.append({"model": name, "batch_ms_per_query": best_ms(lambda: model.predict(X_test)) / len(test),
                     "single_query_mean_ms": np.mean(single), "single_query_median_ms": np.median(single)})
    return rows


def timing_table(dataset: Dataset, train, test, configs) -> pd.DataFrame:
    """Prediction time per query of every trade-off row on the fixed split."""
    table = pd.DataFrame(lazy_timing(dataset, train, test, configs) + baseline_timing(dataset, train, test))
    table.insert(0, "dataset", dataset.name)
    table.insert(2, "n_test", len(test))
    return table


# ---------------------------------------------------------------------------- figure

SHORT_UNIT = {"stored feature values of the k neighbours": "neighbour values", "support vectors": "support vectors",
              "coefficients and intercept": "coefficients"}
OFF_SCALE = 0.3  # single points this far below the median plotted F1 are listed in the note instead


def point_label(row) -> str:
    """Short label of a single point: the validated configuration or a model name."""
    return "validated" if row.family == "lazy validated" else row.model


LABEL_OFFSETS = ((5, -9, "left", "top"), (5, 6, "left", "bottom"), (-5, 6, "right", "bottom"), (-5, -9, "right", "top"),
                 (0, 9, "center", "bottom"), (0, -10, "center", "top"), (8, 16, "left", "bottom"),
                 (-8, 16, "right", "bottom"), (8, -18, "left", "top"),
                 (-8, -18, "right", "top"), (0, 24, "center", "bottom"),
                 (0, -26, "center", "top"))  # (dx, dy points, ha, va), tried in this order


def place_labels(fig, ax, labels: list[tuple[str, float, float]]) -> None:
    """Annotate (text, x, y) points; each label takes the first offset whose box overlaps no marker or earlier label."""
    renderer = fig.canvas.get_renderer()
    pixels = ax.transData.transform([(x, y) for _, x, y in labels])
    inside = ax.get_window_extent(renderer)
    taken = [(px - 6, py - 6, px + 6, py + 6) for px, py in pixels]  # every marker, 12 px square
    for (text, x, y), (px, py) in zip(labels, pixels):
        for dx, dy, ha, va in LABEL_OFFSETS:
            note = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK,
                               ha=ha, va=va)  # fmt: skip
            box = note.get_window_extent(renderer)
            clash = not inside.contains(box.x0, box.y0) or not inside.contains(box.x1, box.y1) or any(
                box.x0 < x1 and x0 < box.x1 and box.y0 < y1 and y0 < box.y1 for x0, y0, x1, y1 in taken)
            if not clash:
                break
            note.remove()
        else:  # every offset clashes: keep the last one rather than drop the label
            note = ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=7, color=INK,
                               ha=ha, va=va)  # fmt: skip
            box = note.get_window_extent(renderer)
        taken.append((box.x0, box.y0, box.x1, box.y1))


def figure_note(table: pd.DataFrame, off_scale: pd.DataFrame) -> str:
    """Text under the axes: rows whose unit is not a condition count, and points left off the scale."""
    lines = ["Not comparable (other units): " + "; ".join(
        f"{r.model} F1 {r.f1_mean:.3f}, {r.size_per_prediction:.3g} {SHORT_UNIT.get(r.unit, r.unit)}"
        for r in table[~table["conditions_unit"]].itertuples())]
    if len(off_scale):
        lines.append("Off scale: " + "; ".join(f"{point_label(r)} F1 {r.f1_mean:.3f} at {r.size_per_prediction:.4g}"
                                                 for r in off_scale.itertuples()))
    lines.append("Sizes on the fixed split; F1 over 10 splits. Lazy: rules x features interval conditions.")
    return "\n".join(lines)


def figure_tradeoff(name: str, table: pd.DataFrame) -> None:
    """F1 (mean +- std over splits) against explanation size in conditions per prediction (log x)."""
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    lazy = table[table["family"] == "lazy"]
    lines = lazy[lazy["metric"].isin(FIXED_METRICS)]
    singles = table[(table["conditions_unit"] & (table["family"] == "baseline"))
                    | ((table["family"] == "lazy") & (table["metric"] == "-"))
                    | (table["family"] == "lazy validated")]
    floor = np.median(pd.concat([lines, singles])["f1_mean"]) - OFF_SCALE
    off_scale = singles[singles["f1_mean"] < floor]
    singles = singles[singles["f1_mean"] >= floor]
    labels = []  # (text, x, y) of every annotated point, placed once the axes are final
    for i, (color, metric) in enumerate(zip(PALETTE, FIXED_METRICS)):
        line = lines[(lines["metric"] == metric) & (lines["strategy"] == "shared")].sort_values("k")
        ax.errorbar(line["size_per_prediction"], line["f1_mean"], yerr=line["f1_std"], color=color, marker="o",
                    linewidth=2, markersize=5, capsize=0, elinewidth=1, label=f"{metric}/shared top-k")
        if i == 0:
            labels += [(f"k={row.k}", row.size_per_prediction, row.f1_mean) for row in line.itertuples()]
        unpruned = lines[(lines["metric"] == metric) & (lines["strategy"] == "all")]
        ax.scatter(unpruned["size_per_prediction"], unpruned["f1_mean"], marker="s", s=40, color=color, zorder=3,
                   label=f"{metric}/all (no pruning)")
    for row in singles.itertuples():
        color = INK if row.family == "baseline" else PALETTE[2]
        ax.scatter(row.size_per_prediction, row.f1_mean, s=40, color=color, zorder=3)
        labels.append((point_label(row), row.size_per_prediction, row.f1_mean))
    ax.scatter([], [], color=INK, label="baseline (tree, forest, XGBoost)")
    ax.scatter([], [], color=PALETTE[2], label="validated config / rule without ranking")
    ax.set_xscale("log")
    ax.set_xlabel("interval / split conditions per prediction (log scale)", color=INK)
    ax.set_ylabel("test F1, mean ± std over 10 splits", color=INK)
    ax.set_title(f"{name}: F1 against explanation size", fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    ax.set_xlim(right=ax.get_xlim()[1] * 2)
    ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    place_labels(fig, ax, [label for label in labels if not label[0].startswith("k=")]
                 + [label for label in labels if label[0].startswith("k=")])  # model names get the closest spots
    fig.text(0.01, -0.02, figure_note(table, off_scale), fontsize=7, color=MUTED, va="top", wrap=True)
    save_figure(fig, f"tradeoff_{name}")


SLIDE_METRIC = "qw_precision"  # the lazy line of the slide figure
SLIDE_BASELINES = {"decision_tree": "decision tree", "random_forest": "random forest", "xgboost": "XGBoost"}
SLIDE_ALL = "all candidates,\nsame metric"  # the vote of all candidates with the weights of SLIDE_METRIC
SLIDE_OFFSETS = {"decision tree": (-16, -16, "left", "top"), "random forest": (0, -16, "center", "top"),
                 "XGBoost": (0, 14, "center", "bottom"), SLIDE_ALL: (0, 14, "center", "bottom")}


def slide_size(row: pd.Series) -> float:
    """Conditions per prediction for the slide: the mean over the splits where the table has it (the tree
    models, whose F1 is also a mean over the splits), otherwise the exact size of the lazy explanation."""
    mean_size = row.get("size_mean_over_splits")
    return float(row["size_per_prediction"] if pd.isna(mean_size) else mean_size)


def figure_slide_tradeoff(name: str, table: pd.DataFrame) -> None:
    """Slide version of the trade-off figure: few labelled points, no footnotes (rows of ``tradeoff.csv``).

    Sizes are read with ``slide_size``, so the tree models stand at their mean size over the splits.
    """
    font = SLIDE_FONT
    line = table[(table["family"] == "lazy") & (table["metric"] == SLIDE_METRIC) & (table["strategy"] == "shared")]
    line = line.sort_values("k")
    unpruned = table[(table["family"] == "lazy") & (table["metric"] == SLIDE_METRIC) & (table["strategy"] == "all")]
    points = [(SLIDE_ALL, unpruned.iloc[0], PALETTE[0], "s")]
    for model, label in SLIDE_BASELINES.items():
        points.append((label, table[(table["family"] == "baseline") & (table["model"] == model)].iloc[0], INK, "D"))
    fig, ax = plt.subplots(figsize=SLIDE_SIZE)
    ax.plot(line["size_per_prediction"], line["f1_mean"], color=PALETTE[0], linewidth=4, marker="o", markersize=12,
            zorder=3)
    for i, row in enumerate(line.itertuples()):
        dy = 14 if i % 2 == 0 else -16  # alternate above / below: the points lie almost on one level
        ax.annotate(f"k={row.k}", (row.size_per_prediction, row.f1_mean), xytext=(0, dy), textcoords="offset points",
                    ha="center", va="bottom" if dy > 0 else "top", fontsize=font, color=PALETTE[0], fontweight="bold")
    levels = line.groupby("f1_mean", sort=False)["k"].apply(lambda ks: ",".join(map(str, ks)))
    ax.annotate("lazy top-k:\n" + "\n".join(f"k={ks}: {f1:.4f}" for f1, ks in levels.items()),
                (0.07, 0.57), xycoords="axes fraction", ha="left", va="center", fontsize=font, color=PALETTE[0])
    for label, row, color, marker in points:
        ax.scatter(slide_size(row), row["f1_mean"], s=170, color=color, marker=marker, zorder=3)
        dx, dy, ha, va = SLIDE_OFFSETS[label]
        ax.annotate(f"{label}\n{row['f1_mean']:.4f}", (slide_size(row), row["f1_mean"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va=va, fontsize=font, color=INK, linespacing=1.0)
    ax.set_xscale("log")
    ax.set_xlim(2, 12000)
    ax.set_ylim(0.968, 1.004)
    ax.tick_params(labelsize=font, colors=INK)
    ax.set_xlabel("conditions per prediction (log scale)", fontsize=font + 1, color=INK)
    ax.set_ylabel(f"test F1, mean of {int(line['n_splits'].max())} splits", fontsize=font + 1, color=INK)
    ax.set_title(f"{name}: lazy top-k ({SLIDE_METRIC}) vs tree models", fontsize=font + 2, color=INK)
    ax.grid(color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save_figure(fig, f"slide_tradeoff_{name}")


# ---------------------------------------------------------------------------- driver


def run_dataset(name: str) -> pd.DataFrame:
    """Compactness, trade-off table and figure of one dataset; returns its timing rows."""
    dataset = load_dataset(name)
    train, test = fixed_split(dataset.y)
    validated = validated_config(name)
    configs = lazy_configs(validated)
    compact, labels = compactness(dataset, train, test, configs)
    check_against_e03(name, compact, labels, validated)
    table = tradeoff_table(name, compact, validated)
    save_table(compact, dataset_dir(name) / "compactness.csv")
    save_table(table, dataset_dir(name) / "tradeoff.csv")
    figure_tradeoff(name, table)
    if name == SLIDE_DATASET:
        figure_slide_tradeoff(name, table)
    print(f"{name}: compactness and trade-off written (validated {config_label(*validated)})", flush=True)
    timing = timing_table(dataset, train, test, configs)
    validated_name = table.loc[table["family"] == "lazy validated", "model"].iloc[0]
    validated_time = timing[timing["model"] == config_label(*validated)].assign(model=validated_name)
    return pd.concat([timing, validated_time], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    args = parser.parse_args()
    timing = pd.concat([run_dataset(name) for name in args.datasets], ignore_index=True)
    save_table(timing, RUNTIME / "tradeoff_timing.csv")


if __name__ == "__main__":
    main()
