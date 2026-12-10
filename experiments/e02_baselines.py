"""Standard machine-learning baselines on the repeated stratified splits.

For every dataset and every split of ``src.data.repeated_splits`` (split 0 is the
required fixed split, seed ``src.config.SEED``) each baseline of
``src.baselines.BASELINES`` is tuned on the inner folds of the training part,
refitted on the whole training part and scored on the test part.

Outputs
-------
* ``results/<dataset>/baselines_splits.csv``   one row per (split, model): scores, chosen
  parameters (JSON), explanation-size numbers. Deterministic.
* ``results/<dataset>/baselines_summary.csv``  one row per model: mean, std, 95% CI and
  split-0 value of each metric. Deterministic.
* ``results/runtime/baselines_timing.csv``     fit (tuning included) and predict seconds.
* ``reports/figures/baselines_f1.png``         mean F1 with 95% CI per model and dataset.

Run: ``.venv/bin/python -m experiments.e02_baselines [--datasets banknote transfusion wdbc] [--splits 10]``
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import pandas as pd

from experiments.common import RUNTIME, dataset_dir, save_figure, save_table
from src.baselines import BASELINE_NAMES, explanation_size, fit_baseline, params_json
from src.config import N_SPLITS, SEED
from src.data import DATASET_NAMES, load_dataset, repeated_splits
from src.evaluation import classification_scores, summarize

METRICS = ("accuracy", "precision", "recall", "f1")
SUMMARY_VALUES = METRICS + ("units_per_prediction",)
INK, INK_MUTED, GRID, SERIES = "#191919", "#666666", "#e6e6e6", "#257de0"  # dataviz reference palette, light


def run_dataset(name: str, n_splits: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit and score every baseline on every split; return the per-split table and the timings."""
    data = load_dataset(name)
    rows, timings = [], []
    for split, (train, test) in enumerate(repeated_splits(data.y, n_splits=n_splits, seed=SEED)):
        for model_name in BASELINE_NAMES:
            model, params, fit_seconds = fit_baseline(model_name, data.X[train], data.y[train], seed=SEED)
            start = time.perf_counter()
            predicted = model.predict(data.X[test])
            predict_seconds = time.perf_counter() - start
            scores = classification_scores(data.y[test], predicted)
            row = {"dataset": name, "split": split, "model": model_name, "n_test": scores["n"]}
            row.update({metric: scores[metric] for metric in METRICS})
            row["params"] = params_json(params)
            row.update(explanation_size(model_name, model, data.X[test]))
            rows.append(row)
            timings.append({"dataset": name, "split": split, "model": model_name,
                            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds})
        print(f"{name}: split {split} done", flush=True)
    return pd.DataFrame(rows), pd.DataFrame(timings)


def summarize_splits(splits: pd.DataFrame) -> pd.DataFrame:
    """Per model: mean, std, 95% CI and split-0 value of every metric and of the explanation size."""
    rows = []
    for model_name in BASELINE_NAMES:
        part = splits[splits["model"] == model_name].sort_values("split")
        row = {"dataset": part["dataset"].iloc[0], "model": model_name, "n_splits": len(part),
               "unit": part["unit"].iloc[0]}
        for value in SUMMARY_VALUES:
            stats = summarize(part[value])
            row.update({f"{value}_{key}": stats[key] for key in ("mean", "std", "ci_low", "ci_high")})
            row[f"{value}_split0"] = float(part.loc[part["split"] == 0, value].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def plot_f1(summaries: list[pd.DataFrame]):
    """One panel per dataset: mean test F1 (dot) and its 95% CI (whisker) for each baseline."""
    fig, axes = plt.subplots(1, len(summaries), figsize=(3.4 * len(summaries), 3.0), sharey=True, squeeze=False)
    for ax, summary in zip(axes[0], summaries):
        y = range(len(summary))[::-1]  # registry order from top to bottom
        mean = summary["f1_mean"]
        ax.errorbar(mean, y, xerr=[mean - summary["f1_ci_low"], summary["f1_ci_high"] - mean], fmt="o",
                    color=SERIES, ecolor=SERIES, elinewidth=2, capsize=0, markersize=6)
        ax.set_title(summary["dataset"].iloc[0], color=INK, fontsize=10, loc="left")
        ax.set_yticks(list(y), summary["model"])
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=INK_MUTED, labelsize=8, length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_xlabel("test F1 (positive class)", color=INK_MUTED, fontsize=8)
    n = summaries[0]["n_splits"].iloc[0]
    fig.suptitle(f"Baselines: mean test F1 with 95% CI over {n} stratified splits (x-axes differ per panel)",
                 color=INK, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--splits", type=int, default=N_SPLITS)
    args = parser.parse_args(argv)

    summaries, timings = [], []
    for name in args.datasets:
        splits, timing = run_dataset(name, args.splits)
        summary = summarize_splits(splits)
        save_table(splits, dataset_dir(name) / "baselines_splits.csv")
        save_table(summary, dataset_dir(name) / "baselines_summary.csv")
        summaries.append(summary)
        timings.append(timing)
    save_table(pd.concat(timings, ignore_index=True), RUNTIME / "baselines_timing.csv")
    print(f"figure: {save_figure(plot_f1(summaries), 'baselines_f1')}")


if __name__ == "__main__":
    main()
