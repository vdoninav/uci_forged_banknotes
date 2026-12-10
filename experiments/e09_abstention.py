"""Abstention: refusing a prediction when the retained top-k candidates give weak or contradictory evidence.

Abstention criteria (``src.topk_selection.AbstentionRule``), applied after the vote:

* ``margin`` (contradictory evidence): abstain when ``(W1 - W2) / (W1 + W2)`` of the
  two strongest classes' vote weights is below the threshold. With k = 1 a single
  candidate votes, the margin is 1 whenever the single retained candidate has a positive score
  (and then this criterion never abstains).
* ``score`` (weak evidence): abstain when the best retained decision score is
  below the threshold.

``evaluate_grid`` returns the unabstained labels, the margins and the best retained
scores, so every threshold is applied afterwards without rerunning the classifier
(abstain when ``not value >= threshold``, which equals ``AbstentionRule``; see
``tests/test_e09.py``).

Configurations (fixed in advance, not chosen by test score): metrics
``qw_precision`` (precision x locality) and ``graded_hypothesis``, strategy
``shared`` with k = 1, 3, 5, 10 and strategy ``per_class`` with k = 5; weighted vote.
Thresholds: ``THRESHOLDS`` = 0, 0.05, ..., 1 for both criteria (both scores lie in [0, 1]).

For every dataset and every split of ``src.data.repeated_splits`` this script computes

1. risk-coverage sensitivity curves on the test part: for every configuration,
   criterion and threshold the coverage (1 - abstention rate), accuracy and F1 on the
   answered objects, F1 over all objects (an abstained positive counts as a false
   negative; abstained negatives do not enter the positive-class F1), ``accuracy_all``
   (accuracy over all objects, which charges every abstention;
   ``src.evaluation.classification_scores``), and the error rate the abstained
   objects would have had if answered. These are test-set curves over the whole
   threshold range, shown as a sensitivity analysis; no threshold is chosen on them.
2. a validated operating point per configuration and criterion. Rule, fixed before
   any run: on the pooled predictions of the ``INNER_FOLDS`` inner folds of the
   training part, take the threshold with the highest F1 on the answered objects
   among those whose inner coverage is at least ``MIN_COVERAGE`` = 0.9; ties go to
   the smallest threshold (least abstention). Threshold 0 (no abstention) is always
   admissible, so the rule abstains only if the inner folds say it helps. The test
   part is then used once: abstention rate, accuracy and F1 on the answered objects,
   F1 over all objects (``f1``, as above), ``accuracy_all``, the same scores without abstention, and the error rate of
   the abstained objects had they been answered versus that of the answered ones.
3. the abstention produced by the two rules without ranking (``GridResult.rule_labels``):
   ``classical`` abstains on contradictory or missing accepted evidence,
   ``accepted_share`` only on missing evidence or equal shares. Next to their
   abstention rate, answered accuracy and F1, the error of the fixed reference
   configuration ``REFERENCE`` (qw_precision/shared/k=5, no abstention) on the
   objects each rule abstains on and on those it answers shows whether the rule
   abstains on hard objects.

Outputs (deterministic, means and sample std over splits)
--------------------------------------------------------
``results/<dataset>/abstention_curves.csv``     one row per configuration, criterion, threshold.
``results/<dataset>/abstention_validated.csv``  one row per configuration and criterion; ``thresholds``
                                                lists the threshold chosen on every split.
``results/<dataset>/abstention_rules.csv``      one row per rule without ranking.
``reports/figures/abstention_<dataset>.png``    risk-coverage curves with validated points and rules.

Run: ``python -m experiments.e09_abstention [--datasets banknote wdbc] [--splits 10]``
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.common import context_for, dataset_dir, n_jobs, save_figure, save_table
from src.config import ABSTAIN, K_VALUES, N_SPLITS
from src.data import DATASET_NAMES, Dataset, inner_folds, load_dataset, repeated_splits
from src.evaluation import classification_scores
from src.lazy_classifier import RULES, evaluate_grid

METRICS = ("qw_precision", "graded_hypothesis")
CONFIGS = tuple((m, "shared", k) for m in METRICS for k in K_VALUES) + tuple((m, "per_class", 5) for m in METRICS)
CRITERIA = ("margin", "score")  # GridResult.margins and GridResult.top_scores
THRESHOLDS = tuple(np.round(np.linspace(0.0, 1.0, 21), 2).tolist())
MIN_COVERAGE = 0.9  # validated rule: inner-fold coverage must stay at least this
REFERENCE = ("qw_precision", "shared", 5)  # unabstained configuration used to judge the rules' abstentions
MEASURES = ("coverage", "accuracy_answered", "f1_answered", "f1", "accuracy_all", "error_rate_abstained")
CONFIG = ["metric", "strategy", "k"]


# ---------------------------------------------------------------------------- post-hoc abstention


def abstained(values: np.ndarray, threshold: float) -> np.ndarray:
    """Objects refused at ``threshold``: value below it, or undefined (no retained candidate)."""
    return ~(np.asarray(values, dtype=np.float64) >= threshold)


def operating_point(y_true, labels, values, threshold: float) -> dict:
    """Scores of one threshold; ``labels`` are the unabstained predictions of the configuration.

    ``error_rate_abstained`` is the error the refused objects would have had if answered
    (NaN when nothing is refused); ``error_rate_answered`` is the error on the others.
    """
    refused = abstained(values, threshold)
    row = classification_scores(y_true, np.where(refused, ABSTAIN, labels))
    wrong = np.asarray(labels) != np.asarray(y_true)
    row["coverage"] = 1.0 - row["abstention_rate"]
    row["accuracy_all"] = row["accuracy"]  # over all objects: every abstention counts as wrong
    row["error_rate_abstained"] = float(wrong[refused].mean()) if refused.any() else np.nan
    row["error_rate_answered"] = float(wrong[~refused].mean()) if (~refused).any() else np.nan
    return row


def choose_threshold(y_true, labels, values) -> dict:
    """Validated rule: best answered F1 with coverage >= MIN_COVERAGE; ties go to the smallest threshold."""
    best = None
    for threshold in THRESHOLDS:
        point = operating_point(y_true, labels, values, threshold)
        admissible = point["coverage"] >= MIN_COVERAGE
        if admissible and (best is None or point["f1_answered"] > best["val_f1_answered"] + 1e-12):
            best = {"threshold": threshold, "val_coverage": point["coverage"], "val_f1_answered": point["f1_answered"]}
    return best


def criterion_values(result, key, criterion: str) -> np.ndarray:
    """Margins or best retained scores of one configuration."""
    return result.margins[key] if criterion == "margin" else result.top_scores[key]


# ---------------------------------------------------------------------------- one split


def run_grid(dataset: Dataset, fit_idx, query_idx):
    """``evaluate_grid`` restricted to the strategies and budgets of ``CONFIGS``."""
    return evaluate_grid(
        context_for(dataset, fit_idx), dataset.X[query_idx], metrics=METRICS, strategies=("shared", "per_class")
    )


def inner_pool(dataset: Dataset, train) -> dict:
    """Per configuration and criterion, ``(labels, values)`` pooled over the inner folds of the training part."""
    n = len(train)
    pooled = {
        (key, c): (np.empty(n, dtype=dataset.y.dtype), np.empty(n)) for key in CONFIGS for c in CRITERIA
    }
    for fit, val in inner_folds(dataset.y[train]):
        result = run_grid(dataset, train[fit], train[val])
        for (key, criterion), (labels, values) in pooled.items():
            labels[val] = result.labels[key]
            values[val] = criterion_values(result, key, criterion)
    return pooled


def curve_rows(y_test, result, split: int) -> list[dict]:
    """Test-part operating points of every configuration, criterion and threshold."""
    rows = []
    for key in CONFIGS:
        for criterion in CRITERIA:
            values = criterion_values(result, key, criterion)
            for threshold in THRESHOLDS:
                point = operating_point(y_test, result.labels[key], values, threshold)
                rows.append({"split": split, **dict(zip(CONFIG, key)), "criterion": criterion,
                             "threshold": threshold, **{m: point[m] for m in MEASURES}})  # fmt: skip
    return rows


def validated_rows(y_train, y_test, pooled: dict, result, split: int) -> list[dict]:
    """Threshold chosen on the inner folds, then scored once on the test part next to no abstention."""
    rows = []
    for key in CONFIGS:
        for criterion in CRITERIA:
            chosen = choose_threshold(y_train, *pooled[(key, criterion)])
            values = criterion_values(result, key, criterion)
            test = operating_point(y_test, result.labels[key], values, chosen["threshold"])
            plain = classification_scores(y_test, result.labels[key])
            rows.append(
                {"split": split, **dict(zip(CONFIG, key)), "criterion": criterion, **chosen,
                 "abstention_rate": test["abstention_rate"], "accuracy_answered": test["accuracy_answered"],
                 "f1_answered": test["f1_answered"], "f1": test["f1"], "accuracy_all": test["accuracy_all"],
                 "accuracy_no_abstention": plain["accuracy"], "f1_no_abstention": plain["f1"],
                 "error_rate_answered": test["error_rate_answered"],
                 "error_rate_abstained": test["error_rate_abstained"]}  # fmt: skip
            )
    return rows


def rule_rows(y_test, result, split: int) -> list[dict]:
    """Abstention of the rules without ranking and the reference configuration's error on their two groups."""
    wrong = result.labels[REFERENCE] != y_test
    rows = []
    for rule in RULES:
        labels = result.rule_labels[rule]
        refused = labels == ABSTAIN
        scores = classification_scores(y_test, labels)
        rows.append(
            {"split": split, "rule": rule, "abstention_rate": scores["abstention_rate"],
             "accuracy_answered": scores["accuracy_answered"], "f1_answered": scores["f1_answered"],
             "f1": scores["f1"], "reference_error_on_abstained": wrong[refused].mean() if refused.any() else np.nan,
             "reference_error_on_answered": wrong[~refused].mean() if (~refused).any() else np.nan}  # fmt: skip
        )
    return rows


def run_split(dataset: Dataset, split: int, train, test) -> dict:
    """The three per-split tables of one split."""
    y_train, y_test = dataset.y[train], dataset.y[test]
    result = run_grid(dataset, train, test)
    pooled = inner_pool(dataset, train)
    return {
        "curves": pd.DataFrame(curve_rows(y_test, result, split)),
        "validated": pd.DataFrame(validated_rows(y_train, y_test, pooled, result, split)),
        "rules": pd.DataFrame(rule_rows(y_test, result, split)),
    }


# ---------------------------------------------------------------------------- summaries


def mean_std(values: pd.Series) -> tuple[float, float]:
    """Mean and sample std over the splits where the value is defined (NaN if fewer than 1 / 2)."""
    defined = values.dropna()
    mean = float(defined.mean()) if len(defined) else np.nan
    std = float(defined.std(ddof=1)) if len(defined) > 1 else np.nan
    return mean, std


def summarize_table(table: pd.DataFrame, keys: list[str], measures: list[str]) -> pd.DataFrame:
    """Per group: number of splits, then mean and std of every measure (NaN-aware, see ``mean_std``)."""
    rows = []
    for values, group in table.groupby(keys, sort=False):
        row = dict(zip(keys, values)) | {"n_splits": len(group)}
        for measure in measures:
            row[f"{measure}_mean"], row[f"{measure}_std"] = mean_std(group[measure])
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_curves(curves: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over splits per configuration, criterion and threshold; splits that abstain at all."""
    keys = [*CONFIG, "criterion", "threshold"]
    table = summarize_table(curves, keys, list(MEASURES))
    abstaining = curves.groupby(keys, sort=False)["error_rate_abstained"].count().to_numpy()
    return table.assign(n_splits_abstaining=abstaining)


def summarize_validated(validated: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over splits of the validated operating point; ``thresholds`` lists the per-split choices."""
    keys = [*CONFIG, "criterion"]
    measures = [c for c in validated.columns if c not in ("split", *keys)]
    table = summarize_table(validated, keys, measures)
    grouped = validated.groupby(keys, sort=False)
    table["thresholds"] = grouped["threshold"].agg(lambda t: ";".join(f"{v:g}" for v in t)).to_numpy()
    table["n_splits_abstaining"] = grouped["error_rate_abstained"].count().to_numpy()
    return table


def summarize_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over splits of the rules' abstention scores."""
    return summarize_table(rules, ["rule"], [c for c in rules.columns if c not in ("split", "rule")])


# ---------------------------------------------------------------------------- figure

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")  # dataviz reference slots 1-5 (light)
INK, MUTED, GRID = "#191919", "#666666", "#eeeeee"
SERIES = tuple(("shared", k) for k in K_VALUES) + (("per_class", 5),)
LINESTYLES = ("-", "-", "-", "-", "--")
MARKERS = ("o", "s", "^", "D", "v")
RULE_MARKERS = {"classical": "X", "accepted_share": "P"}


def panel(ax, curves, validated, rules, metric: str, criterion: str) -> None:
    """Risk-coverage curves of one metric and criterion, validated points as stars, rules as grey markers."""
    for (strategy, k), color, style, marker in zip(SERIES, PALETTE, LINESTYLES, MARKERS):
        rows = curves[(curves["metric"] == metric) & (curves["strategy"] == strategy) & (curves["k"] == k)
                      & (curves["criterion"] == criterion)].sort_values("threshold")  # fmt: skip
        ax.plot(rows["coverage_mean"], 1.0 - rows["accuracy_answered_mean"], color=color, linestyle=style,
                linewidth=2, marker=marker, markersize=4, label=f"{strategy} k={k}")  # fmt: skip
        point = validated[(validated["metric"] == metric) & (validated["strategy"] == strategy)
                          & (validated["k"] == k) & (validated["criterion"] == criterion)].iloc[0]  # fmt: skip
        ax.plot(1.0 - point["abstention_rate_mean"], 1.0 - point["accuracy_answered_mean"], marker="*",
                markersize=15, color=color, markeredgecolor=INK, linestyle="none", zorder=5)  # fmt: skip
    for rule, marker in RULE_MARKERS.items():
        row = rules[rules["rule"] == rule].iloc[0]
        ax.plot(1.0 - row["abstention_rate_mean"], 1.0 - row["accuracy_answered_mean"], marker=marker,
                markersize=9, color=MUTED, linestyle="none", label=f"{rule} rule (no ranking)")  # fmt: skip
    ax.set_title(f"{metric}, abstain if {criterion} < threshold", fontsize=10, color=INK)
    ax.set_xlabel("coverage (share of test objects answered)")
    ax.set_ylabel("error rate on answered objects")
    ax.set_xlim(-0.02, 1.02)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure(name: str, curves: pd.DataFrame, validated: pd.DataFrame, rules: pd.DataFrame) -> None:
    """2 x 2 risk-coverage panels (criterion x metric) for one dataset."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True, sharey=True)
    for row, criterion in zip(axes, CRITERIA):
        for ax, metric in zip(row, METRICS):
            panel(ax, curves, validated, rules, metric, criterion)
            ax.label_outer()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], marker="*", markersize=13, color="white", markeredgecolor=INK))
    labels.append("threshold validated on inner folds (test mean)")
    n_splits = int(curves["n_splits"].max())
    fig.suptitle(f"{name}: risk-coverage sensitivity curves on the test parts (mean of {n_splits} splits; "
                 f"thresholds 0 to 1 by 0.05)")  # fmt: skip
    fig.tight_layout()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    save_figure(fig, f"abstention_{name}")


# ---------------------------------------------------------------------------- driver


def run_dataset(dataset: Dataset, n_splits: int, jobs: int) -> dict:
    """Run every split (in parallel over splits) and concatenate the per-split tables in split order."""
    splits = repeated_splits(dataset.y, n_splits=n_splits)
    tasks = (delayed(run_split)(dataset, s, train, test) for s, (train, test) in enumerate(splits))
    parts = []
    for split, part in enumerate(Parallel(n_jobs=jobs, return_as="generator")(tasks)):
        v = part["validated"]
        main = v[(v["metric"] == REFERENCE[0]) & (v["strategy"] == REFERENCE[1]) & (v["k"] == REFERENCE[2])]
        text = ", ".join(f"{r.criterion} t={r.threshold:g} abst {r.abstention_rate:.3f}" for r in main.itertuples())
        print(f"{dataset.name} split {split}: qw_precision/shared/k=5 validated {text}", flush=True)
        parts.append(part)
    return {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in parts[0]}


def write_outputs(name: str, tables: dict) -> None:
    """Write the three summary CSVs of one dataset and its figure."""
    out = dataset_dir(name)
    curves = summarize_curves(tables["curves"])
    validated = summarize_validated(tables["validated"])
    rules = summarize_rules(tables["rules"])
    save_table(curves, out / "abstention_curves.csv")
    save_table(validated, out / "abstention_validated.csv")
    save_table(rules, out / "abstention_rules.csv")
    figure(name, curves, validated, rules)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--splits", type=int, default=N_SPLITS)
    args = parser.parse_args()
    for name in args.datasets:
        write_outputs(name, run_dataset(load_dataset(name), args.splits, n_jobs()))


if __name__ == "__main__":
    main()
