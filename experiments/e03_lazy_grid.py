"""Main experiment: top-k lazy FCA over ranking metrics, selection strategies and budgets k.

For every dataset and every split of ``src.data.repeated_splits`` (split 0 is
the required fixed split) this script

1. scores every (metric, strategy, k) configuration and the two rules without
   ranking (classical lazy rule, accepted-share vote) on the test part
   (``lazy_grid_splits.csv``); the stochastic ``random`` strategy is averaged
   over ``N_DRAWS`` independent draws;
2. records how often the acceptance rule finds no, one-sided or contradictory
   evidence (``lazy_rule_evidence.csv``);
3. chooses configurations by the pooled F1 of ``INNER_FOLDS`` inner folds of the
   training part only (``lazy_validation_splits.csv``) and looks up the test
   scores of each choice afterwards (``lazy_validated.csv``, with the number of
   configurations tied at the best validation F1);
4. summarises both over splits (``lazy_grid_summary.csv``, ``lazy_validated_summary.csv``);
5. reruns the shared strategy with count voting (``lazy_vote_ablation.csv``);
6. stores per-object predictions on the fixed split (``predictions_fixed_split.csv``);
7. draws F1-versus-k figures (``reports/figures/lazy_<dataset>_f1_vs_k_*.png``, for banknote also the
   one-panel slide figure ``slide_f1_vs_k_banknote.png``);
   ``--figures-only`` redraws them from the saved tables without recomputing.

Random draws: draw ``d`` of split ``s`` uses ``seed = draw_seed(s, d)``, i.e.
``int(src.config.rng(SEED, s, d).integers(2**31))``; ``evaluate_grid`` then
draws with ``rng(seed, query, k)`` for each query, the same candidates for
every metric.

The strategy figure shows the metric ``FIGURE_METRIC``, fixed in advance (the
README hybrid precision x locality), not a metric picked by its test score.

Run: ``python -m experiments.e03_lazy_grid [--datasets banknote wdbc] [--splits 10] [--figures-only]``
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from experiments.common import context_for, dataset_dir, n_jobs, save_figure, save_table
from src.config import ABSTAIN, K_VALUES, N_SPLITS, SEED, rng
from src.data import DATASET_NAMES, Dataset, inner_folds, load_dataset, repeated_splits
from src.evaluation import classification_scores, grid_scores, summarize
from src.lazy_classifier import RULES, evaluate_grid
from src.ranking_metrics import METRIC_NAMES
from src.topk_selection import STRATEGIES

N_DRAWS = 20  # independent draws of the random strategy per split
FIGURE_METRIC = "qw_precision"  # metric of the strategy figure, fixed in advance
ZOOM = 0.06  # the right panel of the strategy figure shows curves within this F1 distance of the best one
SCORES = ("accuracy", "precision", "recall", "f1")
DETERMINISTIC = tuple(s for s in STRATEGIES if s != "random")  # evaluated in the validation protocol
SELECTABLE = tuple(s for s in STRATEGIES if s not in ("random", "all"))  # eligible for selection
SCOPES = ("overall", "per_strategy", "per_metric", "per_k_shared", "unpruned")
UNPRUNED = "unpruned"  # scope of the vote of all candidates: only its metric (the vote weights) is chosen
GRID_COLUMNS = [
    "dataset", "split", "metric", "strategy", "k", "n", *SCORES,
    "abstention_rate", "mean_retained", "mean_generated", "f1_std_draws",
]  # fmt: skip
CONFIG = ["metric", "strategy", "k"]
RULE_STRATEGY = {"classical": "classical_rule", "accepted_share": "accepted_share"}  # rule -> name in the tables
assert tuple(RULE_STRATEGY) == RULES
RULE_LABEL = {"classical_rule": "classical lazy rule", "accepted_share": "accepted-share vote"}


# ---------------------------------------------------------------------------- ordering


def sort_configs(table: pd.DataFrame, by_before: list[str] = (), by_after: list[str] = ()) -> pd.DataFrame:
    """Sort rows by ``by_before``, then metric, strategy and k in their canonical orders, then ``by_after``.

    The rules without ranking (metric "-") sort after every configuration.
    """
    metric_rank = {m: i for i, m in enumerate(METRIC_NAMES)} | {"-": len(METRIC_NAMES)}
    strategy_rank = {s: i for i, s in enumerate((*STRATEGIES, *RULE_STRATEGY.values()))}
    keys = table.assign(_m=table["metric"].map(metric_rank), _s=table["strategy"].map(strategy_rank))
    keys = keys.sort_values([*by_before, "_m", "_s", "k", *by_after], kind="mergesort")
    return keys.drop(columns=["_m", "_s"]).reset_index(drop=True)


def config_label(metric: str, strategy: str, k: int) -> str:
    """Readable name of one configuration, e.g. ``qw_precision/shared/k=3``."""
    return f"{metric}/{strategy}/k={k}"


# ---------------------------------------------------------------------------- test grid


def draw_seed(split: int, draw: int) -> int:
    """Seed of draw ``draw`` of the random strategy on split ``split`` (derived from SEED)."""
    return int(rng(SEED, split, draw).integers(2**31))


def rule_rows(result, y_true) -> list[dict]:
    """Scores of the two rules without ranking; ``mean_retained`` is the mean number of accepted candidates."""
    rows = []
    for rule, strategy in RULE_STRATEGY.items():
        row = {"metric": "-", "strategy": strategy, "k": 0}
        row.update(classification_scores(y_true, result.rule_labels[rule]))
        row["mean_retained"] = float(result.accepted_per_class.sum(axis=1).mean())
        row["mean_generated"] = float(result.n_generated.mean())
        rows.append(row)
    return rows


def rule_evidence(result) -> dict:
    """How the acceptance rule (no opposers, at least two supporters) splits the test queries."""
    classes_with_accepted = (result.accepted_per_class > 0).sum(axis=1)
    return {
        "n": len(classes_with_accepted),
        "frac_no_accepted": float((classes_with_accepted == 0).mean()),
        "frac_one_class": float((classes_with_accepted == 1).mean()),
        "frac_contradictory": float((classes_with_accepted > 1).mean()),
        "mean_accepted": float(result.accepted_per_class.sum(axis=1).mean()),
        "mean_generated": float(result.n_generated.mean()),
    }


def random_scores(result, y_test) -> pd.DataFrame:
    """Mean scores of the random strategy over its draws, plus the std of F1 over the draws."""
    rows = []
    for key, labels in result.draw_labels.items():
        draws = pd.DataFrame([classification_scores(y_test, row) for row in labels])
        row = dict(zip(CONFIG, key))
        row.update(draws[["n", *SCORES, "abstention_rate"]].mean().to_dict())
        row["mean_retained"] = float(result.n_retained[key].mean())  # min(k, candidates): the same in every draw
        row["mean_generated"] = float(result.n_generated.mean())
        row["f1_std_draws"] = float(draws["f1"].std(ddof=1)) if len(draws) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def score_test_grid(dataset: Dataset, split: int, train, test, n_draws: int):
    """Test scores of every configuration of one split, and the ``GridResult`` behind them."""
    context = context_for(dataset, train)
    X_test, y_test = dataset.X[test], dataset.y[test]
    seeds = [draw_seed(split, d) for d in range(n_draws)]
    result = evaluate_grid(context, X_test, random_seeds=seeds)
    deterministic = grid_scores(result, y_test)
    table = pd.concat(
        [
            deterministic[deterministic["strategy"] != "random"],
            random_scores(result, y_test),
            pd.DataFrame(rule_rows(result, y_test)),
        ],
        ignore_index=True,
    )
    table.insert(0, "split", split)
    table.insert(0, "dataset", dataset.name)
    table["n"] = table["n"].astype(int)
    return sort_configs(table, ["split"])[GRID_COLUMNS], result


# ---------------------------------------------------------------------------- validation


def validation_f1(dataset: Dataset, split: int, train) -> pd.DataFrame:
    """Pooled inner-fold F1 of every deterministic configuration, using the training part only."""
    y_train = dataset.y[train]
    pooled: dict = {}
    for fit, val in inner_folds(y_train):
        result = evaluate_grid(context_for(dataset, train[fit]), dataset.X[train[val]], strategies=DETERMINISTIC)
        for key in result.keys:
            pooled.setdefault(key, np.full(len(y_train), ABSTAIN, dtype=y_train.dtype))[val] = result.labels[key]
    rows = [
        {"split": split, "metric": m, "strategy": s, "k": k, "val_f1": classification_scores(y_train, labels)["f1"]}
        for (m, s, k), labels in pooled.items()
    ]
    return sort_configs(pd.DataFrame(rows), ["split"])


def best_config(candidates: pd.DataFrame) -> pd.Series:
    """Highest ``val_f1``; ties go to smaller k, then strategy order, then metric order."""
    ranked = candidates.assign(
        _s=candidates["strategy"].map(STRATEGIES.index), _m=candidates["metric"].map(METRIC_NAMES.index)
    )
    ranked = ranked.sort_values(["val_f1", "k", "_s", "_m"], ascending=[False, True, True, True], kind="mergesort")
    return ranked.iloc[0]


def select_configs(validation: pd.DataFrame) -> pd.DataFrame:
    """Configurations chosen by validation F1 under every scope.

    ``validation`` has columns metric, strategy, k, val_f1 for one split. Returns
    scope, scope_value, metric, strategy, k, val_f1, n_tied, one row per choice;
    ``n_tied`` counts the configurations of the scope that share the best
    validation F1, i.e. how much of the choice is due to the tie-break.

    ``random`` is never eligible. ``all`` is not eligible in the top-k scopes;
    it has a scope of its own, ``unpruned``, in which the metric of the vote of
    all candidates is chosen by the same validation F1. This gives the top-k
    choice a reference that was chosen without the test part as well.
    """
    pool = validation[validation["strategy"].isin(SELECTABLE)]
    groups = [("overall", "-", pool)]
    groups += [("per_strategy", s, pool[pool["strategy"] == s]) for s in SELECTABLE]
    groups += [("per_metric", m, pool[pool["metric"] == m]) for m in METRIC_NAMES]
    shared = pool[pool["strategy"] == "shared"]
    groups += [("per_k_shared", str(k), shared[shared["k"] == k]) for k in K_VALUES]
    groups += [(UNPRUNED, "-", validation[validation["strategy"] == "all"])]
    rows = []
    for scope, value, candidates in groups:
        if len(candidates):
            best = best_config(candidates)
            n_tied = int(np.isclose(candidates["val_f1"], best["val_f1"], rtol=0.0, atol=1e-12).sum())
            row = {"scope": scope, "scope_value": value, **{c: best[c] for c in [*CONFIG, "val_f1"]}}
            rows.append(row | {"n_tied": n_tied})
    return pd.DataFrame(rows)


def attach_test_scores(selected: pd.DataFrame, grid: pd.DataFrame) -> pd.DataFrame:
    """Look up the test scores of already selected configurations (never used to select)."""
    test = grid[[*CONFIG, *SCORES, "mean_retained"]].rename(columns={s: f"test_{s}" for s in SCORES})
    return selected.merge(test, on=CONFIG, how="left", validate="many_to_one")


def topk_vs_unpruned(validated: pd.DataFrame) -> pd.DataFrame:
    """Per split: the validated top-k choice (scope overall) next to the validated vote of all candidates.

    Both sides are chosen by validation F1 on the inner folds of the training
    part; the test scores are only looked up. Differences are top-k minus
    unpruned, so a positive value means that pruning to the top-k helped.
    """
    scores = ["val_f1", "test_f1", "test_accuracy", "test_precision", "test_recall", "mean_retained"]
    top = validated[validated["scope"] == "overall"][["split", *CONFIG, *scores]]
    top = top.rename(columns={c: f"topk_{c}" for c in [*CONFIG, *scores]})
    full = validated[validated["scope"] == UNPRUNED][["split", "metric", *scores]]
    full = full.rename(columns={c: f"unpruned_{c}" for c in ["metric", *scores]})
    table = top.merge(full, on="split", how="inner", validate="one_to_one").sort_values("split", kind="mergesort")
    table["f1_difference"] = table["topk_test_f1"] - table["unpruned_test_f1"]
    table["accuracy_difference"] = table["topk_test_accuracy"] - table["unpruned_test_accuracy"]
    return table.reset_index(drop=True)


# ---------------------------------------------------------------------------- one split


def vote_ablation(dataset: Dataset, split: int, train, test, grid: pd.DataFrame) -> pd.DataFrame:
    """F1 of the shared strategy with weighted versus count voting on the test part."""
    result = evaluate_grid(context_for(dataset, train), dataset.X[test], strategies=("shared",), vote_mode="count")
    count = grid_scores(result, dataset.y[test])[[*CONFIG, "f1"]].rename(columns={"f1": "f1_count"})
    weighted = grid[grid["strategy"] == "shared"][[*CONFIG, "f1"]].rename(columns={"f1": "f1_weighted"})
    table = weighted.merge(count, on=CONFIG, validate="one_to_one")
    table.insert(0, "split", split)
    return table[["split", "metric", "k", "f1_weighted", "f1_count"]]


def fixed_split_predictions(dataset: Dataset, test, result, overall: pd.Series) -> pd.DataFrame:
    """Per-object test predictions of the configurations listed in the module docstring (split 0)."""
    table = pd.DataFrame({"id": dataset.ids[test], "y_true": dataset.y[test]})
    key = (overall["metric"], overall["strategy"], int(overall["k"]))
    table[f"validated_overall:{config_label(*key)}"] = result.labels[key]
    for metric in ("qw_precision", "graded_hypothesis"):
        for k in K_VALUES:
            table[config_label(metric, "shared", k)] = result.labels[(metric, "shared", k)]
    for rule, strategy in RULE_STRATEGY.items():
        table[strategy] = result.rule_labels[rule]
    for c, label in enumerate(np.unique(dataset.y)):
        table[f"accepted_class_{label}"] = result.accepted_per_class[:, c]
    table["n_generated"] = result.n_generated
    return table


def run_split(dataset: Dataset, split: int, train, test, n_draws: int = N_DRAWS) -> dict:
    """All tables of one split; predictions only for split 0."""
    grid, result = score_test_grid(dataset, split, train, test, n_draws)
    validation = validation_f1(dataset, split, train)
    selected = select_configs(validation)
    selected.insert(0, "split", split)
    validated = attach_test_scores(selected, grid)
    out = {
        "grid": grid,
        "validation": validation,
        "validated": validated,
        "ablation": vote_ablation(dataset, split, train, test, grid),
        "rules": pd.DataFrame([{"dataset": dataset.name, "split": split} | rule_evidence(result)]),
    }
    if split == 0:
        overall = validated[validated["scope"] == "overall"].iloc[0]
        out["predictions"] = fixed_split_predictions(dataset, test, result, overall)
    return out


# ---------------------------------------------------------------------------- summaries


def summarize_scores(group: pd.DataFrame, prefix: str = "") -> dict:
    """Mean, std and 95% CI over splits of every score column ``prefix + score``."""
    row = {}
    for name in SCORES:
        stats = summarize(group[prefix + name])
        row.update({f"{prefix}{name}_{stat}": stats[stat] for stat in ("mean", "std", "ci_low", "ci_high")})
    return row


def grid_summary(grid: pd.DataFrame) -> pd.DataFrame:
    """Per configuration: score statistics over splits, candidate counts and the split-0 values."""
    rows = []
    for (metric, strategy, k), group in grid.groupby(CONFIG, sort=False):
        row = {"metric": metric, "strategy": strategy, "k": k, "n_splits": len(group)}
        row.update(summarize_scores(group))
        row["abstention_rate_mean"] = group["abstention_rate"].mean()
        row["mean_retained"] = group["mean_retained"].mean()
        row["mean_generated"] = group["mean_generated"].mean()
        row["f1_std_draws_mean"] = group["f1_std_draws"].mean()
        first = group[group["split"] == 0]
        row.update({f"{name}_split0": first[name].iloc[0] if len(first) else np.nan for name in SCORES})
        rows.append(row)
    return sort_configs(pd.DataFrame(rows))


def validated_summary(validated: pd.DataFrame) -> pd.DataFrame:
    """Per scope and scope value: test-score statistics of the validated choice and how often each was chosen."""
    rows = []
    for (scope, value), group in validated.groupby(["scope", "scope_value"], sort=False):
        counts = sort_configs(group.groupby(CONFIG, sort=False).size().rename("times").reset_index())
        counts = counts.sort_values("times", ascending=False, kind="mergesort")
        row = {"scope": scope, "scope_value": value, "n_splits": len(group), "val_f1_mean": group["val_f1"].mean()}
        row["n_tied_mean"] = group["n_tied"].mean()
        row.update(summarize_scores(group, "test_"))
        row["mean_retained"] = group["mean_retained"].mean()
        top = counts.iloc[0]
        row["most_chosen"] = config_label(top["metric"], top["strategy"], top["k"])
        row["most_chosen_count"] = int(top["times"])
        row["choices"] = "; ".join(f"{config_label(r.metric, r.strategy, r.k)}:{r.times}" for r in counts.itertuples())
        rows.append(row)
    table = pd.DataFrame(rows)
    order = {scope: i for i, scope in enumerate(SCOPES)}
    value_order = {v: i for i, v in enumerate(["-", *SELECTABLE, *METRIC_NAMES, *map(str, K_VALUES)])}
    table = table.assign(_a=table["scope"].map(order), _b=table["scope_value"].map(value_order))
    return table.sort_values(["_a", "_b"], kind="mergesort").drop(columns=["_a", "_b"]).reset_index(drop=True)


# ---------------------------------------------------------------------------- figures

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")  # dataviz reference slots 1-5 (light)
INK, MUTED, GRID, CONTEXT = "#191919", "#666666", "#eeeeee", "#c4c4c4"


def style_axis(ax, title: str) -> None:
    """Shared axis styling: k ticks exactly at K_VALUES, recessive grid, labelled axes."""
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("retained-candidate budget k")
    ax.set_ylabel("test F1 (mean over splits)")
    ax.set_title(title, fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def curve(summary: pd.DataFrame, metric: str, strategy: str) -> pd.DataFrame:
    """Rows of one (metric, strategy) over k, sorted by k."""
    return summary[(summary["metric"] == metric) & (summary["strategy"] == strategy)].sort_values("k")


def plot_band(ax, rows: pd.DataFrame, color: str, label: str | None, linestyle: str = "-", band: bool = True):
    """Mean F1 versus k with a +-1 std band."""
    k, mean, std = rows["k"], rows["f1_mean"], rows["f1_std"]
    ax.plot(k, mean, color=color, linestyle=linestyle, linewidth=2, marker="o", markersize=5, label=label)
    if band:
        ax.fill_between(k, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)


def reference_line(ax, rows: pd.DataFrame, color: str, linestyle: str, label: str) -> None:
    """Horizontal line at the mean F1 of a k-independent reference (strategy all or a rule without ranking)."""
    ax.axhline(rows["f1_mean"].iloc[0], color=color, linestyle=linestyle, linewidth=1.5, label=label)


def draw_strategies(ax, summary: pd.DataFrame, metric: str) -> None:
    """One line per strategy plus the k-independent references."""
    for color, strategy in zip(PALETTE, SELECTABLE):
        plot_band(ax, curve(summary, metric, strategy), color, strategy)
    plot_band(ax, curve(summary, metric, "random"), MUTED, f"random (mean of {N_DRAWS} draws)", "--")
    reference_line(ax, curve(summary, metric, "all"), INK, ":", "all candidates (no pruning)")
    for strategy, linestyle in zip(RULE_LABEL, ("-.", (0, (1, 3)))):
        reference_line(ax, curve(summary, "-", strategy), MUTED, linestyle, f"{RULE_LABEL[strategy]} (no ranking)")


def figure_strategies(name: str, summary: pd.DataFrame, metric: str = FIGURE_METRIC) -> None:
    """F1 versus k, one line per strategy: full range on the left, the top ``ZOOM`` of it on the right."""
    fig, (full, zoom) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for ax in (full, zoom):
        draw_strategies(ax, summary, metric)
    n_splits = int(summary["n_splits"].max())
    style_axis(full, f"{name}: F1 vs k by strategy, metric {metric} ({n_splits} splits, band = ±1 std)")
    full.set_ylim(-0.02, 1.02)
    selectable = summary[(summary["metric"] == metric) & summary["strategy"].isin(SELECTABLE)]
    best = float(selectable["f1_mean"].max())
    style_axis(zoom, f"zoom: curves within {ZOOM:g} of the best mean F1")
    zoom.set_ylim(best - ZOOM, min(1.0, best + 0.2 * ZOOM) + 0.002)
    zoom.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    save_figure(fig, f"lazy_{name}_f1_vs_k_strategies")


def figure_metrics(name: str, summary: pd.DataFrame) -> None:
    """Small multiples, one panel per metric: shared strategy F1 versus k, random as dashed reference."""
    n_cols = 4
    n_rows = int(np.ceil(len(METRIC_NAMES) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 2.8 * n_rows), sharex=True, sharey=True)
    for ax, metric in zip(axes.flat, METRIC_NAMES):
        for other in METRIC_NAMES:
            if other != metric:
                rows = curve(summary, other, "shared")
                ax.plot(rows["k"], rows["f1_mean"], color=CONTEXT, linewidth=0.8, zorder=1)
        plot_band(ax, curve(summary, metric, "random"), MUTED, "random (same metric weights)", "--", band=False)
        plot_band(ax, curve(summary, metric, "shared"), PALETTE[0], "shared top-k")
        style_axis(ax, metric)
        ax.label_outer()
    for ax in axes.flat[len(METRIC_NAMES):]:
        ax.set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=CONTEXT, linewidth=0.8))
    labels.append("other metrics (context)")
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    n_splits = int(summary["n_splits"].max())
    fig.suptitle(f"{name}: shared-pool F1 vs k per ranking metric ({n_splits} splits, band = ±1 std)", y=1.04)
    fig.tight_layout()
    save_figure(fig, f"lazy_{name}_f1_vs_k_metrics")


SLIDE_DATASET = "banknote"  # the slide figures exist for this dataset only
SLIDE_SIZE = (6.4, 4.8)  # inches; fills the 4:3 image slot of the slides at about 490 x 380 pt
SLIDE_FONT = 15  # pt at SLIDE_SIZE, i.e. about 11 pt once scaled to the slot width
SLIDE_BAR_SIZE = (6.9, 4.9)  # inches; about the 494 x 361 pt image slot of the slides, so text keeps its size
SLIDE_BAR_FONT = 15  # pt in the figure, about 15 pt on the slide
SLIDE_BAR_COLORS = {"ranked": PALETTE[0], "unpruned": "#7a7a7a", "random": CONTEXT, "baseline": INK}


def slide_bars(summary: pd.DataFrame, baselines: pd.DataFrame | None, validated: pd.DataFrame | None,
               metric: str) -> list[tuple[str, float, str]]:
    """(label, mean test F1, colour group) of every bar of the slide figure, top to bottom, read from the tables."""
    bars = []
    for k in K_VALUES:
        rows = summary[(summary["metric"] == metric) & (summary["strategy"] == "shared") & (summary["k"] == k)]
        bars.append((f"ranked top-{k}", float(rows["f1_mean"].iloc[0]), "ranked"))
    if validated is not None:
        rows = validated[validated["scope"] == UNPRUNED]
        if len(rows):
            bars.append(("all candidates, metric chosen by validation", float(rows["test_f1_mean"].iloc[0]),
                         "unpruned"))
    bars.append((f"all candidates, {metric} weights", float(curve(summary, metric, "all")["f1_mean"].iloc[0]),
                 "unpruned"))
    random = curve(summary, metric, "random").sort_values(["f1_mean", "k"], ascending=[False, True], kind="mergesort")
    best_random = random.iloc[0]
    bars.append((f"random top-{int(best_random['k'])} (best k), same weights", float(best_random["f1_mean"]),
                 "random"))
    if baselines is not None:
        best_base = baselines.sort_values(["f1_mean", "model"], ascending=[False, True], kind="mergesort").iloc[0]
        bars.append((f"best baseline ({best_base['model']})", float(best_base["f1_mean"]), "baseline"))
    return bars


def figure_slide_f1_vs_k(name: str, summary: pd.DataFrame, baselines: pd.DataFrame | None = None,
                         validated: pd.DataFrame | None = None, metric: str = FIGURE_METRIC) -> None:
    """Slide figure: horizontal bars of mean test F1, ranked top-k of ``metric`` against the references.

    Bars from top to bottom: shared top-k at every k of ``K_VALUES``, the vote of all candidates with the
    metric chosen by inner validation (scope ``unpruned`` of ``validated``), the vote of all candidates with
    the weights of ``metric``, the random top-k with the same weights at its best k, and the best baseline.
    The label of each bar is written above it and its value at its end, so that the 0.001 differences
    stay readable; the axis starts at 0, so the lengths are honest.
    """
    bars = slide_bars(summary, baselines, validated, metric)
    fig, ax = plt.subplots(figsize=SLIDE_BAR_SIZE)
    steps = [0.0] + [1.0 + 0.35 * (bars[i][2] != bars[i - 1][2]) for i in range(1, len(bars))]
    y = -np.cumsum(steps)  # one row per bar, a little extra space between the colour groups
    for (label, value, group), pos in zip(bars, y):
        ax.barh(pos, value, height=0.32, color=SLIDE_BAR_COLORS[group], edgecolor="white", linewidth=0)
        ax.text(0.0, pos + 0.2, label, ha="left", va="bottom", fontsize=SLIDE_BAR_FONT, color=INK)
        ax.text(value + 0.015, pos, f"{value:.4f}", ha="left", va="center", fontsize=SLIDE_BAR_FONT, color=INK,
                fontweight="bold" if group == "ranked" else "normal")
    ax.set_xlim(0.0, 1.2)
    ax.set_ylim(y[-1] - 0.45, 0.8)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.set_yticks([])
    ax.tick_params(axis="x", labelsize=SLIDE_BAR_FONT, colors=INK)
    ax.set_xlabel(f"test F1, mean of {int(summary['n_splits'].max())} splits", fontsize=SLIDE_BAR_FONT, color=INK)
    ax.set_title(f"{name}: ranked top-k with {metric}", fontsize=SLIDE_BAR_FONT + 1, color=INK, loc="left", pad=12)
    ax.axvline(1.0, color=GRID, linewidth=1, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    save_figure(fig, f"slide_f1_vs_k_{name}")


def draw_slide_figure(name: str, summary: pd.DataFrame) -> None:
    """The slide figure of ``SLIDE_DATASET`` (baseline and validated bars from its saved tables if present)."""
    if name != SLIDE_DATASET:
        return
    tables = [dataset_dir(name) / file for file in ("baselines_summary.csv", "lazy_validated_summary.csv")]
    figure_slide_f1_vs_k(name, summary, *(pd.read_csv(path) if path.exists() else None for path in tables))


# ---------------------------------------------------------------------------- driver


def run_dataset(dataset: Dataset, n_splits: int, jobs: int, n_draws: int = N_DRAWS) -> dict:
    """Run every split (in parallel over splits) and concatenate the per-split tables in split order."""
    splits = repeated_splits(dataset.y, n_splits=n_splits)
    tasks = (delayed(run_split)(dataset, s, train, test, n_draws) for s, (train, test) in enumerate(splits))
    parts = []
    for part in Parallel(n_jobs=jobs, return_as="generator")(tasks):
        split = int(part["grid"]["split"].iloc[0])
        overall = part["validated"][part["validated"]["scope"] == "overall"].iloc[0]
        print(
            f"{dataset.name} split {split}: validated {config_label(overall.metric, overall.strategy, overall.k)}"
            f" val F1 {overall.val_f1:.4f} test F1 {overall.test_f1:.4f}",
            flush=True,
        )
        parts.append(part)
    names = [name for name in parts[0] if name != "predictions"]
    tables = {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in names}
    tables["predictions"] = parts[0]["predictions"]
    return tables


def write_outputs(name: str, tables: dict) -> None:
    """Write every CSV of one dataset and its two figures."""
    out = dataset_dir(name)
    summary = grid_summary(tables["grid"])
    save_table(tables["grid"], out / "lazy_grid_splits.csv")
    save_table(tables["validation"], out / "lazy_validation_splits.csv")
    save_table(tables["validated"], out / "lazy_validated.csv")
    save_table(summary, out / "lazy_grid_summary.csv")
    save_table(validated_summary(tables["validated"]), out / "lazy_validated_summary.csv")
    save_table(topk_vs_unpruned(tables["validated"]), out / "lazy_topk_vs_unpruned.csv")
    save_table(tables["ablation"], out / "lazy_vote_ablation.csv")
    save_table(tables["rules"], out / "lazy_rule_evidence.csv")
    save_table(tables["predictions"], out / "predictions_fixed_split.csv")
    figure_strategies(name, summary)
    figure_metrics(name, summary)
    draw_slide_figure(name, summary)


def redraw_figures(name: str) -> None:
    """The figures of one dataset from its saved ``lazy_grid_summary.csv``."""
    summary = pd.read_csv(dataset_dir(name) / "lazy_grid_summary.csv")
    figure_strategies(name, summary)
    figure_metrics(name, summary)
    draw_slide_figure(name, summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--splits", type=int, default=N_SPLITS)
    parser.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved tables")
    args = parser.parse_args()
    for name in args.datasets:
        if args.figures_only:
            redraw_figures(name)
        else:
            write_outputs(name, run_dataset(load_dataset(name), args.splits, n_jobs()))


if __name__ == "__main__":
    main()
