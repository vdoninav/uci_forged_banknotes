"""Constraints on candidate descriptions: interval width, minimum support and description length.

README, Excellent solution: "Add constraints on description size: intent
length, interval width, subgraph size, sequence length, or number of tokens".
Three constraints are studied:

* ``width``   ``max_rel_width`` in ``WIDTHS``: a source whose box with the query
  is wider than this fraction of the training range in any feature generates
  no candidate (``src.candidate_generation.admissible_sources``). A query
  with no admissible candidate falls back to the larger-prior class.
* ``support`` ``min_support`` in ``SUPPORTS``: candidates with fewer supporters
  are not eligible for selection (a query with none falls back likewise).
* ``length``  number of features in the pattern (the interval analogue of
  itemset length): only the top-l features by ANOVA F
  (``sklearn.feature_selection.f_classif``) are used, ranked on the part
  the candidates are built from (never on validation or test rows).

Configurations: ``qw_precision`` and ``graded_hypothesis`` with the ``shared``
strategy at every k of ``K_VALUES`` and with ``all`` (no pruning, k = 0), plus
the two rules without ranking (classical lazy rule, accepted-share vote) for
width and length (``min_support`` does not change them: their acceptance
threshold stays 2).

Protocol, for every dataset and every split of ``src.data.repeated_splits``:

1. test part: each constraint value is evaluated on the test objects with the
   full training part as context (a sensitivity curve: every value is shown);
2. inner validation: the same evaluation on the ``INNER_FOLDS`` folds of the
   training part (``src.data.inner_folds``); the pooled inner F1 chooses one
   value per (constraint, configuration), ties going to the least restrictive
   value (no width limit, min_support 1, all features); its test F1 is then
   looked up next to the unconstrained test F1.

For speed, each candidate set is generated and scored once per (width, feature
subset) and query, and every ``min_support`` value is decided from it with
``src.topk_selection.Ranking.decide``, the decision path of ``evaluate_grid``
(``tests/test_e07.py`` checks that the labels are identical).

Outputs
-------
``results/<dataset>/constraints_width.csv``, ``constraints_support.csv``,
``constraints_features.csv``: one row per (constraint value, configuration)
with test scores over splits (mean, std, 95% t-interval, every split as
``f1_split<s>``), ``fallback_rate`` (share of test objects with no admissible
or eligible candidate, predicted as the larger-prior class), ``f1_answered``
(F1 on the test objects with at least one admissible or eligible candidate,
i.e. with the fallbacks treated as abstentions; ``classification_scores``),
``unclassified_rate`` (rules only), ``mean_generated`` (candidates generated
per query: the cost proxy), ``mean_eligible``, ``own_source_share`` (share of
generated candidates whose box covers only its own source and its duplicates),
``n_features`` and ``chosen_count`` (splits in which inner validation chose
this value for this configuration).
Treating the fallbacks as abstentions instead of predictions would not change
the overall F1 (``f1``): in all three datasets the larger-prior class is the
negative class, so a fallback is never a positive prediction and a fallback
positive is a false negative whether it is predicted or abstained.
``constraints_features.csv`` adds, for ``shared`` k = 1 of both metrics, a
diagnosis of the "corner effect" (with many features a box contains a training
object only if that object lies on the same side of the query as the source in
every feature): ``top1_mean_supporters`` (supporters of the top-1 candidate),
``top1_true_class_share`` (top-1 candidates of the query's true class),
``accepted_share`` (generated candidates with at least two supporters and no
opposers) and ``accepted_true_class_share`` (those of the query's true class);
the last two do not depend on the metric. The top-1 columns are means over the
test objects of a split, the accepted columns pool the candidates of a split;
both are then averaged over splits.
``results/<dataset>/constraints_validated.csv``: per split, constraint and
configuration the chosen value, its pooled inner F1, the number of tied values,
its test F1 and the unconstrained test F1.
``reports/figures/constraints_<width|support|features>.png``: F1 against the
constraint value per dataset, one line per k, validated choices marked.

Run: ``python -m experiments.e07_constraints [--datasets banknote wdbc] [--splits 10]``
"""
from __future__ import annotations

import argparse
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.feature_selection import f_classif

from experiments.common import dataset_dir, n_jobs, save_figure, save_table
from src.candidate_generation import IntervalContext, generate_candidates
from src.config import ABSTAIN, K_VALUES, N_SPLITS
from src.data import DATASET_NAMES, Dataset, inner_folds, load_dataset, repeated_splits
from src.evaluation import classification_scores, summarize
from src.ranking_metrics import score
from src.topk_selection import Ranking, accepted_share_vote, classical_rule_vote

METRICS = ("qw_precision", "graded_hypothesis")
WIDTHS = (None, 0.5, 0.3, 0.2, 0.1, 0.05)  # least to most restrictive
SUPPORTS = (1, 2, 3, 5, 10, 20, 40)
LENGTHS = {"banknote": (1, 2, 3, 4), "transfusion": (1, 2, 3), "wdbc": (1, 2, 3, 5, 10, 20, 30)}
RULE_MIN_SUPPORT = 2  # acceptance threshold of the rules without ranking
RULES = {"classical_rule": classical_rule_vote, "accepted_share": accepted_share_vote}
CONSTRAINTS = ("width", "support", "length")
OUTPUT_NAME = {"width": "constraints_width", "support": "constraints_support", "length": "constraints_features"}
CONFIG = ["metric", "strategy", "k"]


# ---------------------------------------------------------------------------- constraint values


def lengths_for(name: str, n_features: int) -> tuple[int, ...]:
    """Description lengths studied for a dataset (every length for datasets not in ``LENGTHS``)."""
    return LENGTHS.get(name, tuple(range(1, n_features + 1)))


def constraint_values(constraint: str, name: str, n_features: int) -> list:
    """Values of one constraint ordered from least to most restrictive (level 0 = unconstrained)."""
    if constraint == "width":
        return list(WIDTHS)
    if constraint == "support":
        return list(SUPPORTS)
    return sorted(lengths_for(name, n_features), reverse=True)


def value_label(value) -> str:
    """Printable constraint value; ``None`` (no width limit) is "none"."""
    return "none" if value is None else f"{value:g}"


def top_features(X: np.ndarray, y: np.ndarray, length: int) -> np.ndarray:
    """Columns of the ``length`` features with the largest ANOVA F on (X, y), in their original order.

    Ties and undefined F values (constant features count as F = -inf) are
    broken by the column index.
    """
    with warnings.catch_warnings():  # a constant feature is handled below, its warning is expected
        warnings.simplefilter("ignore")
        f_values, _ = f_classif(X, y)
    f_values = np.where(np.isfinite(f_values), f_values, -np.inf)
    order = np.lexsort((np.arange(X.shape[1]), -f_values))
    return np.sort(order[:length])


def feature_context(dataset: Dataset, rows: np.ndarray, columns: np.ndarray) -> IntervalContext:
    """Training context of ``rows`` restricted to ``columns``."""
    names = tuple(dataset.feature_names[j] for j in columns)
    X = dataset.X[np.ix_(rows, columns)]
    return IntervalContext(X, dataset.y[rows], ids=dataset.ids[rows], feature_names=names)


# ---------------------------------------------------------------------------- one candidate pass


def evaluate_pass(context: IntervalContext, queries, *, max_rel_width=None, supports=(1,)) -> dict:
    """Decisions of every configuration for every query, with candidates generated and scored once.

    Returns a dict with ``labels`` and ``retained`` keyed by
    ``(metric, strategy, k, min_support)`` (strategy "shared" for k in
    ``K_VALUES``, "all" with k = 0), ``rules`` keyed by rule name (``ABSTAIN``
    when unclassified, evaluated at ``RULE_MIN_SUPPORT``), and per-query
    ``n_generated`` and ``own_source`` (candidates covering only their own
    source and its duplicates). For the corner-effect diagnosis it also holds,
    keyed by metric, ``top1_class`` and ``top1_tp`` (class index and supporters
    of the top-1 candidate of ``shared`` k = 1 at min_support 1, -1 without
    candidates), ``accepted`` (per query and class index, candidates with at
    least ``RULE_MIN_SUPPORT`` supporters and no opposers) and ``classes``.
    """
    queries = np.asarray(queries, dtype=np.float64)
    n = len(queries)
    budgets = (("shared", K_VALUES), ("all", (0,)))
    keys = [(m, s, k, ms) for m in METRICS for ms in supports for s, ks in budgets for k in ks]
    winners = {key: np.empty(n, dtype=np.int64) for key in keys}
    retained = {key: np.empty(n, dtype=np.int64) for key in keys}
    rules = {rule: np.full(n, -1, dtype=np.int64) for rule in RULES}
    top1_class = {metric: np.full(n, -1, dtype=np.int64) for metric in METRICS}
    top1_tp = {metric: np.full(n, -1, dtype=np.int64) for metric in METRICS}
    accepted = np.zeros((n, context.n_classes), dtype=np.int64)
    n_generated = np.empty(n, dtype=np.int64)
    own_source = np.empty(n, dtype=np.int64)
    for i, query in enumerate(queries):
        cs = generate_candidates(context, query, max_rel_width=max_rel_width)
        n_generated[i] = len(cs)
        own_source[i] = int((cs.tp + cs.fp == cs.multiplicity).sum())
        accepted[i] = np.bincount(cs.label_idx[cs.accepted(RULE_MIN_SUPPORT)], minlength=context.n_classes)
        for rule, rule_vote in RULES.items():
            decision = rule_vote(cs, RULE_MIN_SUPPORT)
            if not decision.abstained:
                rules[rule][i] = decision.label_idx
        for metric in METRICS:
            scores = score(cs, metric)
            for min_support in supports:
                ranking = Ranking(cs, scores, cs.tp >= min_support if min_support > 1 else None)
                for strategy, ks in budgets:
                    for k in ks:
                        kept, _, decision = ranking.decide(strategy, k)
                        winners[(metric, strategy, k, min_support)][i] = decision.label_idx
                        retained[(metric, strategy, k, min_support)][i] = len(kept)
                        if (strategy, k, min_support) == ("shared", 1, 1) and len(kept):
                            top1_class[metric][i] = cs.label_idx[kept[0]]
                            top1_tp[metric][i] = cs.tp[kept[0]]
    classes = context.classes
    return {
        "labels": {key: classes[index] for key, index in winners.items()},
        "retained": retained,
        "rules": {rule: np.where(index >= 0, classes[np.maximum(index, 0)], ABSTAIN) for rule, index in rules.items()},
        "n_generated": n_generated,
        "own_source": own_source,
        "top1_class": top1_class,
        "top1_tp": top1_tp,
        "accepted": accepted,
        "classes": classes,
    }


def settings(name: str, n_features: int) -> list[tuple]:
    """Candidate passes of one evaluation: ``(width, length, supports, [(constraint, value), ...])``.

    The unconstrained pass serves width "none", every min_support value and
    the full description length.
    """
    unconstrained = [("width", None), ("length", n_features)] + [("support", s) for s in SUPPORTS]
    passes = [(None, n_features, SUPPORTS, unconstrained)]
    passes += [(w, n_features, (1,), [("width", w)]) for w in WIDTHS if w is not None]
    passes += [(None, l, (1,), [("length", l)]) for l in lengths_for(name, n_features) if l != n_features]
    return passes


def outcomes(result: dict, constraint: str, value, supports: tuple) -> dict:
    """Per-query outcomes of every configuration for one (constraint, value), keyed by (metric, strategy, k).

    Each entry is ``(labels, fallback)``; ``fallback`` marks queries decided by the
    prior fallback (no candidate retained), ``None`` for the rules.
    """
    min_support = value if constraint == "support" else 1
    assert min_support in supports
    out = {}
    for (metric, strategy, k, ms), labels in result["labels"].items():
        if ms == min_support:
            out[(metric, strategy, k)] = (labels, result["retained"][(metric, strategy, k, ms)] == 0)
    if constraint != "support":
        out.update({("-", rule, 0): (labels, None) for rule, labels in result["rules"].items()})
    return out


def evaluate_part(dataset: Dataset, fit_rows, query_rows) -> dict:
    """Outcomes of every (constraint, value, configuration) on ``query_rows`` with ``fit_rows`` as context.

    Returns ``{(constraint, value): {"configs": {...}, "result": pass result, "n_features": l}}``.
    """
    d = dataset.X.shape[1]
    out = {}
    for width, length, supports, targets in settings(dataset.name, d):
        columns = top_features(dataset.X[fit_rows], dataset.y[fit_rows], length)
        context = feature_context(dataset, fit_rows, columns)
        result = evaluate_pass(context, dataset.X[np.ix_(query_rows, columns)], max_rel_width=width, supports=supports)
        for constraint, value in targets:
            out[(constraint, value)] = {
                "configs": outcomes(result, constraint, value, supports), "result": result, "n_features": length
            }  # fmt: skip
    return out


# ---------------------------------------------------------------------------- one split


def corner_diagnostics(result: dict, y_true, metric: str) -> dict:
    """Top-1 and accepted-candidate statistics of one pass for ``shared`` k = 1 of ``metric``.

    Top-1 shares are over the queries with a candidate; accepted shares pool
    the candidates of all queries (NaN when there is none).
    """
    truth = np.searchsorted(result["classes"], y_true)
    top_class, top_tp = result["top1_class"][metric], result["top1_tp"][metric]
    has_top = top_class >= 0
    accepted = result["accepted"]
    n_accepted = int(accepted.sum())
    n_true = int(accepted[np.arange(len(truth)), truth].sum())
    return {
        "top1_mean_supporters": float(top_tp[has_top].mean()) if has_top.any() else np.nan,
        "top1_true_class_share": float((top_class[has_top] == truth[has_top]).mean()) if has_top.any() else np.nan,
        "accepted_share": n_accepted / max(int(result["n_generated"].sum()), 1),
        "accepted_true_class_share": n_true / n_accepted if n_accepted else np.nan,
    }


def test_rows(dataset: Dataset, split: int, part: dict, y_test) -> pd.DataFrame:
    """Test scores and candidate counts of every (constraint, value, configuration) of one split."""
    rows = []
    for (constraint, value), entry in part.items():
        result = entry["result"]
        for (metric, strategy, k), (labels, fallback) in entry["configs"].items():
            scores = classification_scores(y_test, labels)
            row = {"constraint": constraint, "value": value_label(value), **dict(zip(CONFIG, (metric, strategy, k)))}
            row.update({name: scores[name] for name in ("accuracy", "precision", "recall", "f1")})
            if fallback is None:
                unclassified = scores["abstention_rate"]
                row.update(fallback_rate=np.nan, f1_answered=np.nan, unclassified_rate=unclassified)
            else:
                abstained = np.where(fallback, ABSTAIN, labels)
                row.update(
                    fallback_rate=float(fallback.mean()),
                    f1_answered=classification_scores(y_test, abstained)["f1_answered"],
                    unclassified_rate=np.nan,
                )
            if constraint == "length" and strategy == "shared" and k == 1:
                row.update(corner_diagnostics(result, y_test, metric))
            row["mean_generated"] = float(result["n_generated"].mean())
            row["mean_eligible"] = (
                float(result["retained"][(METRICS[0], "all", 0, value if constraint == "support" else 1)].mean())
            )
            row["own_source_share"] = float(result["own_source"].sum() / max(result["n_generated"].sum(), 1))
            row["n_features"] = entry["n_features"]
            rows.append(row)
    table = pd.DataFrame(rows)
    table.insert(0, "split", split)
    return table


def validation_rows(dataset: Dataset, split: int, train) -> pd.DataFrame:
    """Pooled inner-fold F1 of every (constraint, value, configuration), from the training part only."""
    y_train = dataset.y[train]
    pooled: dict = {}
    for fit, val in inner_folds(y_train):
        part = evaluate_part(dataset, train[fit], train[val])
        for (constraint, value), entry in part.items():
            for config, (labels, _) in entry["configs"].items():
                empty = np.full(len(y_train), ABSTAIN, dtype=y_train.dtype)
                store = pooled.setdefault((constraint, value, *config), empty)
                store[val] = labels
    rows = [
        {"split": split, "constraint": c, "value": value_label(v), "metric": m, "strategy": s, "k": k,
         "val_f1": classification_scores(y_train, labels)["f1"]}
        for (c, v, m, s, k), labels in pooled.items()
    ]  # fmt: skip
    return pd.DataFrame(rows)


def add_level(table: pd.DataFrame, name: str, n_features: int) -> pd.DataFrame:
    """Add ``level``, the position of each value from least (0) to most restrictive."""
    levels = {
        (c, value_label(v)): i for c in CONSTRAINTS for i, v in enumerate(constraint_values(c, name, n_features))
    }
    return table.assign(level=[levels[(c, v)] for c, v in zip(table["constraint"], table["value"])])


def choose_values(validation: pd.DataFrame) -> pd.DataFrame:
    """Per (constraint, configuration): the value with the best pooled inner F1, ties to the lowest level.

    ``validation`` needs columns split, constraint, value, level, metric,
    strategy, k, val_f1. ``n_tied`` counts the values sharing the best F1.
    """
    rows = []
    for key, group in validation.groupby(["split", "constraint", *CONFIG], sort=False):
        ranked = group.sort_values(["val_f1", "level"], ascending=[False, True], kind="mergesort")
        best = ranked.iloc[0]
        n_tied = int(np.isclose(group["val_f1"], best["val_f1"], rtol=0.0, atol=1e-12).sum())
        rows.append(dict(zip(["split", "constraint", *CONFIG], key)) | {
            "chosen_value": best["value"], "chosen_level": int(best["level"]),
            "val_f1": best["val_f1"], "n_tied": n_tied,
        })  # fmt: skip
    return pd.DataFrame(rows)


def attach_test(chosen: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Look up the test F1 of each chosen value and of the unconstrained value (level 0); never used to choose."""
    keys = ["split", "constraint", *CONFIG]
    names = {"value": "chosen_value", "f1": "test_f1_chosen", "fallback_rate": "test_fallback_chosen"}
    picked = test.rename(columns=names)
    out = chosen.merge(picked[[*keys, "chosen_value", "test_f1_chosen", "test_fallback_chosen"]],
                       on=[*keys, "chosen_value"], how="left", validate="one_to_one")  # fmt: skip
    base = test[test["level"] == 0][[*keys, "f1"]].rename(columns={"f1": "test_f1_unconstrained"})
    out = out.merge(base, on=keys, how="left", validate="one_to_one")
    out["test_f1_gain"] = out["test_f1_chosen"] - out["test_f1_unconstrained"]
    return out


def run_split(dataset: Dataset, split: int, train, test) -> dict:
    """Test sensitivity rows, validation rows and validated choices of one split."""
    d = dataset.X.shape[1]
    part = evaluate_part(dataset, train, test)
    test_table = add_level(test_rows(dataset, split, part, dataset.y[test]), dataset.name, d)
    validation = add_level(validation_rows(dataset, split, train), dataset.name, d)
    chosen = attach_test(choose_values(validation), test_table)
    chosen.insert(0, "dataset", dataset.name)
    return {"test": test_table, "validated": chosen}


# ---------------------------------------------------------------------------- summaries

MEAN_COLUMNS = ("accuracy", "precision", "recall", "fallback_rate", "f1_answered", "unclassified_rate",
                "mean_generated", "mean_eligible", "own_source_share", "n_features")  # fmt: skip
CORNER_COLUMNS = ("top1_mean_supporters", "top1_true_class_share", "accepted_share", "accepted_true_class_share")
METRIC_ORDER = {"qw_precision": 0, "graded_hypothesis": 1, "-": 2}
STRATEGY_ORDER = {"shared": 0, "all": 1, "classical_rule": 2, "accepted_share": 3}


def summarize_curve(test: pd.DataFrame, validated: pd.DataFrame, constraint: str, name: str) -> pd.DataFrame:
    """One row per (value, configuration) of one constraint: test statistics over splits and validation counts.

    Columns of ``MEAN_COLUMNS`` (and ``CORNER_COLUMNS`` for ``length``) are
    averaged over splits under their own name.
    """
    part = test[test["constraint"] == constraint]
    columns = MEAN_COLUMNS + CORNER_COLUMNS * (constraint == "length")
    counts = validated[validated["constraint"] == constraint].groupby([*CONFIG, "chosen_value"]).size()
    rows = []
    for (level, value, metric, strategy, k), group in part.groupby(["level", "value", *CONFIG], sort=False):
        group = group.sort_values("split")
        stats = summarize(group["f1"])
        row = {"dataset": name, "constraint": constraint, "value": value, "level": level,
               "metric": metric, "strategy": strategy, "k": k, "n_splits": len(group)}  # fmt: skip
        row.update({f"f1_{s}": stats[s] for s in ("mean", "std", "ci_low", "ci_high")})
        row.update({column: group[column].mean() for column in columns})
        row["chosen_count"] = int(counts.get((metric, strategy, k, value), 0))
        row.update({f"f1_split{s}": f for s, f in zip(group["split"], group["f1"])})
        rows.append(row)
    table = pd.DataFrame(rows)
    keys = table.assign(_m=table["metric"].map(METRIC_ORDER), _s=table["strategy"].map(STRATEGY_ORDER))
    keys = keys.sort_values(["_m", "_s", "k", "level"], kind="mergesort")
    return keys.drop(columns=["_m", "_s"]).reset_index(drop=True)


def sort_validated(validated: pd.DataFrame) -> pd.DataFrame:
    """Validated choices in a canonical order: constraint, metric, strategy, k, split."""
    keys = validated.assign(
        _c=validated["constraint"].map(CONSTRAINTS.index),
        _m=validated["metric"].map(METRIC_ORDER),
        _s=validated["strategy"].map(STRATEGY_ORDER),
    )
    keys = keys.sort_values(["_c", "_m", "_s", "k", "split"], kind="mergesort")
    return keys.drop(columns=["_c", "_m", "_s"]).reset_index(drop=True)


# ---------------------------------------------------------------------------- figures

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600")  # dataviz reference slots 1-4 (light), one per k
INK, MUTED, GRID = "#191919", "#666666", "#eeeeee"
X_LABEL = {
    "width": "maximum relative box width (left: unconstrained)",
    "support": "minimum support (supporters required)",
    "length": "description length l (features kept by ANOVA F)",
}
EXTRA_ROWS = {
    "width": (
        ("mean_generated", "generated candidates per query (log)"),
        ("fallback_rate", "share of test objects\nwith no candidate"),
    ),
    "support": (("fallback_rate", "share of test objects\nwith no eligible candidate"),),
    "length": (("own_source_share", "share of candidates covering\nonly their own source"),),
}
TITLE = {"width": "Interval-width constraint", "support": "Minimum-support constraint",
         "length": "Description-length constraint"}  # fmt: skip
RULE_STYLE = {"classical_rule": ("--", "classical lazy rule"),
              "accepted_share": ("-.", "accepted-share vote")}  # fmt: skip


def style_axis(ax, curve: pd.DataFrame, ylabel: str, title: str | None) -> None:
    """Categorical x ticks at the constraint values, recessive grid, labelled axes."""
    ticks = curve.drop_duplicates("level").sort_values("level")
    ax.set_xticks(ticks["level"], ticks["value"])
    ax.set_ylabel(ylabel, fontsize=8)
    if title:
        ax.set_title(title, fontsize=10, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def rows_of(curve: pd.DataFrame, metric: str, strategy: str, k: int) -> pd.DataFrame:
    """Curve rows of one configuration, ordered by level."""
    mask = (curve["metric"] == metric) & (curve["strategy"] == strategy) & (curve["k"] == k)
    return curve[mask].sort_values("level")


def plot_f1_panel(ax, curve: pd.DataFrame, metric: str) -> None:
    """Mean test F1 per value: one line per k, no pruning as reference, validated choices as rings."""
    for color, k in zip(PALETTE, K_VALUES):
        rows = rows_of(curve, metric, "shared", k)
        ax.plot(rows["level"], rows["f1_mean"], color=color, linewidth=2, marker="o", markersize=4, label=f"top-{k}")
        chosen = rows[rows["chosen_count"] > 0]
        ax.scatter(chosen["level"], chosen["f1_mean"], s=20 + 14 * chosen["chosen_count"], facecolors="none",
                   edgecolors=color, linewidths=1.2, zorder=3)  # fmt: skip
    rows = rows_of(curve, metric, "all", 0)
    label = "all candidates (no pruning)"
    ax.plot(rows["level"], rows["f1_mean"], color=INK, linewidth=1.2, linestyle=":", label=label)


def plot_rules_panel(ax, curve: pd.DataFrame) -> None:
    """Mean test F1 of the two rules without ranking per value (unclassified objects count as wrong)."""
    for strategy, (linestyle, label) in RULE_STYLE.items():
        rows = rows_of(curve, "-", strategy, 0)
        ax.plot(rows["level"], rows["f1_mean"], color=MUTED, linewidth=1.5, linestyle=linestyle, label=label)
    ax.set_ylim(-0.03, 1.03)


def plot_extra_panel(ax, curve: pd.DataFrame, column: str) -> None:
    """A metric-independent quantity per value (candidate counts, fallback or own-source share)."""
    rows = rows_of(curve, METRICS[0], "shared", K_VALUES[0])
    ax.plot(rows["level"], rows[column], color=INK, linewidth=2, marker="o", markersize=4)
    if column == "mean_generated":
        ax.set_yscale("log")
    else:
        ax.set_ylim(-0.03, 1.03)


def figure_constraint(constraint: str, curves: dict) -> None:
    """F1 against the constraint value: columns = datasets; rows = the two metrics, rules, then extra panels.

    The rules row is drawn only for constraints that change the rules (not ``support``).
    """
    names = list(curves)
    with_rules = constraint != "support"
    extra = ((None, "test F1, rules without ranking\n(unclassified = wrong)"),) * with_rules + EXTRA_ROWS[constraint]
    n_rows = 2 + len(extra)
    fig, axes = plt.subplots(n_rows, len(names), figsize=(4.2 * len(names), 2.6 * n_rows), squeeze=False)
    for col, name in enumerate(names):
        curve = curves[name][constraint]
        for row, metric in enumerate(METRICS):
            plot_f1_panel(axes[row, col], curve, metric)
            style_axis(axes[row, col], curve, f"test F1, {metric}", name if row == 0 else None)
        for row, (column, label) in enumerate(extra, start=2):
            if column is None:
                plot_rules_panel(axes[row, col], curve)
            else:
                plot_extra_panel(axes[row, col], curve, column)
            style_axis(axes[row, col], curve, label, None)
        axes[-1, col].set_xlabel(X_LABEL[constraint], fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=MUTED, marker="o", markerfacecolor="none", linestyle="none", markersize=9))
    labels.append("ring: value chosen by inner validation (size = number of splits)")
    if with_rules:
        rule_handles, rule_labels = axes[2, 0].get_legend_handles_labels()
        handles, labels = handles + rule_handles, labels + rule_labels
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    n_splits = int(max(curves[name][constraint]["n_splits"].max() for name in names))
    fig.suptitle(f"{TITLE[constraint]}: mean test F1 over {n_splits} splits (sensitivity curve, shared top-k)", y=1.05)
    fig.tight_layout()
    save_figure(fig, OUTPUT_NAME[constraint])


# ---------------------------------------------------------------------------- driver


def run_dataset(dataset: Dataset, n_splits: int, jobs: int) -> dict:
    """Run every split (in parallel over splits) and concatenate the tables in split order."""
    splits = repeated_splits(dataset.y, n_splits=n_splits)
    tasks = (delayed(run_split)(dataset, s, train, test) for s, (train, test) in enumerate(splits))
    parts = []
    for part in Parallel(n_jobs=jobs, return_as="generator")(tasks):
        chosen = part["validated"]
        split = int(chosen["split"].iloc[0])
        qwp = chosen[(chosen["metric"] == "qw_precision") & (chosen["strategy"] == "shared") & (chosen["k"] == 1)]
        picks = ", ".join(f"{r.constraint}={r.chosen_value} (test F1 {r.test_f1_chosen:.4f})" for r in qwp.itertuples())
        print(f"{dataset.name} split {split}: qw_precision/shared/k=1 validated {picks}", flush=True)
        parts.append(part)
    return {name: pd.concat([p[name] for p in parts], ignore_index=True) for name in ("test", "validated")}


def write_outputs(name: str, tables: dict) -> dict:
    """Write the four CSVs of one dataset; return its curve tables (one per constraint) for the figures."""
    out = dataset_dir(name)
    curves = {c: summarize_curve(tables["test"], tables["validated"], c, name) for c in CONSTRAINTS}
    for constraint, curve in curves.items():
        save_table(curve, out / f"{OUTPUT_NAME[constraint]}.csv")
    save_table(sort_validated(tables["validated"]), out / "constraints_validated.csv")
    return curves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    parser.add_argument("--splits", type=int, default=N_SPLITS)
    args = parser.parse_args()
    curves = {}
    for name in args.datasets:
        curves[name] = write_outputs(name, run_dataset(load_dataset(name), args.splits, n_jobs()))
    for constraint in CONSTRAINTS:
        figure_constraint(constraint, curves)


if __name__ == "__main__":
    main()
