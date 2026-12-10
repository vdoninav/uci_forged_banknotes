"""Interpretability analysis: worked predictions with their retained candidates, supporters and opposers.

What is computed (fixed split = split 0 of ``src.data.repeated_splits``; the test
part is only predicted, nothing is chosen by a test score)

1. ``results/<dataset>/explanation_stats.csv``: for every test object and every
   metric in ``STATS_METRICS`` x k in ``K_VALUES`` (strategy ``shared``) the
   retained candidates are summarised: mean supporters and opposers per retained
   candidate, share covering only copies of their own source (trivial local
   candidates), share unfalsified (fp = 0), accepted (fp = 0 and tp >= 2),
   closed, strict hypotheses, mean relative box width, share of predictions
   whose retained candidates all vote for one class, and test F1.
2. Banknote: six test objects chosen by the deterministic rules in
   ``SELECTION_RULES`` from the decisions of the configurations fixed in advance
   (``qw_precision`` and ``graded_hypothesis``, strategy ``shared``). The last
   rule takes the object whose retained candidates have the most opposers, so
   that one explanation shows supporters against opposers. Each object is
   explained at k = ``K_SHOWN`` under both metrics, with a k = 1, 3, 5, 10
   comparison. Output: ``results/banknote/explanations.md`` and
   ``results/banknote/explanations.json``.
3. Transfusion and wdbc: two test objects each (rules in ``example_rules``),
   explained under the configuration chosen by inner validation on the training
   part of split 0 (scope "overall" of ``results/<dataset>/lazy_validated.csv``,
   written by e03). Output: ``results/<dataset>/explanation_examples.md``.
4. README robot fixture (rows 1-7, query 8), every candidate retained:
   ``results/fixture/explanation_query8.md``, with the README expectations
   checked against the computed boxes and identifiers.
5. Banknote: ``reports/figures/candidate_box_example.png``, one candidate drawn
   exactly in a two-feature context (see ``candidate_box_example``).

The script also checks that its test F1 values equal those of e03 on split 0
(``lazy_grid_splits.csv``) and prints the result. All outputs are deterministic.

Run: ``python -m experiments.e06_explanations [--datasets banknote wdbc]``
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from experiments.common import RESULTS, context_for, dataset_dir, plt, save_figure, save_table
from src.candidate_generation import IntervalContext, generate_candidates
from src.config import K_VALUES
from src.data import DATASET_NAMES, Dataset, fixed_split, load_dataset
from src.evaluation import classification_scores
from src.explanations import annotate, compare_k, render_explanation, render_k_comparison, to_jsonable
from src.lazy_classifier import LazyTopKClassifier
from src.ranking_metrics import score
from src.topk_selection import Ranking

STATS_METRICS = ("locality", "qw_precision", "wracc", "wilson", "graded_hypothesis")
FIXED_METRICS = ("qw_precision", "graded_hypothesis")  # fixed in advance; the first is the primary one
K_SHOWN = 5  # budget of the worked explanations (fixed in advance, the middle of K_VALUES)
MIN_SUPPORT = 2  # acceptance rule of the README reference example
SELECTION_RULES = (
    ("confident_0", "the correctly classified object of class 0 with the largest margin, then largest winner weight"),
    ("confident_1", "the correctly classified object of class 1 with the largest margin, then largest winner weight"),
    ("weakest_correct", "the correctly classified object with the smallest margin, then smallest winner weight"),
    ("misclassified", "the object misclassified by the most of the configurations {metrics} x k in {ks}"),
    ("disagreement", "the object with the smallest margin whose retained candidates vote for both classes"),
    ("opposers", "the object whose retained candidates have the most opposers under {second} at k = {k}"),
)
ROBOTS = np.array(
    [(3, 6, 2, 100), (2, 6, 3, 200), (3, 6, 3, 200), (2, 4, 2, 100), (3, 6, 1, 200), (1, 2, 1, 300), (2, 6, 1, 100)],
    dtype=np.float64,
)
ROBOT_LABELS = np.array(["+", "+", "+", "+", "+", "-", "-"])
ROBOT_FEATURES = ("speed", "runtime", "payload", "depth")
ROBOT_QUERY = np.array([3, 6, 2, 150], dtype=np.float64)
ROBOT_EXPECTED = {  # README "Reference check for interval candidates"
    2: ("[2,3] × [6,6] × [2,3] × [150,200]", ((2, 6, 2, 150), (3, 6, 3, 200)), [2, 3], []),
    7: ("[2,3] × [6,6] × [1,2] × [100,150]", ((2, 6, 1, 100), (3, 6, 2, 150)), [7], [1]),
}
STATS_COLUMNS = [
    "dataset", "metric", "strategy", "k", "n_test", "mean_retained", "mean_supporters", "mean_opposers",
    "share_trivial", "share_unfalsified", "share_accepted", "share_closed", "share_strict", "mean_rel_width",
    "share_unanimous", "f1", "accuracy",
]  # fmt: skip


# ---------------------------------------------------------------------------- per-query outcomes


def query_outcomes(
    context: IntervalContext, X_test, ids, metrics, ks, strategy: str = "shared"
) -> pd.DataFrame:
    """Decision and retained-candidate summary of every (query, metric, k), candidates generated once per query.

    Uses the same decision path (``Ranking.decide``) as ``LazyTopKClassifier``.
    Counts are sums over the retained candidates of one query.
    """
    rows = []
    for query, object_id in zip(X_test, ids):
        cs = generate_candidates(context, query)
        trivial = (cs.tp + cs.fp) == cs.multiplicity
        accepted, strict = cs.accepted(MIN_SUPPORT), cs.strict_hypothesis(MIN_SUPPORT)
        for metric in metrics:
            ranking = Ranking(cs, score(cs, metric))
            for k in ks:
                kept, _, decision = ranking.decide(strategy, k)
                classes = set(cs.label_idx[kept].tolist())
                rows.append(
                    {
                        "id": int(object_id), "metric": metric, "k": k,
                        "predicted": context.classes[decision.label_idx].item(),
                        "margin": float(decision.margin), "win_weight": float(decision.weights.max()),
                        "n_retained": len(kept), "supporters": int(cs.tp[kept].sum()),
                        "opposers": int(cs.fp[kept].sum()), "trivial": int(trivial[kept].sum()),
                        "unfalsified": int(cs.unfalsified[kept].sum()), "accepted": int(accepted[kept].sum()),
                        "closed": int(cs.closed[kept].sum()), "strict": int(strict[kept].sum()),
                        "rel_width": float((1.0 - cs.locality[kept]).sum()), "unanimous": len(classes) <= 1,
                    }
                )  # fmt: skip
    return pd.DataFrame(rows)


def explanation_stats(name: str, outcomes: pd.DataFrame, y_by_id: pd.Series, strategy: str = "shared"):
    """One row per (metric, k): retained-candidate averages and test scores (see the module docstring)."""
    rows = []
    for (metric, k), group in outcomes.groupby(["metric", "k"], sort=False):
        retained = group["n_retained"].sum()
        scores = classification_scores(y_by_id.loc[group["id"]].to_numpy(), group["predicted"].to_numpy())
        row = {"dataset": name, "metric": metric, "strategy": strategy, "k": k, "n_test": len(group)}
        row["mean_retained"] = group["n_retained"].mean()
        row["mean_supporters"] = group["supporters"].sum() / retained
        row["mean_opposers"] = group["opposers"].sum() / retained
        for column in ("trivial", "unfalsified", "accepted", "closed", "strict"):
            row[f"share_{column}"] = group[column].sum() / retained
        row["mean_rel_width"] = group["rel_width"].sum() / retained
        row["share_unanimous"] = group["unanimous"].mean()
        row.update({"f1": scores["f1"], "accuracy": scores["accuracy"]})
        rows.append(row)
    return pd.DataFrame(rows)[STATS_COLUMNS]


def check_against_e03(name: str, stats: pd.DataFrame) -> str:
    """Compare the F1 of every (metric, shared, k) with e03's split-0 value; returns a one-line verdict."""
    path = RESULTS / name / "lazy_grid_splits.csv"
    if not path.exists():
        return f"{name}: e03 table {path.relative_to(RESULTS.parent)} not found, F1 cross-check skipped"
    grid = pd.read_csv(path)
    grid = grid[(grid["split"] == 0) & (grid["strategy"] == "shared")][["metric", "k", "f1"]]
    merged = stats.merge(grid, on=["metric", "k"], suffixes=("", "_e03"), validate="one_to_one")
    worst = float(np.abs(merged["f1"] - merged["f1_e03"]).max())
    verdict = "consistent" if worst < 1e-9 else "INCONSISTENT"
    return f"{name}: F1 of {len(merged)} configurations vs e03 split 0: {verdict} (max abs diff {worst:.2e})"


# ---------------------------------------------------------------------------- selection of objects


def first_id(frame: pd.DataFrame, by: list[str], ascending: list[bool]) -> int | None:
    """Identifier of the first row after sorting by ``by`` then by id; None for an empty frame."""
    if frame.empty:
        return None
    return int(frame.sort_values([*by, "id"], ascending=[*ascending, True], kind="mergesort")["id"].iloc[0])


def select_banknote_objects(outcomes: pd.DataFrame, y_by_id: pd.Series) -> list[dict]:
    """Apply ``SELECTION_RULES`` in order; an object is chosen at most once.

    Primary decisions are those of ``FIXED_METRICS[0]`` at ``K_SHOWN``. The rule
    "disagreement" falls back to the second fixed metric when no primary decision
    has retained candidates of both classes, and the rule "opposers" always uses
    the second metric; in both cases the margin and the winner weight shown are
    those of the second metric, and the note says so. A rule with no eligible
    object at all falls back to the smallest primary margin among the remaining
    objects (and says so).
    """
    primary = outcomes[(outcomes["metric"] == FIXED_METRICS[0]) & (outcomes["k"] == K_SHOWN)].copy()
    primary["true"] = y_by_id.loc[primary["id"]].to_numpy()
    primary["correct"] = primary["predicted"] == primary["true"]
    fixed = outcomes[outcomes["metric"].isin(FIXED_METRICS)]
    wrong = (fixed["predicted"].to_numpy() != y_by_id.loc[fixed["id"]].to_numpy())
    primary = primary.merge(fixed.assign(wrong=wrong).groupby("id")["wrong"].sum().rename("n_wrong"), on="id")
    second = outcomes[(outcomes["metric"] == FIXED_METRICS[1]) & (outcomes["k"] == K_SHOWN)]
    from_second = f"margin and winner weight are those of {FIXED_METRICS[1]} at k = {K_SHOWN}"
    chosen: list[dict] = []
    for key, text in SELECTION_RULES:
        pool = primary[~primary["id"].isin([c["id"] for c in chosen])]
        second_pool = second[second["id"].isin(pool["id"])]
        fallback, shown = "", None  # ``shown``: the row whose margin and winner weight are reported
        if key.startswith("confident_"):
            label = int(key[-1])
            pick = first_id(pool[pool["correct"] & (pool["true"] == label)], ["margin", "win_weight"], [False, False])
        elif key == "weakest_correct":
            pick = first_id(pool[pool["correct"]], ["margin", "win_weight"], [True, True])
        elif key == "misclassified":
            pick = first_id(pool[pool["n_wrong"] > 0], ["n_wrong", "margin"], [False, True])
        elif key == "disagreement":
            pick = first_id(pool[~pool["unanimous"]], ["margin"], [True])
            if pick is None:
                pick = first_id(second_pool[~second_pool["unanimous"]], ["margin"], [True])
                if pick is not None:
                    shown = second_pool[second_pool["id"] == pick].iloc[0]
                    fallback = f"none under {FIXED_METRICS[0]}; {from_second}"
        else:
            with_opposers = second_pool[second_pool["opposers"] > 0]
            pick = first_id(with_opposers, ["opposers", "margin"], [False, True])
            if pick is not None:
                shown = second_pool[second_pool["id"] == pick].iloc[0]
                fallback = f"{int(shown['opposers'])} opposers in the retained candidates; {from_second}"
        if pick is None:
            pick = first_id(pool, ["margin"], [True])
            fallback = "no object qualifies; fallback: smallest primary margin among the remaining objects"
        row = pool[pool["id"] == pick].iloc[0]
        shown = row if shown is None else shown
        rule = text.format(metrics=" and ".join(FIXED_METRICS), ks=", ".join(map(str, K_VALUES)),
                           second=FIXED_METRICS[1], k=K_SHOWN)
        chosen.append({"id": pick, "rule": key, "rule_text": rule, "fallback": fallback, "true": int(row["true"]),
                       "margin": float(shown["margin"]), "win_weight": float(shown["win_weight"]),
                       "n_wrong": int(row["n_wrong"])})
    return chosen


def example_rules(outcomes: pd.DataFrame, y_by_id: pd.Series, positive: int) -> list[dict]:
    """Two objects: the correct positive with the largest margin, and the misclassified one with the largest margin.

    Fallbacks: a correct object of any class, and the correct object with the smallest margin.
    """
    frame = outcomes.assign(true=y_by_id.loc[outcomes["id"]].to_numpy())
    correct = frame[frame["predicted"] == frame["true"]]
    wrong = frame[frame["predicted"] != frame["true"]]
    picks = []
    good = first_id(correct[correct["true"] == positive], ["margin"], [False])
    text = f"the correctly classified object of class {positive} with the largest margin"
    if good is None:
        good, text = first_id(correct, ["margin"], [False]), "the correctly classified object with the largest margin"
    picks.append({"id": good, "rule": "correct", "rule_text": text})
    bad = first_id(wrong, ["margin"], [False])
    text = "the misclassified object with the largest margin (the most confident error)"
    if bad is None:
        bad = first_id(correct[correct["id"] != good], ["margin"], [True])
        text = "no misclassified object; the correctly classified object with the smallest margin"
    picks.append({"id": bad, "rule": "wrong", "rule_text": text})
    return picks


# ---------------------------------------------------------------------------- explanations


def classifier(dataset: Dataset, train, metric: str, strategy: str, k: int) -> LazyTopKClassifier:
    """A lazy classifier fitted on the training part (identifiers are dataset row ids)."""
    model = LazyTopKClassifier(metric, strategy, k)
    return model.fit(dataset.X[train], dataset.y[train], ids=dataset.ids[train], feature_names=dataset.feature_names)


def explain_object(model: LazyTopKClassifier, query, expected_label) -> tuple[dict, list[dict]]:
    """Annotated explanation and k comparison; checks that the prediction equals the outcome table's."""
    explanation = annotate(model.explain(query), model.context_, MIN_SUPPORT)
    if explanation["predicted"] != expected_label:
        raise AssertionError("LazyTopKClassifier.explain disagrees with the per-query outcome table")
    return explanation, compare_k(model, query)


def extreme(values: pd.Series, pick, spec: str = ".4f") -> str:
    """``max`` or ``min`` of ``values`` with every metric attaining it, e.g. "`a`, `b` (0.9437)"."""
    best = pick(values)
    names = ", ".join(f"`{name}`" for name in values.index[np.isclose(values, best, rtol=0.0, atol=1e-12)])
    return f"{names} ({format(best, spec)})"


def stats_markdown(stats: pd.DataFrame) -> str:
    """The explanation_stats table as Markdown, plus findings computed from it."""
    columns = ["metric", "k", "mean_retained", "mean_supporters", "mean_opposers", "share_trivial",
               "share_unfalsified", "share_accepted", "share_strict", "mean_rel_width", "share_unanimous", "f1"]
    lines = ["| " + " | ".join(columns) + " |", "|---|" + "---:|" * (len(columns) - 1)]
    for row in stats.itertuples():
        cells = [row.metric, row.k] + [f"{getattr(row, c):.4f}" for c in columns[2:]]
        lines.append("| " + " | ".join(str(c) for c in cells) + " |")
    at_k = stats[stats["k"] == K_SHOWN].set_index("metric")
    lines += [
        "",
        f"Findings at k = {K_SHOWN} (computed from the table above; tied metrics are all listed):",
        f"- Share of retained candidates that cover only their source (trivial local candidates): highest "
        f"{extreme(at_k['share_trivial'], max)}, lowest {extreme(at_k['share_trivial'], min)}.",
        f"- Supporters per retained candidate: most {extreme(at_k['mean_supporters'], max, '.2f')}, fewest "
        f"{extreme(at_k['mean_supporters'], min, '.2f')}.",
        f"- Opposers per retained candidate: most {extreme(at_k['mean_opposers'], max, '.2f')}, fewest "
        f"{extreme(at_k['mean_opposers'], min, '.2f')}.",
        f"- Strict formal hypotheses among the retained candidates: most {extreme(at_k['share_strict'], max)}.",
    ]
    for metric in FIXED_METRICS:
        curve = stats[stats["metric"] == metric].set_index("k")
        lines.append(
            f"- `{metric}` from k = {K_VALUES[0]} to k = {K_VALUES[-1]}: unanimous predictions "
            f"{curve.loc[K_VALUES[0], 'share_unanimous']:.4f} -> {curve.loc[K_VALUES[-1], 'share_unanimous']:.4f}, "
            f"trivial share {curve.loc[K_VALUES[0], 'share_trivial']:.4f} -> "
            f"{curve.loc[K_VALUES[-1], 'share_trivial']:.4f}, F1 {curve.loc[K_VALUES[0], 'f1']:.4f} -> "
            f"{curve.loc[K_VALUES[-1], 'f1']:.4f}."
        )
    return "\n".join(lines) + "\n"


LIMITS = """## What these explanations do not show

- A candidate box is built from the query itself, so its narrowness is partly the query's doing; supporters show
  that similar training objects share the class, not why. Nothing here is causal.
- Relative widths are measured against the training range of each feature; a feature with a long tail makes every
  box look narrow on it.
- A trivial local candidate (it covers only its source) is a nearest-neighbour statement: one training object
  close to the query has this class. Its precision 1.0 rests on that one description.
- An accepted candidate (fp = 0, tp >= 2) is a strict formal hypothesis only if it is also closed, i.e. the bounding
  box of its supporters contains the query; compare `share_accepted` with `share_strict` in the table.
- Vote weights are sums of metric scores, not probabilities; a margin of 1 means only that no retained candidate
  voted for the other class.
- The worked objects are chosen by the stated rules from one split; they illustrate the method and are not a sample
  from which rates can be estimated. The rates are in `explanation_stats.csv`.
"""


def object_section(title: str, rule_text: str, true_label, explained: dict, comparisons: dict) -> list[str]:
    """Markdown for one selected test object under one or more metrics."""
    lines = [f"### {title}", "", f"Selection rule: {rule_text}.", ""]
    lines.append("Decision across budgets (prediction for each k; the explanation below uses the configured k):")
    lines.append("")
    for metric, rows in comparisons.items():
        table = render_k_comparison(rows, metric, true_label).splitlines()
        lines += table if metric == next(iter(comparisons)) else table[2:]
    lines.append("")
    for metric, explanation in explained.items():
        lines.append(render_explanation(explanation, title=f"{metric}, k = {explanation['k']}", true_label=true_label))
    return lines


# ---------------------------------------------------------------------------- one candidate, drawn

BOX_FEATURES = ("variance", "skewness")  # two of the four banknote features: the drawn box is exact
BOX_SUPPORTERS = (5, 30)  # inclusive range of supporters of the drawn candidate (readable, not a sliver)
BOX_OPPOSERS = (1, 5)  # inclusive range of opposers: the picture should show both kinds of evidence
CLASS_COLOURS = ("#3a6ea5", "#d9822b")


def select_box_example(context: IntervalContext, queries, query_ids, query_labels) -> dict | None:
    """The candidate shown in ``candidate_box_example.png``, chosen by a fixed rule.

    Rule: take the test objects in increasing id order; for each, generate its
    candidates with the production code (``generate_candidates`` on ``context``)
    and take the sources of the query's true class in increasing id order. The
    first candidate with ``BOX_SUPPORTERS[0] <= tp <= BOX_SUPPORTERS[1]`` and
    ``BOX_OPPOSERS[0] <= fp <= BOX_OPPOSERS[1]`` is returned as a dict with the
    query, its id and label, the candidate set and the candidate's index; None
    if no test object has such a candidate.
    """
    queries, query_ids, query_labels = np.asarray(queries), np.asarray(query_ids), np.asarray(query_labels)
    for p in np.argsort(query_ids, kind="stable"):
        cs = generate_candidates(context, queries[p])
        source_ids = cs.source_ids
        for i in np.argsort(source_ids, kind="stable"):
            if cs.labels[i] != query_labels[p]:
                continue
            if BOX_SUPPORTERS[0] <= cs.tp[i] <= BOX_SUPPORTERS[1] and BOX_OPPOSERS[0] <= cs.fp[i] <= BOX_OPPOSERS[1]:
                return {"query_id": int(query_ids[p]), "query": queries[p], "label": query_labels[p],
                        "candidates": cs, "index": int(i), "source_id": int(source_ids[i])}
    return None


def draw_candidate_box(context: IntervalContext, example: dict, n_features: int):
    """Figure of one two-feature candidate: training objects, the box, its supporters and opposers.

    Supporters and opposers are recomputed from the drawn box and checked
    against the production counts, so the picture and the title cannot disagree.
    """
    cs, i = example["candidates"], example["index"]
    lo, hi, label = cs.lo[i], cs.hi[i], cs.labels[i]
    inside = ((context.X >= lo) & (context.X <= hi)).all(axis=1)
    supporters, opposers = inside & (context.y == label), inside & (context.y != label)
    if (supporters.sum(), opposers.sum()) != (cs.tp[i], cs.fp[i]):
        raise AssertionError("drawn box disagrees with the production supporter/opposer counts")
    source = context.X[cs.source[i]]
    query = example["query"]
    fx, fy = context.feature_names
    width, height = hi - lo
    window_lo = lo - np.array([0.45 * width, 1.1 * height])
    window_hi = hi + np.array([0.45 * width, 1.1 * height])
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    for c, colour in zip(context.classes, CLASS_COLOURS):
        rows = (context.y == c) & ~inside
        ax.scatter(context.X[rows, 0], context.X[rows, 1], s=16, color=colour, alpha=0.35, linewidths=0,
                   label=f"training objects, class {c}", zorder=1)
    ax.add_patch(plt.Rectangle(lo, width, height, facecolor="#f3e9a8", edgecolor="#222222", linewidth=1.8,
                               alpha=0.6, zorder=2, label="candidate box = meet(q, s)"))
    own = CLASS_COLOURS[list(context.classes).index(label)]
    other = CLASS_COLOURS[1 - list(context.classes).index(label)]
    ax.scatter(context.X[supporters, 0], context.X[supporters, 1], s=46, color=own, edgecolors="black",
               linewidths=0.7, zorder=3, label=f"supporters, class {label} (tp = {cs.tp[i]})")
    ax.scatter(context.X[opposers, 0], context.X[opposers, 1], s=120, marker="X", color=other, edgecolors="black",
               linewidths=0.9, zorder=4, label=f"opposers, other class (fp = {cs.fp[i]})")
    ax.scatter(*query, s=320, marker="*", color="black", zorder=5, label="query q")
    ax.scatter(*source, s=130, marker="D", facecolor="white", edgecolors="black", linewidths=1.8, zorder=5,
               label="source s")
    label_box = {"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "none", "alpha": 0.85}
    ax.annotate(f"q (test id {example['query_id']})", query, xytext=(0, -28), textcoords="offset points",
                ha="center", fontsize=15, fontweight="bold", bbox=label_box, zorder=6)
    ax.annotate(f"s (training id {example['source_id']}, class {label})", source, xytext=(0, 16),
                textcoords="offset points", ha="center", fontsize=15, fontweight="bold", bbox=label_box, zorder=6)
    ax.set_xlim(window_lo[0], window_hi[0])
    ax.set_ylim(window_lo[1], window_hi[1])
    ax.set_xlabel(f"{fx} (feature 1)", fontsize=16)
    ax.set_ylabel(f"{fy} (feature 2)", fontsize=16)
    ax.tick_params(labelsize=14)
    ax.set_title(f"One candidate: the box of query q and training object s\n({context.d} of {n_features} features, "
                 f"tp = {cs.tp[i]}, fp = {cs.fp[i]})", fontsize=17)
    ax.grid(True, linewidth=0.4, alpha=0.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=14.5, frameon=False)
    overview = ax.inset_axes([0.015, 0.62, 0.28, 0.30])  # all training objects; the frame marks the zoomed window
    for c, colour in zip(context.classes, CLASS_COLOURS):
        rows = context.y == c
        overview.scatter(context.X[rows, 0], context.X[rows, 1], s=2, color=colour, alpha=0.5, linewidths=0)
    overview.add_patch(plt.Rectangle(window_lo, *(window_hi - window_lo), fill=False, edgecolor="black",
                                     linewidth=1.2))
    overview.set_xticks([])
    overview.set_yticks([])
    overview.set_title("all training objects", fontsize=12, pad=3)
    overview.set_facecolor("white")
    fig.tight_layout()
    return fig


def candidate_box_example(dataset: Dataset, train, test):
    """``reports/figures/candidate_box_example.png`` from the fixed split, features ``BOX_FEATURES`` only.

    The context is the training part restricted to two columns (as in
    ``e07_constraints.feature_context``), so the box, its supporters and its
    opposers are those of a real two-feature candidate, not a projection. The
    candidate is chosen by ``select_box_example``.
    """
    columns = [dataset.feature_names.index(f) for f in BOX_FEATURES]
    context = IntervalContext(dataset.X[np.ix_(train, columns)], dataset.y[train], ids=dataset.ids[train],
                              feature_names=BOX_FEATURES)
    example = select_box_example(context, dataset.X[np.ix_(test, columns)], dataset.ids[test], dataset.y[test])
    if example is None:
        raise RuntimeError("no test object has a candidate matching BOX_SUPPORTERS and BOX_OPPOSERS")
    path = save_figure(draw_candidate_box(context, example, dataset.X.shape[1]), "candidate_box_example")
    cs, i = example["candidates"], example["index"]
    print(f"{dataset.name}: {path.relative_to(RESULTS.parent)} (query id {example['query_id']}, source id "
          f"{example['source_id']}, tp = {cs.tp[i]}, fp = {cs.fp[i]})", flush=True)
    return example


# ---------------------------------------------------------------------------- datasets


def run_banknote(dataset: Dataset, train, test, outcomes: pd.DataFrame, stats: pd.DataFrame) -> None:
    """explanations.md and explanations.json for the selected banknote test objects (one per rule)."""
    y_by_id = pd.Series(dataset.y[test], index=dataset.ids[test])
    chosen = select_banknote_objects(outcomes, y_by_id)
    models = {metric: classifier(dataset, train, metric, "shared", K_SHOWN) for metric in FIXED_METRICS}
    position = {int(i): p for p, i in enumerate(dataset.ids)}
    validated = pd.read_csv(RESULTS / dataset.name / "lazy_validated.csv")
    overall = validated[(validated["split"] == 0) & (validated["scope"] == "overall")].iloc[0]
    lines = [
        "# Banknote: worked explanations of top-k lazy predictions",
        "",
        f"Fixed split (split 0, stratified, random_state 42): {len(train)} training and {len(test)} test objects. "
        f"Configurations fixed in advance: {', '.join(f'`{m}`' for m in FIXED_METRICS)} with strategy `shared`, "
        f"weighted vote; the worked explanations use k = {K_SHOWN}, and every object also gets a k = "
        f"{', '.join(map(str, K_VALUES))} comparison. The configuration chosen by inner validation on the training "
        f"part of this split is `{overall['metric']}/{overall['strategy']}/k={int(overall['k'])}`, a tie of "
        f"{int(overall['n_tied'])} configurations broken by the fixed order; its retained candidates are "
        f"summarised in the statistics table below. Supporter and opposer identifiers are 0-based row numbers of "
        f"the raw UCI file. Acceptance rule: at least {MIN_SUPPORT} supporters and no opposers.",
        "",
        "## Selected test objects",
        "",
        f"Rules are applied in order to the decisions of `{FIXED_METRICS[0]}/shared/k={K_SHOWN}` (margin and "
        "vote weight of the winning class); remaining ties go to the smaller id, and an object is chosen at most "
        f"once. Where the note says so, the margin and the winner weight are those of `{FIXED_METRICS[1]}`: this is "
        "the case when no object qualifies under the first metric, and always for the last rule, which looks for "
        "retained candidates with opposers. The column \"misclassified by\" counts the fixed configurations "
        "(2 metrics x 4 budgets) that misclassify the object.",
        "",
        "| object id | true class | rule | margin | winner weight | misclassified by | note |",
        "|---:|---:|---|---:|---:|---:|---|",
    ]
    lines += [f"| {c['id']} | {c['true']} | {c['rule_text']} | {c['margin']:.4f} | {c['win_weight']:.4f} | "
              f"{c['n_wrong']} | {c['fallback'] or '-'} |" for c in chosen]
    lines.append("")
    record = []
    for number, choice in enumerate(chosen, start=1):
        query = dataset.X[position[choice["id"]]]
        explained, comparisons = {}, {}
        for metric, model in models.items():
            row = outcomes[(outcomes["id"] == choice["id"]) & (outcomes["metric"] == metric)]
            expected = row.loc[row["k"] == K_SHOWN, "predicted"].iloc[0]
            explained[metric], comparisons[metric] = explain_object(model, query, expected)
        title = f"Object {number}: id {choice['id']} (true class {choice['true']})"
        lines += object_section(title, choice["rule_text"], choice["true"], explained, comparisons)
        record.append(choice | {"explanations": explained, "k_comparison": comparisons})
    lines += ["## How explanations differ between metrics and budgets (whole test part)", "",
              stats_markdown(stats), LIMITS]
    out = dataset_dir(dataset.name)
    (out / "explanations.md").write_text("\n".join(lines), encoding="utf-8")
    payload = {"dataset": dataset.name, "split": 0, "n_train": len(train), "n_test": len(test),
               "metrics": list(FIXED_METRICS), "strategy": "shared", "k": K_SHOWN, "min_support": MIN_SUPPORT,
               "objects": record}
    (out / "explanations.json").write_text(json.dumps(to_jsonable(payload), indent=1) + "\n", encoding="utf-8")


def run_examples(dataset: Dataset, train, test, stats: pd.DataFrame) -> None:
    """explanation_examples.md: two objects under the configuration validated on the training part."""
    validated = pd.read_csv(RESULTS / dataset.name / "lazy_validated.csv")
    overall = validated[(validated["split"] == 0) & (validated["scope"] == "overall")].iloc[0]
    metric, strategy, k = overall["metric"], overall["strategy"], int(overall["k"])
    context = context_for(dataset, train)
    outcomes = query_outcomes(context, dataset.X[test], dataset.ids[test], (metric,), (k,), strategy)
    y_by_id = pd.Series(dataset.y[test], index=dataset.ids[test])
    model = classifier(dataset, train, metric, strategy, k)
    position = {int(i): p for p, i in enumerate(dataset.ids)}
    f1 = classification_scores(y_by_id.loc[outcomes["id"]].to_numpy(), outcomes["predicted"].to_numpy())["f1"]
    lines = [
        f"# {dataset.title}: example explanations",
        "",
        f"Fixed split (split 0): {len(train)} training and {len(test)} test objects, {dataset.X.shape[1]} features. "
        f"Configuration chosen by inner validation on the training part (scope overall of `lazy_validated.csv`): "
        f"`{metric}/{strategy}/k={k}` (validation F1 {overall['val_f1']:.4f}; configurations tied at that value: "
        f"{int(overall['n_tied'])}); its test F1 on this split is {f1:.4f}. Positive class: {dataset.positive_label} "
        f"({dataset.class_names[dataset.positive_label]}).",
        "",
    ]
    for number, choice in enumerate(example_rules(outcomes, y_by_id, dataset.positive_label), start=1):
        query = dataset.X[position[choice["id"]]]
        expected = outcomes.loc[outcomes["id"] == choice["id"], "predicted"].iloc[0]
        explanation, rows = explain_object(model, query, expected)
        true_label = int(y_by_id.loc[choice["id"]])
        title = f"Object {number}: id {choice['id']} (true class {true_label})"
        lines += object_section(title, choice["rule_text"], true_label, {metric: explanation}, {metric: rows})
    lines += ["## Retained candidates over the whole test part (strategy shared)", "", stats_markdown(stats), LIMITS]
    (dataset_dir(dataset.name) / "explanation_examples.md").write_text("\n".join(lines), encoding="utf-8")


def run_fixture() -> None:
    """explanation_query8.md: the README robot example with every candidate retained and the README check."""
    model = LazyTopKClassifier("qw_precision", "shared", len(ROBOTS))
    model.fit(ROBOTS, ROBOT_LABELS, ids=np.arange(1, len(ROBOTS) + 1), feature_names=ROBOT_FEATURES)
    explanation = annotate(model.explain(ROBOT_QUERY), model.context_, MIN_SUPPORT)
    lines = [
        "# README reference fixture: explanation of query 8",
        "",
        "Training robots 1-7 (speed, runtime, payload, depth; class + or -), query 8 = (3, 6, 2, 150). Metric "
        f"`qw_precision`, strategy `shared`, k = {len(ROBOTS)}, so every generated candidate is retained and "
        "shown. Bounds are inclusive.",
        "",
        "## Check against the README table",
        "",
        "| source | expected box | computed box | expected supporters | computed | expected opposers | computed |"
        " match | accepted | closed | closure contains query |",
        "|---:|---|---|---|---|---|---|---|---|---|---|",
    ]
    by_source = {c["source_id"]: c for c in explanation["candidates"]}
    for source, (text, (lo, hi), supporters, opposers) in ROBOT_EXPECTED.items():
        c = by_source[source]
        match = (tuple(c["box"].lo), tuple(c["box"].hi)) == (lo, hi) and c["supporter_ids"] == supporters
        match = match and c["opposer_ids"] == opposers
        computed = " × ".join(f"[{a:g},{b:g}]" for a, b in zip(c["box"].lo, c["box"].hi))
        lines.append(
            f"| {source} | {text} | {computed} | {set(supporters) or '∅'} | {set(c['supporter_ids']) or '∅'} | "
            f"{set(opposers) or '∅'} | {set(c['opposer_ids']) or '∅'} | {'yes' if match else 'NO'} | "
            f"{'yes' if c['accepted'] else 'no'} | {'yes' if c['closed'] else 'no'} | "
            f"{'yes' if c['closure_contains_query'] else 'no'} |"
        )
    lines += [
        "",
        "Source 2 is accepted (2 supporters, no opposer) but not closed: the bounding box of its supporters 2 and 3 "
        "has payload [3, 3] and depth [200, 200] and does not contain the query (payload 2, depth 150), so the "
        "candidate is a premise candidate, not a strict formal hypothesis. Source 7 has one supporter (itself) and "
        "one opposer, robot 1.",
        "",
        "## Full explanation",
        "",
        render_explanation(explanation, title="qw_precision, every candidate retained"),
        "## Decision across budgets",
        "",
        render_k_comparison(compare_k(model, ROBOT_QUERY), "qw_precision"),
    ]
    path = RESULTS / "fixture" / "explanation_query8.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def run_dataset(name: str) -> None:
    """Statistics table and worked explanations of one dataset on the fixed split."""
    dataset = load_dataset(name)
    train, test = fixed_split(dataset.y)
    context = context_for(dataset, train)
    outcomes = query_outcomes(context, dataset.X[test], dataset.ids[test], STATS_METRICS, K_VALUES)
    stats = explanation_stats(name, outcomes, pd.Series(dataset.y[test], index=dataset.ids[test]))
    save_table(stats, dataset_dir(name) / "explanation_stats.csv")
    if name == "banknote":
        run_banknote(dataset, train, test, outcomes, stats)
        candidate_box_example(dataset, train, test)
    else:
        run_examples(dataset, train, test, stats)
    print(f"{name}: {len(test)} test objects explained; {check_against_e03(name, stats)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    args = parser.parse_args()
    run_fixture()
    print("fixture: results/fixture/explanation_query8.md", flush=True)
    for name in args.datasets:
        run_dataset(name)


if __name__ == "__main__":
    main()
