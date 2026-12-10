"""Runtime of lazy top-k classification: coverage backends, scaling, stages and cheaper pipelines.

Everything runs on the fixed split (split 0 of ``src.data.repeated_splits``) of
every dataset. Times are wall-clock milliseconds per query, the best of
``REPEATS`` repetitions of each query (the minimum suppresses noise from other
processes); mean and median are taken over queries. Timings run serially in one
process so that worker processes do not compete for the cores being measured.
Queries with no admissible candidate under ``max_rel_width`` are predicted as the
larger-prior class of the training part and are counted in ``frac_no_candidates``.

1. Backend agreement and speed. The ``naive`` (Python loops), ``numpy``
   (broadcasting) and ``bitset`` (rank-indexed bitsets) coverage backends of
   ``src.candidate_generation`` must return identical ``tp``, ``fp`` and cover
   masks; this is asserted on every timed query and the comparison counts are
   written to ``results/<dataset>/backend_agreement.csv`` (deterministic).
   ``naive`` is timed on a seeded subset of ``N_NAIVE`` test queries, the
   others on all test queries; candidate generation includes the box meets.
   The one-off bitset index build is timed separately.
2. Scaling (banknote). Nested stratified training subsets of ``SCALING_SIZES``
   objects (seeded), ``N_SCALING_QUERIES`` seeded test queries: milliseconds
   per query for numpy and bitset, candidates per query and candidate-object
   pairs, and the log-log slope of time against n. In the measured range the
   bitset time grows roughly linearly because fixed per-candidate costs dominate;
   the word-level work still grows as n squared divided by 64.
3. Stage breakdown (``N_STAGE_QUERIES`` seeded test queries): box meets,
   coverage (bitset and numpy), scoring with all 12 metrics, rank + select +
   vote of qw_precision/shared for every k, one end-to-end
   ``LazyTopKClassifier.predict_one`` and the whole 300-configuration grid of
   ``evaluate_grid`` for one query.
4. Cheaper pipelines with ``LazyTopKClassifier`` (metric ``PIPELINE_METRIC``,
   fixed in advance): (a) shared top-k with coverage of every candidate,
   (b) two_stage (coverage only for the shortlisted ``C * TWO_STAGE_M`` boxes),
   (c) shared top-k under the description-size constraint ``max_rel_width``
   for every width of ``WIDTHS``. The width used as "the" constrained pipeline
   is chosen per k by the pooled inner-fold F1 of the split-0 training part
   (``src.data.inner_folds``; ties go to the narrower width, which is cheaper);
   the other widths are a sensitivity curve. Test F1 of the same runs sits next
   to the timings.

Seeds: query subsets use ``src.config.rng(SEED, SUBSET_KEYS[...], ...)``; the
scaling subsets use ``rng(SEED, SUBSET_KEYS["scaling"])``.

Outputs
-------
* ``results/<dataset>/backend_agreement.csv``  deterministic comparison counts.
* ``results/runtime/backend_timing.csv``       per backend: mean, median ms/query, speed-ups.
* ``results/runtime/scaling.csv``              banknote subsets: ms/query, candidates, pairs, slope.
* ``results/runtime/stage_breakdown.csv``      ms per stage of one query.
* ``results/runtime/pipelines.csv``            per pipeline and k: ms/query, coverage computations, F1,
  inner-validation F1 of each width and the chosen width.
* ``reports/figures/runtime_backends.png``, ``runtime_scaling.png``, ``runtime_stages.png``.

Run: ``.venv/bin/python -m experiments.e04_runtime [--datasets banknote wdbc]``
"""
from __future__ import annotations

import argparse
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.common import RUNTIME, context_for, dataset_dir, save_figure, save_table
from experiments.e03_lazy_grid import GRID, INK, MUTED, PALETTE
from src.candidate_generation import BACKENDS, IntervalContext, admissible_sources, generate_candidates
from src.config import ABSTAIN, K_VALUES, SEED, rng
from src.data import DATASET_NAMES, Dataset, fixed_split, inner_folds, load_dataset
from src.evaluation import classification_scores
from src.lazy_classifier import LazyTopKClassifier, evaluate_grid
from src.ranking_metrics import METRIC_NAMES, score
from src.topk_selection import Ranking

REPEATS = 3  # repetitions per query; the minimum is kept
N_NAIVE = 20  # test queries timed with the slow naive backend
SCALING_SIZES = (120, 240, 480, 960)  # banknote training-subset sizes
N_SCALING_QUERIES = 100
N_STAGE_QUERIES = 50
PIPELINE_METRIC = "qw_precision"  # the README hybrid, fixed in advance
STAGE_CONFIG = ("qw_precision", "shared")
WIDTHS = (0.1, 0.2, 0.3, None)  # max_rel_width candidates; None = unconstrained
SUBSET_KEYS = {"naive": 1, "scaling": 2, "scaling_queries": 3, "stages": 4}
BACKEND_COLOR = dict(zip(BACKENDS, PALETTE))


# ---------------------------------------------------------------------------- helpers


def best_ms(fn, repeats: int = REPEATS) -> float:
    """Minimum wall-clock time of ``fn()`` over ``repeats`` calls, in milliseconds."""
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return 1000.0 * best


def seeded_subset(n: int, size: int, *keys: int) -> np.ndarray:
    """Sorted positions of ``min(size, n)`` of ``n`` items drawn without replacement with ``rng(SEED, *keys)``."""
    return np.sort(rng(SEED, *keys).choice(n, size=min(size, n), replace=False))


def stratified_subset(y: np.ndarray, size: int, *keys: int) -> np.ndarray:
    """Sorted positions of a stratified subset of ``size`` items; subsets of growing size are nested.

    Every class is shuffled once with ``rng(SEED, *keys, class index)`` and its
    first ``round(size * share)`` positions are kept.
    """
    classes = np.unique(y)
    keep = []
    for c, label in enumerate(classes):
        members = np.flatnonzero(y == label)
        order = rng(SEED, *keys, c).permutation(members)
        keep.append(order[: int(round(size * len(members) / len(y)))])
    return np.sort(np.concatenate(keep))


def query_stats(ms: list[float]) -> dict:
    """Mean and median of per-query milliseconds."""
    return {"n_queries": len(ms), "mean_ms": float(np.mean(ms)), "median_ms": float(np.median(ms))}


# ---------------------------------------------------------------------------- 1. backends


def compare_backends(context: IntervalContext, queries: np.ndarray, backends=BACKENDS) -> dict:
    """Counts of candidates and cover cells on which every backend agrees with the first one.

    Raises ``AssertionError`` if any ``tp``, ``fp`` or cover entry differs.
    """
    counts = {"n_queries": len(queries), "n_candidates": 0, "n_cells": 0, "tp_equal": 0, "fp_equal": 0,
              "mask_equal_cells": 0}
    for query in queries:
        sets = [generate_candidates(context, query, backend=b) for b in backends]
        reference = sets[0]
        counts["n_candidates"] += len(reference)
        counts["n_cells"] += reference.mask.size
        tp_eq = np.logical_and.reduce([s.tp == reference.tp for s in sets])
        fp_eq = np.logical_and.reduce([s.fp == reference.fp for s in sets])
        mask_eq = np.logical_and.reduce([s.mask == reference.mask for s in sets])
        assert tp_eq.all() and fp_eq.all() and mask_eq.all(), f"backends {backends} disagree"
        counts["tp_equal"] += int(tp_eq.sum())
        counts["fp_equal"] += int(fp_eq.sum())
        counts["mask_equal_cells"] += int(mask_eq.sum())
    return counts


def backend_agreement(dataset: Dataset, context: IntervalContext, X_test: np.ndarray, naive_idx) -> pd.DataFrame:
    """Deterministic agreement table: all three backends on the naive subset, numpy vs bitset on all queries."""
    rows = [
        {"dataset": dataset.name, "backends": "naive=numpy=bitset", "queries": "naive subset"}
        | compare_backends(context, X_test[naive_idx]),
        {"dataset": dataset.name, "backends": "numpy=bitset", "queries": "all test"}
        | compare_backends(context, X_test, ("numpy", "bitset")),
    ]
    return pd.DataFrame(rows)


def index_build_ms(dataset: Dataset, train: np.ndarray) -> float:
    """One-off bitset index build: the first bitset coverage call on a fresh context (best of REPEATS)."""
    def build():
        context = context_for(dataset, train)
        point = context.X[:1]
        context.coverage(point, point, context.y_idx[:1], "bitset")
    return best_ms(build)


def backend_timing(dataset: Dataset, train, context: IntervalContext, X_test: np.ndarray, naive_idx) -> pd.DataFrame:
    """Per backend: ms per query for candidate generation with coverage, and speed-ups."""
    context.coverage(context.X[:1], context.X[:1], context.y_idx[:1], "bitset")  # build the index outside timing
    rows = []
    for backend in BACKENDS:
        queries = X_test[naive_idx] if backend == "naive" else X_test
        ms = [best_ms(lambda q=q: generate_candidates(context, q, backend=backend)) for q in queries]
        rows.append({"dataset": dataset.name, "backend": backend, **query_stats(ms)})
    table = pd.DataFrame(rows).set_index("backend")
    # speed-ups on the naive subset compare like with like; numpy and bitset share all test queries
    naive_subset = {b: np.mean([best_ms(lambda q=q: generate_candidates(context, q, backend=b))
                                for q in X_test[naive_idx]]) for b in ("numpy", "bitset")}
    table["speedup_vs_naive_same_queries"] = [1.0, table.loc["naive", "mean_ms"] / naive_subset["numpy"],
                                              table.loc["naive", "mean_ms"] / naive_subset["bitset"]]
    table["speedup_vs_numpy"] = table.loc["numpy", "mean_ms"] / table["mean_ms"]
    table.loc[["naive"], "speedup_vs_numpy"] = np.nan  # different query set
    table["index_build_ms"] = [np.nan, np.nan, index_build_ms(dataset, train)]
    table["n_train"] = context.n
    table["mean_candidates"] = float(np.mean([len(admissible_sources(context, q)) for q in X_test]))
    return table.reset_index()


# ---------------------------------------------------------------------------- 2. scaling


def scaling(dataset: Dataset, train, test) -> pd.DataFrame:
    """ms per query of numpy and bitset on nested stratified training subsets, with candidate counts."""
    queries = dataset.X[test[seeded_subset(len(test), N_SCALING_QUERIES, SUBSET_KEYS["scaling_queries"])]]
    rows = []
    for size in SCALING_SIZES:
        part = train[stratified_subset(dataset.y[train], size, SUBSET_KEYS["scaling"])]
        context = context_for(dataset, part)
        context.coverage(context.X[:1], context.X[:1], context.y_idx[:1], "bitset")  # index outside timing
        n_candidates = float(np.mean([len(admissible_sources(context, q)) for q in queries]))
        for backend in ("numpy", "bitset"):
            ms = [best_ms(lambda q=q: generate_candidates(context, q, backend=backend)) for q in queries]
            rows.append({"dataset": dataset.name, "n_train": context.n, "backend": backend, **query_stats(ms),
                         "mean_candidates": n_candidates, "candidate_object_pairs": n_candidates * context.n})
        print(f"{dataset.name} scaling n={context.n}: {n_candidates:.0f} candidates", flush=True)
    table = pd.DataFrame(rows)
    for backend, group in table.groupby("backend"):
        slope = np.polyfit(np.log(group["n_train"]), np.log(group["mean_ms"]), 1)[0]
        table.loc[group.index, "loglog_slope_ms_vs_n"] = slope
    return table


# ---------------------------------------------------------------------------- 3. stages


def stage_times(context: IntervalContext, query: np.ndarray, classifier: LazyTopKClassifier) -> dict:
    """Milliseconds of every stage of one query (best of REPEATS each)."""
    def boxes():
        pool = admissible_sources(context, query)
        points = context.X[pool]
        return np.minimum(points, query), np.maximum(points, query), context.y_idx[pool]

    lo, hi, label_idx = boxes()
    times = {
        "boxes (meets)": best_ms(boxes),
        "coverage bitset": best_ms(lambda: context.coverage(lo, hi, label_idx, "bitset")),
        "coverage numpy": best_ms(lambda: context.coverage(lo, hi, label_idx, "numpy")),
    }
    fresh = [generate_candidates(context, query) for _ in range(REPEATS)]  # cached properties start empty
    durations = []
    for cs in fresh:
        start = time.perf_counter()
        for metric in METRIC_NAMES:
            score(cs, metric)
        durations.append(time.perf_counter() - start)
    times["score 12 metrics"] = 1000.0 * min(durations)
    cs = fresh[0]
    scores = score(cs, STAGE_CONFIG[0])
    for k in K_VALUES:
        times[f"rank+select+vote k={k}"] = best_ms(lambda k=k: Ranking(cs, scores).decide(STAGE_CONFIG[1], k))
    times["predict_one end to end (k=5)"] = best_ms(lambda: classifier.predict_one(query))
    times["300-configuration grid"] = best_ms(lambda: evaluate_grid(context, query[None, :]))
    return times


def stage_breakdown(dataset: Dataset, train, test, context: IntervalContext) -> pd.DataFrame:
    """Mean and median ms of every stage over ``N_STAGE_QUERIES`` seeded test queries."""
    classifier = LazyTopKClassifier(*STAGE_CONFIG, 5).fit(dataset.X[train], dataset.y[train], ids=dataset.ids[train])
    queries = dataset.X[test[seeded_subset(len(test), N_STAGE_QUERIES, SUBSET_KEYS["stages"])]]
    per_query = pd.DataFrame([stage_times(context, q, classifier) for q in queries])
    return pd.DataFrame([{"dataset": dataset.name, "stage": stage, **query_stats(per_query[stage].tolist())}
                         for stage in per_query.columns])


# ---------------------------------------------------------------------------- 4. pipelines


def width_label(width: float | None) -> str:
    return "none" if width is None else f"{width:g}"


def validate_widths(dataset: Dataset, train) -> pd.DataFrame:
    """Pooled inner-fold F1 of PIPELINE_METRIC/shared for every (width, k), training part only."""
    y_train = dataset.y[train]
    rows = []
    for width in WIDTHS:
        pooled = {k: np.full(len(y_train), ABSTAIN, dtype=y_train.dtype) for k in K_VALUES}
        for fit, val in inner_folds(y_train):
            result = evaluate_grid(context_for(dataset, train[fit]), dataset.X[train[val]],
                                   metrics=(PIPELINE_METRIC,), strategies=("shared",), max_rel_width=width)
            for k in K_VALUES:
                pooled[k][val] = result.labels[(PIPELINE_METRIC, "shared", k)]
        rows += [{"max_rel_width": width_label(width), "k": k,
                  "inner_val_f1": classification_scores(y_train, pooled[k])["f1"]} for k in K_VALUES]
    table = pd.DataFrame(rows)
    order = {width_label(w): i for i, w in enumerate(WIDTHS)}  # narrower first wins ties
    table["inner_selected"] = False
    for k, group in table.groupby("k"):
        ranked = group.assign(_w=group["max_rel_width"].map(order))
        best = ranked.sort_values(["inner_val_f1", "_w"], ascending=[False, True], kind="mergesort").index[0]
        table.loc[best, "inner_selected"] = True
    return table


def time_pipeline(classifier: LazyTopKClassifier, X_test: np.ndarray, y_test: np.ndarray) -> dict:
    """ms per query of ``predict_one``, mean coverage computations per query, and test scores."""
    ms = [best_ms(lambda q=q: classifier.predict_one(q)) for q in X_test]
    n_cover = [len(classifier.candidates(q)) for q in X_test]
    scores = classification_scores(y_test, classifier.predict(X_test))
    return {**query_stats(ms), "mean_coverage_computed": float(np.mean(n_cover)),
            "frac_no_candidates": float(np.mean(np.equal(n_cover, 0))), "test_f1": scores["f1"],
            "test_abstention_rate": scores["abstention_rate"]}


def pipelines(dataset: Dataset, train, test) -> pd.DataFrame:
    """Shared full coverage, two_stage, and width-constrained shared top-k, for every k."""
    X_train, y_train, X_test, y_test = dataset.X[train], dataset.y[train], dataset.X[test], dataset.y[test]
    widths = validate_widths(dataset, train)
    rows = []
    for k in K_VALUES:
        specs = [("(a) shared full coverage", "shared", None), ("(b) two_stage shortlist", "two_stage", None)]
        specs += [(f"(c) shared max_rel_width {width_label(w)}", "shared", w) for w in WIDTHS if w is not None]
        for name, strategy, width in specs:
            classifier = LazyTopKClassifier(PIPELINE_METRIC, strategy, k, max_rel_width=width)
            classifier.fit(X_train, y_train, ids=dataset.ids[train])
            row = {"dataset": dataset.name, "pipeline": name, "strategy": strategy, "k": k,
                   "max_rel_width": width_label(width)}
            rows.append(row | time_pipeline(classifier, X_test, y_test))
    table = pd.DataFrame(rows)
    table = table.merge(widths, on=["max_rel_width", "k"], how="left")
    table.loc[table["strategy"] == "two_stage", ["inner_val_f1", "inner_selected"]] = [np.nan, False]
    print(f"{dataset.name} pipelines done", flush=True)
    return table


# ---------------------------------------------------------------------------- figures


def style(ax, xlabel: str, ylabel: str, title: str) -> None:
    """Recessive grid, no top/right spines, labelled axes."""
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure_backends(timing: pd.DataFrame) -> None:
    """Mean ms per query of each backend and dataset (log x), speed-up of bitset over numpy written next to it."""
    names = list(dict.fromkeys(timing["dataset"]))
    fig, ax = plt.subplots(figsize=(6.4, 0.9 + 0.9 * len(names)))
    offsets = dict(zip(BACKENDS, (0.25, 0.0, -0.25)))
    for row in timing.itertuples():
        y = len(names) - 1 - names.index(row.dataset) + offsets[row.backend]
        ax.barh(y, row.mean_ms, height=0.22, color=BACKEND_COLOR[row.backend], label=row.backend)
        note = f"{row.mean_ms:.2f} ms"
        if row.backend == "bitset":
            note += f"  ({row.speedup_vs_numpy:.1f}x numpy, {row.speedup_vs_naive_same_queries:.0f}x naive)"
        ax.text(row.mean_ms * 1.1, y, note, va="center", fontsize=7, color=INK)
    ax.set_xscale("log")
    ax.set_yticks(range(len(names)), names[::-1])
    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(unique.values(), unique.keys(), frameon=False, fontsize=8, loc="lower right")
    ax.set_xlim(right=timing["mean_ms"].max() * 30)
    style(ax, "candidate generation + coverage, mean ms per query (log scale)", "",
          f"Coverage backends, fixed split (naive: {N_NAIVE} seeded queries; others: all test queries)")
    ax.grid(axis="y", visible=False)
    save_figure(fig, "runtime_backends")


def figure_scaling(table: pd.DataFrame) -> None:
    """Left: ms per query against training size (log-log); right: candidate-object pairs against size."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for backend, group in table.groupby("backend", sort=False):
        left.plot(group["n_train"], group["mean_ms"], marker="o", color=BACKEND_COLOR[backend], linewidth=2)
        last = group.iloc[-1]
        left.annotate(f"{backend} (slope {last['loglog_slope_ms_vs_n']:.2f})", (last["n_train"], last["mean_ms"]),
                      xytext=(6, 0), textcoords="offset points", va="center", fontsize=8, color=INK)
    first = table.drop_duplicates("n_train")
    right.plot(first["n_train"], first["candidate_object_pairs"], marker="o", color=MUTED, linewidth=2)
    reference = first["candidate_object_pairs"].iloc[0] * (first["n_train"] / first["n_train"].iloc[0]) ** 2
    right.plot(first["n_train"], reference, linestyle=":", color=INK, linewidth=1, label="n² reference")
    right.legend(frameon=False, fontsize=8)
    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(SCALING_SIZES, [str(s) for s in SCALING_SIZES])
        ax.minorticks_off()
    left.set_xlim(right=SCALING_SIZES[-1] * 3)
    style(left, "training objects n (log)", "mean ms per query (log)", "Banknote: generation + coverage time")
    style(right, "training objects n (log)", "candidates x objects per query (log)",
          "Coverage work grows as n²")
    fig.tight_layout()
    save_figure(fig, "runtime_scaling")


def figure_stages(stages: pd.DataFrame) -> None:
    """Small multiples, one panel per dataset: mean ms of every stage (log x)."""
    names = list(dict.fromkeys(stages["dataset"]))
    fig, axes = plt.subplots(1, len(names), figsize=(4.0 * len(names), 3.8), sharey=True, squeeze=False)
    for ax, name in zip(axes[0], names):
        part = stages[stages["dataset"] == name].reset_index(drop=True)
        y = np.arange(len(part))[::-1]
        colors = [PALETTE[0] if s.startswith("rank") else MUTED for s in part["stage"]]
        ax.barh(y, part["mean_ms"], color=colors, height=0.6)
        for yy, value in zip(y, part["mean_ms"]):
            ax.text(value * 1.15, yy, f"{value:.3g}", va="center", fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.set_xlim(right=part["mean_ms"].max() * 20)
        ax.set_yticks(y, part["stage"], fontsize=8)
        style(ax, "mean ms per query (log)", "", name)
        ax.grid(axis="y", visible=False)
    fig.suptitle(f"Where the time of one query goes ({N_STAGE_QUERIES} seeded test queries, fixed split; "
                 "blue = rank+select+vote for each k)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    save_figure(fig, "runtime_stages")


# ---------------------------------------------------------------------------- driver


def run_dataset(name: str) -> dict:
    """All measurements of one dataset on its fixed split."""
    dataset = load_dataset(name)
    train, test = fixed_split(dataset.y)
    context = context_for(dataset, train)
    X_test = dataset.X[test]
    naive_idx = seeded_subset(len(test), N_NAIVE, SUBSET_KEYS["naive"])
    agreement = backend_agreement(dataset, context, X_test, naive_idx)
    save_table(agreement, dataset_dir(name) / "backend_agreement.csv")
    timing = backend_timing(dataset, train, context, X_test, naive_idx)
    print(f"{name} backends: " + ", ".join(f"{r.backend} {r.mean_ms:.2f} ms" for r in timing.itertuples()),
          flush=True)
    out = {"timing": timing, "stages": stage_breakdown(dataset, train, test, context),
           "pipelines": pipelines(dataset, train, test)}
    if name == "banknote":
        out["scaling"] = scaling(dataset, train, test)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    args = parser.parse_args()
    parts = [run_dataset(name) for name in args.datasets]
    tables = {key: pd.concat([p[key] for p in parts if key in p], ignore_index=True)
              for key in ("timing", "stages", "pipelines", "scaling") if any(key in p for p in parts)}
    save_table(tables["timing"], RUNTIME / "backend_timing.csv")
    save_table(tables["stages"], RUNTIME / "stage_breakdown.csv")
    save_table(tables["pipelines"], RUNTIME / "pipelines.csv")
    figure_backends(tables["timing"])
    figure_stages(tables["stages"])
    if "scaling" in tables:
        save_table(tables["scaling"], RUNTIME / "scaling.csv")
        figure_scaling(tables["scaling"])


if __name__ == "__main__":
    main()
