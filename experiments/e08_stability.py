"""Ranking stability across data splits and stability of the retained top-k candidates under resampling.

Two different stabilities are measured and kept apart.

A. Stability of the ranking of configurations across the outer splits (no new model runs;
   reads ``results/<dataset>/lazy_grid_splits.csv``, ``lazy_validation_splits.csv`` and
   ``lazy_validated.csv`` written by ``experiments.e03_lazy_grid``).

   * Within every split the items of one family are ranked by test F1 (rank 1 = best, ties
     get the average rank). Families: the 12 metrics for the shared strategy at each k;
     the 5 selectable strategies for each (metric, k); the 4 budgets k for each
     (metric, strategy). Over the splits we report Kendall's W with the tie correction
     ``W = 12 S / (m^2 (n^3 - n) - m sum_t (t^3 - t))`` (m splits, n items, t = sizes of tied
     groups inside a split), its chi-square p-value ``chi2_p`` (``m (n - 1) W``, n - 1 df), the
     mean Kendall tau-b over pairs of splits (pairs where one split has all items tied are
     undefined and skipped), and the share of tied item pairs inside a split.
   * W and tau are descriptive. ``chi2_p`` assumes independent raters; the 10 repeated
     hold-out splits share most of their training and test objects, so they are not
     independent and ``chi2_p`` is too small (anti-conservative). It is kept for reference
     only and is not used as a significance test.
   * Agreement of validation and test, per split: Spearman correlation between the inner
     validation F1 and the test F1 over the selectable configurations (scope ``overall``:
     5 strategies x 12 metrics x 4 k = 240; scope ``shared``: 12 metrics x 4 k = 48), and the
     regret ``best test F1 - test F1 of the validated choice``. The choice is read from
     ``lazy_validated.csv`` (scope ``overall`` and ``per_strategy/shared``); ``within_tol``
     flags a regret of at most ``REGRET_TOL`` (fixed before looking at the numbers).
     Because many configurations tie at the best validation F1, ``tied_mean_test_f1`` is
     the mean test F1 of all of them, i.e. the expected outcome of a random tie-break.

B. Stability of the retained candidates (new runs, fixed split 0 only).
   ``N_QUERIES`` test objects are sampled with ``rng(SEED, 8, 0)``; ``N_RESAMPLES``
   stratified subsamples of ``SUBSAMPLE`` of the training part are drawn without
   replacement, subsample ``b`` with ``random_state = rng(SEED, 8, 1, b)``. For every
   metric in ``B_METRICS``, the shared strategy and every k in ``K_VALUES`` we record the
   source ids of the retained candidates and the predicted label of every sampled object.
   Candidate generation deduplicates identical (description, class) sources and keeps
   the smallest id present in the subsample, so every source id is first mapped to the
   smallest id of its duplicate group in the full training part.

   Per (metric, k), over all objects and all pairs of resamples (a, b) with retained
   source sets R_a, R_b and available source sets S_a, S_b (canonical ids in the subsample):
   * ``jaccard``: |R_a & R_b| / |R_a | R_b|;
   * ``jaccard_corrected``: |R_a & R_b| / |(R_a & S_b) | (R_b & S_a)|. A source can only be
     retained by both resamples if both contain it, so sources missing from the other
     subsample are removed from the denominator. Undefined (skipped) when that set is empty;
     ``jaccard_corrected_defined`` is the share of pairs where it is defined;
     Raw and corrected values are always reported side by side; neither is corrected for chance;
   * ``stable_prediction_share``: objects whose prediction is identical in all resamples;
   * ``flip_rate``: mean over objects of the share of resample pairs with different labels;
   * ``f1_mean``, ``f1_std``: test F1 on the sampled objects over the resamples (context only);
   * ``distinct_sources``: mean number of distinct retained sources per object over all resamples.

   Chance reference. Rows with metric ``random`` repeat the same statistics for the ``random``
   strategy (k candidates drawn uniformly from all candidates of the query, ``random_draw``) on
   the same objects, subsamples and k. Draw ``d`` of object ``q`` on subsample ``b`` uses
   ``rng(SEED, 8, 2, b, q, k, d)``, so the two subsamples of a pair draw independently; the
   statistics of ``N_DRAWS`` draws are averaged (``n_draws``). Its label is a count vote of the
   drawn candidates. ``jaccard_excess`` and ``jaccard_corrected_excess`` are the metric value minus
   the ``random`` value at the same k (0 for the random rows). Random candidates come from the
   whole training subsample, so this reference is close to zero; the more demanding, label-free
   reference is ``locality`` itself, whose retained sets are the k nearest sources of the query
   (no class information is used), so a label-aware metric that stays below ``locality`` keeps
   less reproducible candidates than plain nearest neighbours.

Outputs
-------
* ``results/<dataset>/stability_config_ranks.csv``  A: one row per family and fixed setting.
* ``results/<dataset>/stability_summary.csv``       A: validation/test agreement per split and mean.
* ``results/<dataset>/stability_topk.csv``          B: one row per (metric, k), metrics plus ``random``.
* ``reports/figures/stability_metric_ranking.png``  A: Kendall's W of the metric ordering vs k.
* ``reports/figures/stability_jaccard.png``         B: raw (top row) and corrected (bottom row) Jaccard
  overlap vs k, one panel per dataset, the random reference dashed.

Run: ``python -m experiments.e08_stability [--datasets banknote wdbc]``
"""
from __future__ import annotations

import argparse
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2, kendalltau, rankdata, spearmanr
from sklearn.model_selection import train_test_split

from experiments.common import context_for, dataset_dir, n_jobs, save_figure, save_table
from src.config import K_VALUES, SEED, rng
from src.data import DATASET_NAMES, Dataset, fixed_split, load_dataset
from src.candidate_generation import generate_candidates
from src.evaluation import classification_scores
from src.ranking_metrics import METRIC_NAMES, score
from src.topk_selection import STRATEGIES, Ranking, random_draw

SELECTABLE = tuple(s for s in STRATEGIES if s not in ("random", "all"))  # as in e03
CONFIG = ["metric", "strategy", "k"]
REGRET_TOL = 0.01  # "small F1 distance" between the validated and the best test configuration
TIE_ATOL = 1e-12  # F1 values closer than this are tied
EXPERIMENT_KEY = 8  # first rng key of this script, keeps its streams apart from other experiments
N_QUERIES = 100
N_RESAMPLES = 20
SUBSAMPLE = 0.8
B_METRICS = ("locality", "qw_precision", "wilson", "wracc", "graded_hypothesis")
RANDOM = "random"  # chance reference of part B
N_DRAWS = 5  # random draws per (subsample, object, k), averaged


# ---------------------------------------------------------------------------- A: concordance


def descending_ranks(scores: np.ndarray) -> np.ndarray:
    """Rank the items of every row, 1 = highest score, ties get the average rank (rows = splits)."""
    rounded = np.round(scores, 12)  # values equal up to float noise are ties
    return np.vstack([rankdata(-row, method="average") for row in rounded])


def kendall_w(scores: np.ndarray) -> tuple[float, float]:
    """Kendall's W with tie correction and its chi-square p-value; rows are raters (splits), columns items.

    Returns ``(nan, nan)`` when every split ties all items (W undefined).
    """
    m, n = scores.shape
    ranks = descending_ranks(scores)
    totals = ranks.sum(axis=0)
    s = float(((totals - totals.mean()) ** 2).sum())
    ties = sum(float((c**3 - c).sum()) for c in (np.unique(row, return_counts=True)[1] for row in ranks))
    denominator = m**2 * (n**3 - n) - m * ties
    if denominator <= 0:
        return np.nan, np.nan
    w = 12.0 * s / denominator
    return w, float(chi2.sf(m * (n - 1) * w, n - 1))


def mean_pairwise_tau(scores: np.ndarray) -> tuple[float, int]:
    """Mean Kendall tau-b between all pairs of rows, over the pairs where it is defined, and their count."""
    taus = []
    for a, b in combinations(range(len(scores)), 2):
        x, y = np.round(scores[a], 12), np.round(scores[b], 12)
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            taus.append(kendalltau(x, y).statistic)
    return (float(np.mean(taus)) if taus else np.nan), len(taus)


def tied_pair_share(scores: np.ndarray) -> float:
    """Share of item pairs with equal F1 inside a split, averaged over splits."""
    i, j = np.triu_indices(scores.shape[1], k=1)
    return float(np.isclose(scores[:, i], scores[:, j], rtol=0.0, atol=TIE_ATOL).mean())


def concordance_row(table: pd.DataFrame, item: str) -> dict:
    """Concordance statistics of the items ``table[item]`` over the splits (values: column ``f1``)."""
    wide = table.pivot(index="split", columns=item, values="f1")
    scores = wide.to_numpy(dtype=float)
    w, p = kendall_w(scores)
    tau, n_pairs = mean_pairwise_tau(scores)
    mean_rank = pd.Series(descending_ranks(scores).mean(axis=0), index=wide.columns)
    best = np.isclose(scores, scores.max(axis=1, keepdims=True), rtol=0.0, atol=TIE_ATOL)
    order = mean_rank.sort_values(kind="mergesort")
    top = order.index[0]
    return {
        "n_items": scores.shape[1],
        "n_splits": scores.shape[0],
        "kendall_w": w,
        "chi2_p": p,
        "mean_tau": tau,
        "n_tau_pairs": n_pairs,
        "tied_pair_share": tied_pair_share(scores),
        "f1_range_mean": float(np.ptp(scores, axis=1).mean()),
        "top_item": str(top),
        "top_item_best_share": float(best[:, list(wide.columns).index(top)].mean()),
        "consensus_order": " > ".join(f"{name}({rank:.2f})" for name, rank in order.items()),
    }


def config_ranks(grid: pd.DataFrame) -> pd.DataFrame:
    """Concordance over splits of the ordering of metrics, strategies and budgets k."""
    grid = grid[grid["strategy"].isin(SELECTABLE)]
    rows = []
    shared = grid[grid["strategy"] == "shared"]
    for k in K_VALUES:
        part = shared[shared["k"] == k]
        rows.append({"family": "metric", "fixed": f"shared/k={k}"} | concordance_row(part, "metric"))
    for metric in METRIC_NAMES:
        for k in K_VALUES:
            part = grid[(grid["metric"] == metric) & (grid["k"] == k)]
            rows.append({"family": "strategy", "fixed": f"{metric}/k={k}"} | concordance_row(part, "strategy"))
    for metric in METRIC_NAMES:
        for strategy in SELECTABLE:
            part = grid[(grid["metric"] == metric) & (grid["strategy"] == strategy)]
            rows.append({"family": "k", "fixed": f"{metric}/{strategy}"} | concordance_row(part, "k"))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- A: validation vs test


def agreement_row(configs: pd.DataFrame, choice: pd.Series) -> dict:
    """Validation/test agreement of one split; ``configs`` has val_f1 and f1 (test) per configuration."""
    val, test = configs["val_f1"].to_numpy(), configs["f1"].to_numpy()
    rho = spearmanr(val, test).statistic if np.ptp(val) > 0 and np.ptp(test) > 0 else np.nan
    key = (choice["metric"], choice["strategy"], int(choice["k"]))
    chosen = configs.set_index(CONFIG).loc[key]
    tied = np.isclose(val, val.max(), rtol=0.0, atol=TIE_ATOL)
    best = test.max()
    regret = best - float(chosen["f1"])
    return {
        "n_configs": len(configs),
        "spearman": float(rho),
        "chosen": f"{key[0]}/{key[1]}/k={key[2]}",
        "val_f1": float(chosen["val_f1"]),
        "n_tied": int(tied.sum()),
        "chosen_test_f1": float(chosen["f1"]),
        "best_test_f1": float(best),
        "n_best_test": int(np.isclose(test, best, rtol=0.0, atol=TIE_ATOL).sum()),
        "regret": regret,
        "within_tol": bool(regret <= REGRET_TOL + TIE_ATOL),
        "tied_mean_test_f1": float(test[tied].mean()),
        "tied_regret": float(max(best - test[tied].mean(), 0.0)),  # clip float noise: a mean never exceeds the max
    }


def validation_agreement(grid: pd.DataFrame, validation: pd.DataFrame, validated: pd.DataFrame) -> pd.DataFrame:
    """Per split and scope (overall, shared) the agreement rows, followed by one mean row per scope."""
    merged = validation.merge(grid[["split", *CONFIG, "f1"]], on=["split", *CONFIG], validate="one_to_one")
    merged = merged[merged["strategy"].isin(SELECTABLE)]
    scopes = {"overall": ("overall", "-"), "shared": ("per_strategy", "shared")}
    rows = []
    for scope, (name, value) in scopes.items():
        choices = validated[(validated["scope"] == name) & (validated["scope_value"] == value)].set_index("split")
        part = merged if scope == "overall" else merged[merged["strategy"] == "shared"]
        scope_rows = [
            {"scope": scope, "split": str(split)} | agreement_row(configs, choices.loc[split])
            for split, configs in part.groupby("split", sort=True)
        ]
        table = pd.DataFrame(scope_rows)
        mean = {c: table[c].mean() for c in table.columns if c not in ("scope", "split", "chosen")}
        mean["chosen"] = f"{table['chosen'].nunique()} distinct"
        rows += scope_rows + [{"scope": scope, "split": "mean"} | mean]
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- B: resampling


def canonical_ids(X: np.ndarray, y: np.ndarray, ids: np.ndarray) -> dict:
    """Map every id to the smallest id of the rows with the same description and class."""
    _, group = np.unique(np.column_stack([X, y.astype(float)]), axis=0, return_inverse=True)
    smallest = pd.Series(ids).groupby(group.ravel()).transform("min").to_numpy()
    return dict(zip(ids.tolist(), smallest.tolist()))


def sample_queries(test: np.ndarray) -> np.ndarray:
    """Seeded sample of ``N_QUERIES`` test positions (all of them if the test part is smaller), sorted."""
    size = min(N_QUERIES, len(test))
    return np.sort(rng(SEED, EXPERIMENT_KEY, 0).choice(test, size=size, replace=False))


def subsample(y_train: np.ndarray, b: int) -> np.ndarray:
    """Positions of the stratified ``SUBSAMPLE`` subsample ``b`` of a training part, without replacement."""
    seed = int(rng(SEED, EXPERIMENT_KEY, 1, b).integers(2**31))
    keep, _ = train_test_split(np.arange(len(y_train)), train_size=SUBSAMPLE, stratify=y_train, random_state=seed)
    return np.sort(keep)


def draw_generator(b: int, q: int, k: int, d: int) -> np.random.Generator:
    """Random stream of draw ``d`` for object ``q`` and budget ``k`` on subsample ``b`` (independent across b)."""
    return rng(SEED, EXPERIMENT_KEY, 2, b, q, k, d)


def run_resample(dataset: Dataset, train: np.ndarray, queries: np.ndarray, b: int, canon: dict) -> dict:
    """Retained canonical source ids and labels for the queries on subsample ``b``.

    Keys are ``(metric, k)`` for the ranking metrics and ``(RANDOM, k, d)`` for the random draws.
    """
    part = train[subsample(dataset.y[train], b)]
    context = context_for(dataset, part)
    keys = [(m, k) for m in B_METRICS for k in K_VALUES] + [(RANDOM, k, d) for k in K_VALUES for d in range(N_DRAWS)]
    retained = {key: [] for key in keys}
    labels = {key: [] for key in keys}
    for q, query in enumerate(dataset.X[queries]):
        cs = generate_candidates(context, query)
        sources = np.array([canon[i] for i in cs.source_ids.tolist()])
        rankings = {metric: Ranking(cs, score(cs, metric)) for metric in B_METRICS}
        for metric, ranking in rankings.items():
            for k in K_VALUES:
                kept, _, vote = ranking.decide("shared", k)
                retained[(metric, k)].append(frozenset(sources[kept].tolist()))
                labels[(metric, k)].append(context.classes[vote.label_idx].item())
        nearest = rankings["locality"]  # label-free order; with a count vote it only breaks label ties
        for k in K_VALUES:
            for d in range(N_DRAWS):
                draw = random_draw(nearest.pool, k, draw_generator(b, q, k, d))
                kept, _, vote = nearest.decide(RANDOM, k, draw=draw, mode="count")
                retained[(RANDOM, k, d)].append(frozenset(sources[kept].tolist()))
                labels[(RANDOM, k, d)].append(context.classes[vote.label_idx].item())
    available = frozenset(canon[i] for i in dataset.ids[part].tolist())
    return {"b": b, "available": available, "retained": retained, "labels": labels}


def overlap(ra: frozenset, rb: frozenset, sa: frozenset, sb: frozenset) -> tuple[float, float]:
    """Raw and availability-corrected Jaccard overlap of two retained sets (nan where undefined)."""
    common = len(ra & rb)
    union = len(ra | rb)
    reachable = len((ra & sb) | (rb & sa))
    return (common / union if union else np.nan), (common / reachable if reachable else np.nan)


def flip_rate(labels: np.ndarray) -> np.ndarray:
    """Per object (column) the share of resample pairs (rows) with different labels."""
    i, j = np.triu_indices(len(labels), k=1)
    return (labels[i] != labels[j]).mean(axis=0)


def topk_row(resamples: list[dict], key: tuple, y_true: np.ndarray) -> dict:
    """Stability statistics of one key ``(metric, k)`` or ``(RANDOM, k, d)`` over all resamples."""
    raw, corrected = [], []
    for a, b in combinations(resamples, 2):
        for ra, rb in zip(a["retained"][key], b["retained"][key]):
            r, c = overlap(ra, rb, a["available"], b["available"])
            raw.append(r)
            corrected.append(c)
    raw, corrected = np.array(raw), np.array(corrected)
    labels = np.array([r["labels"][key] for r in resamples])
    f1 = [classification_scores(y_true, row)["f1"] for row in labels]
    sets = [[r["retained"][key][q] for r in resamples] for q in range(labels.shape[1])]
    return {
        "metric": key[0],
        "k": key[1],
        "n_objects": labels.shape[1],
        "n_resamples": len(resamples),
        "n_draws": 1,
        "mean_retained": float(np.mean([len(s) for r in resamples for s in r["retained"][key]])),
        "distinct_sources": float(np.mean([len(frozenset().union(*q)) for q in sets])),
        "jaccard": float(np.nanmean(raw)),
        "jaccard_defined": float(np.isfinite(raw).mean()),
        "jaccard_corrected": float(np.nanmean(corrected)),
        "jaccard_corrected_defined": float(np.isfinite(corrected).mean()),
        "stable_prediction_share": float((labels == labels[0]).all(axis=0).mean()),
        "flip_rate": float(flip_rate(labels).mean()),
        "f1_mean": float(np.mean(f1)),
        "f1_std": float(np.std(f1, ddof=1)),
    }


def random_row(resamples: list[dict], k: int, y_true: np.ndarray) -> dict:
    """Statistics of the random strategy at budget ``k``, averaged over the ``N_DRAWS`` draws."""
    draws = pd.DataFrame([topk_row(resamples, (RANDOM, k, d), y_true) for d in range(N_DRAWS)])
    return {"metric": RANDOM, "k": k} | draws.drop(columns=["metric", "k"]).mean().to_dict() | {"n_draws": N_DRAWS}


def add_excess(table: pd.DataFrame) -> pd.DataFrame:
    """Append ``jaccard_excess`` and ``jaccard_corrected_excess``: value minus the random value at the same k."""
    chance = table[table["metric"] == RANDOM].set_index("k")
    table = table.copy()
    for column in ("jaccard", "jaccard_corrected"):
        table[f"{column}_excess"] = table[column] - table["k"].map(chance[column])
    return table


def topk_stability(dataset: Dataset, jobs: int) -> pd.DataFrame:
    """Part B for one dataset on the fixed split."""
    train, test = fixed_split(dataset.y)
    queries = sample_queries(test)
    canon = canonical_ids(dataset.X[train], dataset.y[train], dataset.ids[train])
    tasks = (delayed(run_resample)(dataset, train, queries, b, canon) for b in range(N_RESAMPLES))
    resamples = sorted(Parallel(n_jobs=jobs)(tasks), key=lambda r: r["b"])
    y_true = dataset.y[queries]
    rows = [topk_row(resamples, (m, k), y_true) for m in B_METRICS for k in K_VALUES]
    rows += [random_row(resamples, k, y_true) for k in K_VALUES]
    table = pd.DataFrame(rows)
    for column in ("k", "n_objects", "n_resamples", "n_draws"):
        table[column] = table[column].astype(int)
    return add_excess(table)


# ---------------------------------------------------------------------------- figures

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")  # dataviz reference slots 1-5 (light)
MARKERS = ("o", "s", "^", "D", "v")  # secondary encoding: identity never by colour alone
INK, MUTED, GRID = "#191919", "#666666", "#eeeeee"


def style_axis(ax, ylabel: str, title: str) -> None:
    """k ticks at K_VALUES, recessive grid, labelled axes, no top/right spines."""
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("retained-candidate budget k")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def figure_ranking(ranks: dict) -> None:
    """Kendall's W of the metric ordering (shared strategy) vs k, one line per dataset, labelled at the end."""
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for (name, table), color, marker in zip(ranks.items(), PALETTE, MARKERS):
        rows = table[table["family"] == "metric"]
        k = [int(f.split("=")[1]) for f in rows["fixed"]]
        ax.plot(k, rows["kendall_w"], color=color, marker=marker, linewidth=2, markersize=7, label=name)
    style_axis(ax, "Kendall's W over 10 splits", "Agreement of the 12-metric test-F1 ordering across splits (shared)")
    ax.text(0.0, -0.25, "W = 1: identical ordering in every split; W = 0: no agreement (tie-corrected)",
            transform=ax.transAxes, fontsize=8, color=MUTED)  # fmt: skip
    ax.legend(frameon=False, fontsize=9, loc="lower right", title="dataset", title_fontsize=9)
    save_figure(fig, "stability_metric_ranking")


def figure_jaccard(topk: dict) -> None:
    """Raw (top row) and corrected (bottom row) Jaccard overlap vs k, one column per dataset, random dashed."""
    rows = (("jaccard", "raw Jaccard"), ("jaccard_corrected", "corrected Jaccard"))
    fig, axes = plt.subplots(2, len(topk), figsize=(3.6 * len(topk) + 1.8, 6.4), sharex=True, sharey=True,
                             squeeze=False)  # fmt: skip
    for col, (name, table) in enumerate(topk.items()):
        for row, (column, ylabel) in enumerate(rows):
            ax = axes[row, col]
            for metric, color, marker in zip(B_METRICS, PALETTE, MARKERS):
                part = table[table["metric"] == metric].sort_values("k")
                ax.plot(part["k"], part[column], color=color, marker=marker, linewidth=2, markersize=7, label=metric)
            chance = table[table["metric"] == RANDOM].sort_values("k")
            ax.plot(chance["k"], chance[column], color=MUTED, linestyle="--", linewidth=1.5,
                    label=f"random (chance, mean of {N_DRAWS} draws)")  # fmt: skip
            style_axis(ax, ylabel, f"{name}: {ylabel}")
            ax.label_outer()
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.suptitle(f"Overlap of retained source ids between pairs of {N_RESAMPLES} subsamples of {SUBSAMPLE:.0%} of the "
                 f"training part ({N_QUERIES} test objects, split 0)", fontsize=10)  # fmt: skip
    fig.tight_layout()
    fig.legend(handles, labels, loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=9,
               title="selection (shared strategy)", title_fontsize=9)  # fmt: skip
    fig.text(0.01, -0.05, "Raw: |Ra & Rb| / |Ra | Rb|. Corrected: sources absent from the other subsample are left out "
             "of the union (undefined on some pairs at k=1, see jaccard_corrected_defined).\nRandom draws k candidates "
             "from the whole subsample; locality (k nearest sources, no labels) is the label-free reference. "
             "locality and qw_precision nearly coincide on banknote and wdbc.", fontsize=8, color=MUTED)  # fmt: skip
    save_figure(fig, "stability_jaccard")


# ---------------------------------------------------------------------------- driver


def run_dataset(name: str, jobs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Write the three tables of one dataset; return the rank and top-k tables for the figures."""
    out = dataset_dir(name)
    grid = pd.read_csv(out / "lazy_grid_splits.csv")
    validation = pd.read_csv(out / "lazy_validation_splits.csv")
    validated = pd.read_csv(out / "lazy_validated.csv")
    ranks = config_ranks(grid)
    agreement = validation_agreement(grid, validation, validated)
    save_table(ranks, out / "stability_config_ranks.csv")
    save_table(agreement, out / "stability_summary.csv")
    metric_w = ", ".join(f"{r.fixed}: {r.kendall_w:.3f}" for r in ranks[ranks["family"] == "metric"].itertuples())
    print(f"{name} A: Kendall W of metric ordering {metric_w}", flush=True)
    topk = topk_stability(load_dataset(name), jobs)
    save_table(topk, out / "stability_topk.csv")
    print(f"{name} B: {N_RESAMPLES} resamples x {len(topk)} configurations done", flush=True)
    return ranks, topk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    args = parser.parse_args()
    results = {name: run_dataset(name, n_jobs()) for name in args.datasets}
    figure_ranking({name: ranks for name, (ranks, _) in results.items()})
    figure_jaccard({name: topk for name, (_, topk) in results.items()})


if __name__ == "__main__":
    main()
