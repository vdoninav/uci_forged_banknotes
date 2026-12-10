"""Own ranking metric ``graded_hypothesis = certainty x proximity``: ablation, sensitivity to m, redundancy, failures.

``certainty`` is the m-estimate certainty factor ``max(0, tp - fp * P_c / N_c) / (tp + fp + m)``
(purity above the class prior, shrunk for little evidence, ``m = 2`` fixed in
advance) and ``proximity`` grades how close the candidate is to a closed
pattern that covers the query (see ``src.ranking_metrics``). For every dataset
this script computes

1. ``own_metric_ablation.csv``: test F1 over the 10 splits of the own metric,
   its two components and four reference metrics (precision, qw_precision,
   wilson, wracc) for the strategies ``shared`` (k in K_VALUES) and ``all``,
   read from ``lazy_grid_splits.csv`` of e03 (not recomputed), with paired
   comparisons own metric minus metric over the splits (mean difference, 95%
   paired t-interval, win / loss / tie counts);
2. ``own_metric_m.csv``: sensitivity to m in ``M_VALUES``. Scores
   ``certainty(cs, m) * cs.proximity`` go through ``Ranking(cs, scores).decide``
   for ``shared`` and ``all``. Per configuration and m: mean pooled inner-fold
   validation F1 (training part only) and the test F1 over splits (a
   sensitivity curve, not a selection). Per split and configuration, inner
   validation chooses m (ties go to the pre-fixed ``M_FIXED``, then to the
   smaller m); rows ``m = "validated"`` report the test F1 of those
   choices and the choices themselves;
3. ``metric_rank_correlation.csv``: on a seeded sample of ``N_SAMPLE`` test
   queries of the fixed split, the mean Spearman correlation between the
   candidate rankings of every pair of the 12 metrics (scores rounded like
   ``rank_order``; queries where a metric is constant are skipped and counted),
   and the mean overlap of their top-``TOP`` sets taken from ``rank_order``
   (with its tie-break chain);
4. ``failure_modes.csv`` (long format: analysis, metric, selection, k,
   quantity, value), on all test queries of the fixed split unless stated:
   ``class_normalized``  per query the within-class z-score of the best
                         candidate of the true and of the wrong classes, the
                         numbers and shares of pure (fp = 0) candidates per
                         class, and the accuracy of the class-normalised top-1;
   ``top1_shared``       profile of the shared top-1 candidate of every metric:
                         supporters, opposers, relative box width (1 -
                         locality), share closed, accuracy, and the class
                         distribution of the top-1 against the truth (lift
                         picks the rarer class, support ignores opposers);
                         it also answers which metric keeps which kind of
                         candidate (interpretability); graded_hypothesis keeps
                         well-supported and almost never falsified candidates;
   ``two_stage``         test F1 of two_stage versus shared over 10 splits
                         (from ``lazy_grid_summary.csv``) and, on the fixed
                         split, supporters and accuracy of the top-1 under
                         both selections (the locality shortlist removes the
                         large, well-supported boxes);
5. ``own_metric_m_profile.csv``: on all test queries of the fixed split,
   strategy ``shared`` with weighted vote, k in ``PROFILE_K``, the retained
   candidates of the own metric with m = 0 (preferred by inner validation on
   banknote and wdbc) and m = ``M_FIXED`` and of ``qw_precision``: per query
   the mean supporters (tp) and opposers (fp), the shares of trivial boxes
   (tp + fp = multiplicity: the box covers only its own source), of accepted
   (``cs.accepted()``) and of closed candidates, the mean relative box width
   and the mean proximity, averaged over the queries; plus accuracy and F1 of
   the predictions. Trivial boxes versus supported local rules;
6. figures ``reports/figures/own_metric_ablation_m.png`` (ablation and m
   sensitivity, all datasets) and ``reports/figures/own_metric_rank_correlation.png``.

Limitation: the functional form of the own metric was chosen with inner
cross-validation on the training part of split 0 only; that part overlaps the
test parts of splits 1-9, so their scores are not fully independent of the
choice. The test part of the fixed split (split 0) is untouched by it.

Consistency check: the m = 2 test F1 must equal ``graded_hypothesis`` in
``lazy_grid_splits.csv`` on every split; the script stops otherwise. In
``own_metric_m_profile.csv`` the accuracy and F1 of the m = 2 and the
``qw_precision`` rows must equal split 0 of ``lazy_grid_splits.csv``
(relative tolerance 1e-9); the script stops otherwise.

Random sampling: the correlation sample uses ``rng(SEED, SAMPLE_KEY)``.

Run: ``python -m experiments.e11_own_metric [--datasets banknote wdbc]``
"""
from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import rankdata

from experiments.common import context_for, dataset_dir, n_jobs, save_figure, save_table
from src.candidate_generation import CandidateSet, generate_candidates
from src.config import K_VALUES, N_SPLITS, POSITIVE_LABEL, SEED, TWO_STAGE_M, rng
from src.data import DATASET_NAMES, Dataset, inner_folds, load_dataset, repeated_splits
from src.evaluation import classification_scores, summarize
from src.ranking_metrics import METRIC_NAMES, certainty, score
from src.topk_selection import Ranking, two_stage_shortlist

OWN = "graded_hypothesis"
COMPONENTS = ("certainty", "proximity")
REFERENCES = ("precision", "qw_precision", "wilson", "wracc")
ABLATION_METRICS = (OWN, *COMPONENTS, *REFERENCES)
ABLATION_STRATEGIES = ("shared", "all")
M_VALUES = (0, 1, 2, 4, 8)
M_FIXED = 2  # value fixed in advance (src.ranking_metrics.CERTAINTY_M)
VALIDATED = "validated"  # m chosen per split by inner validation
N_SAMPLE = 100  # fixed-split test queries in the rank-correlation sample
SAMPLE_KEY = 11  # stream key of that sample: rng(SEED, SAMPLE_KEY)
TOP = 5  # size of the top sets compared
NORMALIZED_METRICS = ("precision", "qw_precision", OWN)  # metrics of the class_normalized analysis
TIE_DECIMALS = 12  # scores closer than this are ties, as in src.topk_selection.rank_order
TOL = 1e-12  # F1 differences below this are ties
PROFILE_K = (1, 3, 5, 10)  # k of the retained-candidate profile (shared, weighted vote)
PROFILE_RANKINGS = ((OWN, 0), (OWN, M_FIXED), ("qw_precision", None))  # (ranking, m); m None: not the own metric
PROFILE_COLUMNS = (
    "dataset", "ranking", "m", "k", "n_test", "mean_supporters", "mean_opposers", "share_trivial",
    "share_accepted", "share_closed", "mean_rel_width", "mean_proximity", "accuracy", "f1",
)  # fmt: skip
PROFILE_RTOL = 1e-9  # relative tolerance of the profile's cross-check against lazy_grid_splits.csv


def configs() -> list[tuple[str, int]]:
    """(strategy, k) pairs of the ablation and the m study; ``all`` has k = 0."""
    return [(s, k) for s in ABLATION_STRATEGIES for k in ((0,) if s == "all" else K_VALUES)]


# ---------------------------------------------------------------------------- 1. ablation


def paired(own: np.ndarray, other: np.ndarray) -> dict:
    """Paired comparison over splits of own minus other: mean, 95% t-interval and sign counts."""
    diff = np.asarray(own, dtype=np.float64) - np.asarray(other, dtype=np.float64)
    stats = summarize(diff)
    return {
        "diff_own_mean": stats["mean"],
        "diff_own_ci_low": stats["ci_low"],
        "diff_own_ci_high": stats["ci_high"],
        "own_wins": int((diff > TOL).sum()),
        "own_losses": int((diff < -TOL).sum()),
        "ties": int((np.abs(diff) <= TOL).sum()),
    }


def ablation_table(name: str, grid: pd.DataFrame) -> pd.DataFrame:
    """Test F1 statistics of the ablation metrics and their paired comparison with the own metric."""
    f1 = grid.pivot(index="split", columns=["metric", "strategy", "k"], values="f1").sort_index()
    rows = []
    for strategy, k in configs():
        own = f1[(OWN, strategy, k)].to_numpy()
        for metric in ABLATION_METRICS:
            values = f1[(metric, strategy, k)].to_numpy()
            stats = summarize(values)
            row = {"dataset": name, "metric": metric, "strategy": strategy, "k": k, "n_splits": len(values)}
            row.update({f"f1_{s}": stats[s] for s in ("mean", "std", "ci_low", "ci_high")})
            rows.append(row | paired(own, values))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- 2. sensitivity to m


def own_scores(cs: CandidateSet, m: float) -> np.ndarray:
    """Scores of the own metric with m-estimate parameter ``m``: certainty(m) x proximity."""
    return certainty(cs, m) * cs.proximity


def m_labels(context, queries) -> dict:
    """Predicted labels of every (m, strategy, k) for ``queries`` under certainty(m) x proximity."""
    keys = [(m, s, k) for m in M_VALUES for s, k in configs()]
    out = {key: np.empty(len(queries), dtype=np.int64) for key in keys}
    for i, query in enumerate(queries):
        cs = generate_candidates(context, query)
        for m in M_VALUES:
            ranking = Ranking(cs, own_scores(cs, m))
            for strategy, k in configs():
                out[(m, strategy, k)][i] = ranking.decide(strategy, k)[2].label_idx
    return {key: context.classes[index] for key, index in out.items()}


def m_split(dataset: Dataset, split: int, train, test) -> pd.DataFrame:
    """Pooled inner-fold F1 (training part only) and test F1 of every (m, strategy, k) on one split."""
    y_train = dataset.y[train]
    pooled: dict = {}
    for fit, val in inner_folds(y_train):
        labels = m_labels(context_for(dataset, train[fit]), dataset.X[train[val]])
        for key, predicted in labels.items():
            pooled.setdefault(key, np.empty(len(train), dtype=y_train.dtype))[val] = predicted
    test_labels = m_labels(context_for(dataset, train), dataset.X[test])
    rows = [
        {
            "split": split, "m": m, "strategy": s, "k": k,
            "val_f1": classification_scores(y_train, pooled[(m, s, k)])["f1"],
            "test_f1": classification_scores(dataset.y[test], test_labels[(m, s, k)])["f1"],
        }
        for m, s, k in pooled
    ]  # fmt: skip
    return pd.DataFrame(rows)


def choose_m(group: pd.DataFrame) -> int:
    """m with the best validation F1; ties go to ``M_FIXED`` if it is tied, otherwise to the smaller m."""
    best = group["val_f1"].max()
    tied = group.loc[np.isclose(group["val_f1"], best, rtol=0.0, atol=TOL), "m"]
    return M_FIXED if M_FIXED in tied.to_numpy() else int(tied.min())


def m_summary(name: str, per_split: pd.DataFrame) -> pd.DataFrame:
    """Per (strategy, k, m): validation and test F1 over splits, plus the rows of the inner-validated m."""
    rows = []
    for strategy, k in configs():
        config = per_split[(per_split["strategy"] == strategy) & (per_split["k"] == k)]
        chosen = {split: choose_m(group) for split, group in config.groupby("split")}
        picked = config[[chosen[s] == m for s, m in zip(config["split"], config["m"])]].sort_values("split")
        base = {"dataset": name, "strategy": strategy, "k": k}
        for m in M_VALUES:
            group = config[config["m"] == m]
            stats = summarize(group["test_f1"])
            row = base | {"m": str(m), "fixed_in_advance": m == M_FIXED, "val_f1_mean": group["val_f1"].mean()}
            row.update({f"test_f1_{s}": stats[s] for s in ("mean", "std", "ci_low", "ci_high")})
            rows.append(row | {"times_chosen": sum(c == m for c in chosen.values()), "chosen_per_split": "-"})
        stats = summarize(picked["test_f1"])
        row = base | {"m": VALIDATED, "fixed_in_advance": False, "val_f1_mean": picked["val_f1"].mean()}
        row.update({f"test_f1_{s}": stats[s] for s in ("mean", "std", "ci_low", "ci_high")})
        choices = " ".join(f"{s}:{chosen[s]}" for s in sorted(chosen))
        rows.append(row | {"times_chosen": len(chosen), "chosen_per_split": choices})
    return pd.DataFrame(rows)


def check_m_fixed(per_split: pd.DataFrame, grid: pd.DataFrame) -> float:
    """Largest |F1(m = M_FIXED) - F1(graded_hypothesis)| over splits and configurations; raises if not ~0."""
    mine = per_split[per_split["m"] == M_FIXED][["split", "strategy", "k", "test_f1"]]
    theirs = grid[grid["metric"] == OWN][["split", "strategy", "k", "f1"]]
    merged = mine.merge(theirs, on=["split", "strategy", "k"], validate="one_to_one")
    gap = float((merged["test_f1"] - merged["f1"]).abs().max())
    if len(merged) != len(mine) or gap > 1e-9:
        raise RuntimeError(f"m = {M_FIXED} does not reproduce {OWN} of lazy_grid_splits.csv (max gap {gap})")
    return gap


# ---------------------------------------------------------------------------- 3. rank correlation


def spearman_matrix(scores: np.ndarray) -> np.ndarray:
    """Spearman correlation between the columns (metrics) of ``scores`` (candidates x metrics).

    Scores are rounded like ``rank_order`` before ranking; a constant column gives NaN.
    """
    ranks = rankdata(np.round(scores, TIE_DECIMALS), axis=0)
    constant = np.ptp(ranks, axis=0) == 0
    centred = ranks - ranks.mean(axis=0)
    norms = np.sqrt((centred**2).sum(axis=0))
    norms[constant] = 1.0
    corr = (centred.T @ centred) / np.outer(norms, norms)
    corr[constant, :] = np.nan
    corr[:, constant] = np.nan
    return corr


def top_overlap(orders: list[np.ndarray], top: int = TOP) -> np.ndarray:
    """Share of common candidates between the top-``top`` sets of every pair of rankings."""
    sets = [set(order[:top].tolist()) for order in orders]
    size = min(top, min(len(order) for order in orders))
    return np.array([[len(a & b) / size for b in sets] for a in sets])


def correlation_table(name: str, corr: list[np.ndarray], overlap: list[np.ndarray]) -> pd.DataFrame:
    """Mean Spearman correlation and top-set overlap of every ordered pair of metrics over the sample."""
    corr, overlap = np.stack(corr), np.stack(overlap)
    defined = np.isfinite(corr).sum(axis=0)
    mean_corr = np.where(defined > 0, np.nansum(corr, axis=0) / np.maximum(defined, 1), np.nan)
    rows = [
        {
            "dataset": name, "metric_a": a, "metric_b": b, "spearman_mean": mean_corr[i, j],
            "n_queries_defined": int(defined[i, j]), f"top{TOP}_overlap_mean": overlap[:, i, j].mean(),
            "n_queries": len(corr),
        }
        for i, a in enumerate(METRIC_NAMES)
        for j, b in enumerate(METRIC_NAMES)
    ]  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- 4. per-query records


def top1_records(cs: CandidateSet, rankings: dict, true_idx: int, shortlist: np.ndarray) -> list[dict]:
    """The shared and two-stage top-1 candidate of every metric for one query."""
    rows = []
    for metric, ranking in rankings.items():
        for selection, order in (("shared", ranking.order), ("two_stage", ranking.order[shortlist[ranking.order]])):
            i = int(order[0])
            rows.append({
                "metric": metric, "selection": selection, "label_idx": int(cs.label_idx[i]),
                "correct": bool(cs.label_idx[i] == true_idx), "tp": int(cs.tp[i]), "fp": int(cs.fp[i]),
                "rel_width": 1.0 - float(cs.locality[i]), "closed": bool(cs.closed[i]),
            })  # fmt: skip
    return rows


def normalized_record(cs: CandidateSet, ranking: Ranking, true_idx: int) -> dict:
    """Within-class z-scores of the best true-class and wrong-class candidates and pure counts per side."""
    z, order = ranking.normalized
    true = cs.label_idx == true_idx
    pure = cs.fp == 0
    return {
        "z_true": float(z[true].max()) if true.any() else np.nan,
        "z_wrong": float(z[~true].max()) if (~true).any() else np.nan,
        "n_true": int(true.sum()), "n_wrong": int((~true).sum()),
        "pure_true": int((pure & true).sum()), "pure_wrong": int((pure & ~true).sum()),
        "correct": bool(cs.label_idx[order[0]] == true_idx),
    }  # fmt: skip


def fixed_split_analysis(dataset: Dataset, train, test) -> dict:
    """Per-query records of the fixed split and the rank-correlation sample."""
    context = context_for(dataset, train)
    true_idx = np.searchsorted(context.classes, dataset.y[test])
    sample = set(np.sort(rng(SEED, SAMPLE_KEY).choice(len(test), size=min(N_SAMPLE, len(test)), replace=False)))
    top1, normalized, corr, overlap = [], [], [], []
    for q, query in enumerate(dataset.X[test]):
        cs = generate_candidates(context, query)
        scores = {metric: score(cs, metric) for metric in METRIC_NAMES}
        rankings = {metric: Ranking(cs, values) for metric, values in scores.items()}
        for row in top1_records(cs, rankings, true_idx[q], two_stage_shortlist(cs, TWO_STAGE_M)):
            top1.append({"query": q} | row)
        for metric in NORMALIZED_METRICS:
            normalized.append({"query": q, "metric": metric} | normalized_record(cs, rankings[metric], true_idx[q]))
        if q in sample:
            corr.append(spearman_matrix(np.column_stack([scores[m] for m in METRIC_NAMES])))
            overlap.append(top_overlap([rankings[m].order for m in METRIC_NAMES]))
    return {
        "top1": pd.DataFrame(top1),
        "normalized": pd.DataFrame(normalized),
        "corr": corr,
        "overlap": overlap,
        "positive_idx": int(np.searchsorted(context.classes, POSITIVE_LABEL)),
        "minority_idx": int(np.argmin(context.class_counts)),
        "true_idx": true_idx,
    }


# ---------------------------------------------------------------------------- 4. failure modes


def long_rows(analysis: str, metric: str, selection: str, k: int, values: dict) -> list[dict]:
    """One row per quantity of ``values``."""
    base = {"analysis": analysis, "metric": metric, "selection": selection, "k": k}
    return [base | {"quantity": q, "value": float(v)} for q, v in values.items()]


def normalized_rows(records: pd.DataFrame) -> list[dict]:
    """Why within-class standardisation hands the vote to the wrong class (class_normalized, k = 1)."""
    rows = []
    for metric in NORMALIZED_METRICS:
        r = records[records["metric"] == metric]
        share_true = r["pure_true"] / r["n_true"]
        share_wrong = r["pure_wrong"] / r["n_wrong"]
        values = {
            "top1_accuracy": r["correct"].mean(),
            "mean_best_z_true_class": r["z_true"].mean(),
            "mean_best_z_wrong_class": r["z_wrong"].mean(),
            "share_queries_wrong_best_z_higher": (r["z_wrong"] > r["z_true"]).mean(),
            "mean_candidates_true_class": r["n_true"].mean(),
            "mean_candidates_wrong_class": r["n_wrong"].mean(),
            "mean_pure_true_class": r["pure_true"].mean(),
            "mean_pure_wrong_class": r["pure_wrong"].mean(),
            "mean_pure_share_true_class": share_true.mean(),
            "mean_pure_share_wrong_class": share_wrong.mean(),
            "share_queries_wrong_pure_share_lower": (share_wrong < share_true).mean(),
        }
        rows += long_rows("class_normalized", metric, "class_normalized", 1, values)
    return rows


def top1_rows(analysis: dict) -> list[dict]:
    """Profile and class distribution of the shared top-1 candidate of every metric."""
    shared = analysis["top1"][analysis["top1"]["selection"] == "shared"]
    truth = analysis["true_idx"]
    rows = []
    for metric in METRIC_NAMES:
        r = shared[shared["metric"] == metric]
        values = {
            "mean_tp": r["tp"].mean(),
            "mean_fp": r["fp"].mean(),
            "share_with_opposers": (r["fp"] > 0).mean(),
            "mean_rel_width": r["rel_width"].mean(),
            "share_closed": r["closed"].mean(),
            "top1_accuracy": r["correct"].mean(),
            "share_top1_positive": (r["label_idx"] == analysis["positive_idx"]).mean(),
            "share_truth_positive": (truth == analysis["positive_idx"]).mean(),
            "share_top1_minority_class": (r["label_idx"] == analysis["minority_idx"]).mean(),
            "share_truth_minority_class": (truth == analysis["minority_idx"]).mean(),
        }
        rows += long_rows("top1_shared", metric, "shared", 1, values)
    return rows


def two_stage_rows(analysis: dict, summary: pd.DataFrame) -> list[dict]:
    """two_stage against shared: F1 over splits (from e03) and the top-1 supporters on the fixed split."""
    top1 = analysis["top1"]
    rows = []
    for metric in METRIC_NAMES:
        for k in K_VALUES:
            f1 = {
                s: summary[(summary["metric"] == metric) & (summary["strategy"] == s) & (summary["k"] == k)]
                for s in ("shared", "two_stage")
            }
            values = {f"f1_mean_{s}": f1[s]["f1_mean"].iloc[0] for s in f1}
            values["f1_diff_two_stage_minus_shared"] = values["f1_mean_two_stage"] - values["f1_mean_shared"]
            rows += long_rows("two_stage", metric, "two_stage_vs_shared", k, values)
        r = top1[top1["metric"] == metric]
        values = {}
        for selection in ("shared", "two_stage"):
            chosen = r[r["selection"] == selection]
            values[f"top1_mean_tp_{selection}"] = chosen["tp"].mean()
            values[f"top1_mean_fp_{selection}"] = chosen["fp"].mean()
            values[f"top1_accuracy_{selection}"] = chosen["correct"].mean()
        rows += long_rows("two_stage", metric, "two_stage_vs_shared_top1_split0", 1, values)
    return rows


def failure_table(name: str, analysis: dict, summary: pd.DataFrame) -> pd.DataFrame:
    """All rows of ``failure_modes.csv`` for one dataset."""
    rows = normalized_rows(analysis["normalized"]) + top1_rows(analysis) + two_stage_rows(analysis, summary)
    table = pd.DataFrame(rows)
    table.insert(0, "dataset", name)
    return table


# ---------------------------------------------------------------------------- 5. retained-candidate profile


def query_profile(cs: CandidateSet, retained: np.ndarray) -> dict:
    """Mean supporters / opposers and shares of trivial, accepted and closed boxes among ``retained``.

    A box is trivial when ``tp + fp == multiplicity``: it covers only the
    training objects that share its source's description, i.e. its source.
    Empty ``retained`` gives NaN everywhere.
    """
    if len(retained) == 0:
        return dict.fromkeys(PROFILE_COLUMNS[5:12], np.nan)
    tp, fp = cs.tp[retained], cs.fp[retained]
    return {
        "mean_supporters": float(tp.mean()),
        "mean_opposers": float(fp.mean()),
        "share_trivial": float((tp + fp == cs.multiplicity[retained]).mean()),
        "share_accepted": float(cs.accepted()[retained].mean()),
        "share_closed": float(cs.closed[retained].mean()),
        "mean_rel_width": float(cs.relative_widths[retained].mean()),
        "mean_proximity": float(cs.proximity[retained].mean()),
    }


def profile_scores(cs: CandidateSet, ranking: str, m: float | None) -> np.ndarray:
    """Scores of one profile ranking: the own metric with ``m``, or the named metric if ``m`` is None."""
    return own_scores(cs, m) if m is not None else score(cs, ranking)


def profile_table(name: str, context, queries, y_true, ks=PROFILE_K, rankings=PROFILE_RANKINGS) -> pd.DataFrame:
    """One row per (ranking, m, k): query-averaged profile of the shared top-k and the vote's accuracy / F1."""
    records = {(r, m, k): [] for r, m in rankings for k in ks}
    labels = {key: np.empty(len(queries), dtype=np.int64) for key in records}
    for q, query in enumerate(queries):
        cs = generate_candidates(context, query)
        for ranking_name, m in rankings:
            ranking = Ranking(cs, profile_scores(cs, ranking_name, m))
            for k in ks:
                retained, _, vote = ranking.decide("shared", k)
                records[(ranking_name, m, k)].append(query_profile(cs, retained))
                labels[(ranking_name, m, k)][q] = vote.label_idx
    rows = []
    for (ranking_name, m, k), per_query in records.items():
        means = pd.DataFrame(per_query).mean()
        quality = classification_scores(y_true, context.classes[labels[(ranking_name, m, k)]])
        row = {"dataset": name, "ranking": ranking_name, "m": "-" if m is None else str(m), "k": k,
               "n_test": len(queries)}  # fmt: skip
        rows.append(row | means.to_dict() | {"accuracy": quality["accuracy"], "f1": quality["f1"]})
    return pd.DataFrame(rows, columns=list(PROFILE_COLUMNS))


def check_profile(profile: pd.DataFrame, grid: pd.DataFrame) -> float:
    """Largest relative accuracy / F1 gap of the m = M_FIXED and qw_precision rows to split 0 of the grid.

    Raises if a row has no grid counterpart or a gap exceeds ``PROFILE_RTOL``.
    """
    mine = profile[profile["m"].isin([str(M_FIXED), "-"])].assign(metric=lambda t: t["ranking"])
    theirs = grid[(grid["split"] == 0) & (grid["strategy"] == "shared")][["metric", "k", "accuracy", "f1"]]
    merged = mine.merge(theirs, on=["metric", "k"], how="left", suffixes=("", "_grid"), validate="one_to_one")
    gap = 0.0
    for column in ("accuracy", "f1"):
        ref = merged[f"{column}_grid"].to_numpy(dtype=np.float64)
        if np.isnan(ref).any():
            raise RuntimeError("profile rows without a split-0 counterpart in lazy_grid_splits.csv")
        diff = np.abs(merged[column].to_numpy(dtype=np.float64) - ref)
        if (diff > PROFILE_RTOL * np.abs(ref)).any():
            raise RuntimeError(f"profile {column} does not reproduce split 0 of lazy_grid_splits.csv")
        gap = max(gap, float((diff / np.maximum(np.abs(ref), np.finfo(float).tiny)).max()))
    return gap


def profile_split(dataset: Dataset, train, test) -> pd.DataFrame:
    """``own_metric_m_profile.csv`` rows of one dataset on the fixed split."""
    return profile_table(dataset.name, context_for(dataset, train), dataset.X[test], dataset.y[test])


# ---------------------------------------------------------------------------- figures

PALETTE = ("#257de0", "#f47230", "#00b894", "#f2a600")  # dataviz reference slots 1-4 (light)
K_BLUES = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # sequential blue steps 250, 400, 550, 700 for k
INK, MUTED, GRID = "#191919", "#666666", "#eeeeee"
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#ec4647", "#efefef", "#1757ac"])
SEQUENTIAL = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#519ced", "#1757ac", "#0e3d7e"])
HIGHLIGHT = (OWN, *COMPONENTS, "qw_precision")
CONTEXT_STYLES = {"precision": ":", "wilson": "-.", "wracc": "--"}  # grey reference metrics
assert set(CONTEXT_STYLES) | set(HIGHLIGHT) == set(ABLATION_METRICS)


def clean_axis(ax, title: str, xlabel: str) -> None:
    """Recessive grid, no top/right spines, labelled axes."""
    ax.set_title(title, fontsize=10, color=INK)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("test F1 (mean over splits)")
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_ablation(ax, name: str, table: pd.DataFrame) -> None:
    """F1 at k = 1, 3, 5, 10 (shared) and with all candidates, one line per metric."""
    positions = np.arange(len(configs()))
    curves = {}
    for metric in ABLATION_METRICS:
        f1 = [table[(table["metric"] == metric) & (table["strategy"] == s) & (table["k"] == k)]["f1_mean"].iloc[0]
              for s, k in configs()]  # fmt: skip
        curves[metric] = f1
        if metric in HIGHLIGHT:
            color = PALETTE[HIGHLIGHT.index(metric)]
            ax.plot(positions, f1, color=color, linewidth=2, marker="o", markersize=5, label=metric, zorder=3)
        else:
            ax.plot(positions, f1, color=MUTED, linewidth=1.2, linestyle=CONTEXT_STYLES[metric], marker="o",
                    markersize=3, label=f"{metric} (reference)", zorder=1)  # fmt: skip
    if curves["proximity"] == curves["qw_precision"]:  # the drawn proximity line is hidden under qw_precision
        ax.text(0.02, 0.03, "proximity coincides with qw_precision", transform=ax.transAxes, fontsize=8, color=INK)
    ax.axvline(positions[-1] - 0.5, color=GRID, linewidth=1)
    ax.set_xticks(positions, [str(k) for s, k in configs() if s == "shared"] + ["all"])
    clean_axis(ax, f"{name}: ablation, shared top-k and all candidates", "k (shared pool) | no pruning")


def draw_m(ax, name: str, table: pd.DataFrame) -> None:
    """Test F1 against m per configuration (sensitivity) and the test F1 of the inner-validated m."""
    labels = [str(m) for m in M_VALUES] + [VALIDATED]
    positions = np.arange(len(labels))
    colors = (*K_BLUES, MUTED)
    for color, (strategy, k) in zip(colors, configs()):
        rows = table[(table["strategy"] == strategy) & (table["k"] == k)].set_index("m").loc[labels]
        label = f"shared k={k}" if strategy == "shared" else "all candidates"
        style = "-" if strategy == "shared" else "--"
        ax.plot(positions[:-1], rows["test_f1_mean"].iloc[:-1], color=color, linestyle=style, linewidth=2,
                marker="o", markersize=5, label=label)  # fmt: skip
        ax.plot(positions[-1], rows["test_f1_mean"].iloc[-1], color=color, marker="D", markersize=6)
    fixed = M_VALUES.index(M_FIXED)
    ax.axvline(fixed, color=INK, linewidth=0.8, linestyle=":")
    ax.annotate("m fixed in advance", (fixed, 1.0), xycoords=("data", "axes fraction"), fontsize=8, color=MUTED,
                ha="left", va="top", xytext=(3, 0), textcoords="offset points")  # fmt: skip
    ax.set_xticks(positions, labels)
    clean_axis(ax, f"{name}: certainty(m) x proximity, sensitivity to m", "m (diamond: m chosen by inner validation)")


def figure_ablation_m(ablations: dict, m_tables: dict) -> None:
    """Two rows, one column per dataset: ablation on top, sensitivity to m below."""
    names = list(ablations)
    fig, axes = plt.subplots(2, len(names), figsize=(5.2 * len(names), 8.2), squeeze=False)
    for col, name in enumerate(names):
        draw_ablation(axes[0, col], name, ablations[name])
        draw_m(axes[1, col], name, m_tables[name])
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.02))
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="center", ncol=5, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.5))
    fig.suptitle("Own metric graded_hypothesis = certainty x proximity: test F1 over 10 splits "
                 "(sensitivity curves; m = 2 fixed in advance)", y=1.06)  # fmt: skip
    fig.tight_layout(h_pad=4.0)
    save_figure(fig, "own_metric_ablation_m")


def heatmap(ax, matrix: np.ndarray, cmap, vmin: float, title: str, row_labels: bool):
    """Annotated metric x metric matrix (row names only if ``row_labels``); returns the image for the colour bar."""
    image = ax.imshow(matrix, cmap=cmap, vmin=vmin, vmax=1.0)
    ticks = np.arange(len(METRIC_NAMES))
    ax.set_xticks(ticks, METRIC_NAMES, rotation=90, fontsize=7)
    ax.set_yticks(ticks, METRIC_NAMES if row_labels else [], fontsize=7)
    for (i, j), value in np.ndenumerate(matrix):
        if np.isfinite(value):
            dark = abs(value) > 0.6 if vmin < 0 else value > 0.6
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=5, color="white" if dark else INK)
    ax.set_title(title, fontsize=9, color=INK)
    return image


def figure_correlation(tables: dict) -> None:
    """Mean Spearman correlation (top row) and top-5 overlap (bottom row) between metrics, per dataset."""
    names = list(tables)
    fig, axes = plt.subplots(2, len(names), figsize=(5.2 * len(names), 11), squeeze=False)
    n = len(METRIC_NAMES)
    for col, name in enumerate(names):
        table = tables[name]
        corr = table["spearman_mean"].to_numpy().reshape(n, n)
        overlap = table[f"top{TOP}_overlap_mean"].to_numpy().reshape(n, n)
        n_queries = int(table["n_queries"].iloc[0])
        top = heatmap(axes[0, col], corr, DIVERGING, -1.0, f"{name}: mean Spearman of candidate rankings", col == 0)
        bottom = heatmap(axes[1, col], overlap, SEQUENTIAL, 0.0, f"{name}: mean top-{TOP} overlap", col == 0)
        axes[1, col].set_xlabel(f"{n_queries} sampled fixed-split test queries", fontsize=8)
    fig.text(0.5, 0.0, "Spearman skips queries on which a metric is constant; "
             "the query counts are in metric_rank_correlation.csv", ha="center", fontsize=8, color=MUTED)  # fmt: skip
    fig.colorbar(top, ax=axes[0, :].tolist(), shrink=0.7, label="Spearman correlation")
    fig.colorbar(bottom, ax=axes[1, :].tolist(), shrink=0.7, label=f"share of common top-{TOP} candidates")
    save_figure(fig, "own_metric_rank_correlation")


# ---------------------------------------------------------------------------- driver


def run_dataset(dataset: Dataset, jobs: int) -> dict:
    """m study on every split and the fixed-split analysis, in parallel; then all tables of the dataset."""
    splits = repeated_splits(dataset.y, n_splits=N_SPLITS)
    tasks = [delayed(fixed_split_analysis)(dataset, *splits[0]), delayed(profile_split)(dataset, *splits[0])]
    tasks += [delayed(m_split)(dataset, s, train, test) for s, (train, test) in enumerate(splits)]
    parts = []
    for part in Parallel(n_jobs=jobs, return_as="generator")(tasks):
        if isinstance(part, dict):
            print(f"{dataset.name}: fixed-split analysis of {len(part['true_idx'])} test queries done", flush=True)
        elif "ranking" in part.columns:
            print(f"{dataset.name}: retained-candidate profile of {int(part['n_test'].iloc[0])} test queries done",
                  flush=True)  # fmt: skip
        else:
            fixed = part[part["m"] == M_FIXED]
            print(f"{dataset.name} split {int(part['split'].iloc[0])}: m study done, m={M_FIXED} shared k=1 "
                  f"test F1 {fixed[(fixed['strategy'] == 'shared') & (fixed['k'] == 1)]['test_f1'].iloc[0]:.4f}",
                  flush=True)  # fmt: skip
        parts.append(part)
    analysis, profile, per_split = parts[0], parts[1], pd.concat(parts[2:], ignore_index=True)
    out = dataset_dir(dataset.name)
    grid = pd.read_csv(out / "lazy_grid_splits.csv")
    summary = pd.read_csv(out / "lazy_grid_summary.csv")
    gap = check_m_fixed(per_split, grid)
    print(f"{dataset.name}: m={M_FIXED} reproduces {OWN} of lazy_grid_splits.csv (max F1 gap {gap:.2e})", flush=True)
    gap = check_profile(profile, grid)
    print(f"{dataset.name}: profile m={M_FIXED} and qw_precision reproduce split 0 of lazy_grid_splits.csv "
          f"(max relative gap {gap:.2e})", flush=True)  # fmt: skip
    return {
        "profile": profile,
        "ablation": ablation_table(dataset.name, grid),
        "m": m_summary(dataset.name, per_split),
        "correlation": correlation_table(dataset.name, analysis["corr"], analysis["overlap"]),
        "failures": failure_table(dataset.name, analysis, summary),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--datasets", nargs="+", default=list(DATASET_NAMES), choices=DATASET_NAMES)
    args = parser.parse_args()
    tables = {}
    for name in args.datasets:
        tables[name] = run_dataset(load_dataset(name), n_jobs())
        out = dataset_dir(name)
        save_table(tables[name]["ablation"], out / "own_metric_ablation.csv")
        save_table(tables[name]["m"], out / "own_metric_m.csv")
        save_table(tables[name]["correlation"], out / "metric_rank_correlation.csv")
        save_table(tables[name]["failures"], out / "failure_modes.csv")
        save_table(tables[name]["profile"], out / "own_metric_m_profile.csv")
    figure_ablation_m({n: t["ablation"] for n, t in tables.items()}, {n: t["m"] for n, t in tables.items()})
    figure_correlation({n: t["correlation"] for n, t in tables.items()})


if __name__ == "__main__":
    main()
