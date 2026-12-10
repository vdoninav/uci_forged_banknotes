"""Comparisons, rank statistics, the m study and per-query records of experiments/e11_own_metric.py."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from experiments.e11_own_metric import (
    M_FIXED,
    M_VALUES,
    PROFILE_COLUMNS,
    PROFILE_K,
    PROFILE_RANKINGS,
    check_m_fixed,
    check_profile,
    choose_m,
    configs,
    correlation_table,
    m_labels,
    normalized_record,
    own_scores,
    paired,
    profile_table,
    query_profile,
    spearman_matrix,
    top_overlap,
)
from src.candidate_generation import IntervalContext, generate_candidates
from src.config import rng
from src.evaluation import classification_scores
from src.lazy_classifier import evaluate_grid
from src.ranking_metrics import METRIC_NAMES, score
from src.topk_selection import Ranking


def random_context(seed: int, n: int = 60):
    gen = rng(seed)
    X = np.round(gen.normal(size=(n, 2)), 1)  # rounding creates ties and duplicates
    y = (X[:, 0] + gen.normal(scale=0.5, size=n) > 0).astype(int)
    return IntervalContext(X, y), np.round(gen.normal(size=(6, 2)), 1)


def test_paired_counts_and_interval():
    out = paired(np.array([0.9, 0.8, 0.7, 0.5]), np.array([0.8, 0.8, 0.9, 0.4]))
    assert (out["own_wins"], out["own_losses"], out["ties"]) == (2, 1, 1)
    assert out["diff_own_mean"] == pytest.approx(0.0)
    assert out["diff_own_ci_low"] < 0 < out["diff_own_ci_high"]


def test_spearman_matrix_matches_scipy_and_flags_constant_columns():
    gen = rng(1)
    scores = np.column_stack([gen.normal(size=30), np.round(gen.normal(size=30), 0), np.full(30, 0.5)])
    corr = spearman_matrix(scores)
    expected = spearmanr(scores[:, 0], scores[:, 1]).statistic
    assert corr[0, 1] == pytest.approx(expected) and corr[1, 0] == pytest.approx(expected)
    assert corr[0, 0] == pytest.approx(1.0)
    assert np.isnan(corr[2]).all() and np.isnan(corr[:, 2]).all()


def test_top_overlap_shares():
    orders = [np.array([0, 1, 2, 3]), np.array([3, 2, 9, 8]), np.array([0, 1, 2, 3])]
    out = top_overlap(orders, top=2)
    assert out[0, 2] == 1.0 and out[0, 1] == 0.0 and out[1, 1] == 1.0
    assert top_overlap(orders, top=4)[0, 1] == 0.5


def test_correlation_table_skips_undefined_queries():
    n = len(METRIC_NAMES)
    first, second = np.eye(n), np.full((n, n), np.nan)
    second[0, 1] = second[1, 0] = 0.5
    table = correlation_table("toy", [first, second], [np.ones((n, n)), np.zeros((n, n))])
    pair = table[(table["metric_a"] == METRIC_NAMES[0]) & (table["metric_b"] == METRIC_NAMES[1])].iloc[0]
    assert pair["spearman_mean"] == pytest.approx(0.25) and pair["n_queries_defined"] == 2
    diagonal = table[(table["metric_a"] == METRIC_NAMES[2]) & (table["metric_b"] == METRIC_NAMES[2])].iloc[0]
    assert diagonal["spearman_mean"] == 1.0 and diagonal["n_queries_defined"] == 1
    assert pair["top5_overlap_mean"] == 0.5


def test_choose_m_prefers_fixed_value_then_smaller_m():
    group = pd.DataFrame({"m": M_VALUES, "val_f1": [0.8, 0.9, 0.9, 0.9, 0.7]})
    assert choose_m(group) == M_FIXED
    group = pd.DataFrame({"m": M_VALUES, "val_f1": [0.8, 0.9, 0.7, 0.9, 0.7]})
    assert choose_m(group) == 1
    group = pd.DataFrame({"m": M_VALUES, "val_f1": [0.8, 0.7, 0.7, 0.7, 0.95]})
    assert choose_m(group) == 8


@pytest.mark.parametrize("seed", range(3))
def test_m_fixed_reproduces_graded_hypothesis(seed):
    context, queries = random_context(seed)
    labels = m_labels(context, queries)
    grid = evaluate_grid(context, queries, metrics=("graded_hypothesis",), strategies=("shared", "all"))
    for strategy, k in configs():
        np.testing.assert_array_equal(labels[(M_FIXED, strategy, k)], grid.labels[("graded_hypothesis", strategy, k)])


def test_check_m_fixed_raises_on_mismatch():
    per_split = pd.DataFrame({"split": [0], "m": [M_FIXED], "strategy": ["shared"], "k": [1], "test_f1": [0.9]})
    grid = pd.DataFrame({"split": [0], "metric": ["graded_hypothesis"], "strategy": ["shared"], "k": [1], "f1": [0.9]})
    assert check_m_fixed(per_split, grid) == 0.0
    with pytest.raises(RuntimeError):
        check_m_fixed(per_split, grid.assign(f1=0.8))


@pytest.mark.parametrize("seed", range(3))
def test_normalized_record_is_consistent(seed):
    context, queries = random_context(seed)
    cs = generate_candidates(context, queries[0])
    ranking = Ranking(cs, score(cs, "qw_precision"))
    record = normalized_record(cs, ranking, 1)
    assert record["n_true"] + record["n_wrong"] == len(cs)
    assert record["pure_true"] == int(((cs.fp == 0) & (cs.label_idx == 1)).sum())
    z, order = ranking.normalized
    assert record["z_true"] == pytest.approx(z[cs.label_idx == 1].max())
    assert record["correct"] == bool(cs.label_idx[order[0]] == 1)


# ---------------------------------------------------------------------------- retained-candidate profile


def toy_profile_context():
    """1-d context: class 0 at 0, 1, 2, 2 (a duplicate) and class 1 at 5; range 5; query 1.5.

    Candidates (one per distinct source): [0, 1.5] covers 0, 1 (tp 2, fp 0);
    [1, 1.5] covers 1 (tp 1: trivial); [1.5, 2] covers both 2s (tp 2 =
    multiplicity 2: trivial); class 1 [1.5, 5] covers 2, 2, 5 (tp 1, fp 2).
    Relative widths 0.3, 0.1, 0.1, 0.7; no box equals the hull of its supporters.
    """
    context = IntervalContext(np.array([[0.0], [1.0], [2.0], [2.0], [5.0]]), np.array([0, 0, 0, 0, 1]))
    return context, generate_candidates(context, np.array([1.5]))


def test_query_profile_by_hand():
    _, cs = toy_profile_context()
    assert len(cs) == 4
    out = query_profile(cs, np.arange(len(cs)))
    assert out["mean_supporters"] == pytest.approx(1.5)  # (2 + 1 + 2 + 1) / 4
    assert out["mean_opposers"] == pytest.approx(0.5)  # (0 + 0 + 0 + 2) / 4
    assert out["share_trivial"] == pytest.approx(0.5)  # [1, 1.5] and [1.5, 2]
    assert out["share_accepted"] == pytest.approx(0.5)  # [0, 1.5] and [1.5, 2]: tp >= 2, fp = 0
    assert out["share_closed"] == 0.0
    assert out["mean_rel_width"] == pytest.approx(0.3)  # (0.3 + 0.1 + 0.1 + 0.7) / 4
    assert out["mean_proximity"] == pytest.approx(float(cs.proximity.mean()))
    source_x = cs.context.X[cs.source, 0]
    single = query_profile(cs, np.flatnonzero(source_x == 2.0))  # the duplicated source alone
    assert (single["mean_supporters"], single["share_trivial"], single["share_accepted"]) == (2.0, 1.0, 1.0)
    assert np.isnan(list(query_profile(cs, np.array([], dtype=np.int64)).values())).all()


def test_profile_table_columns_and_toy_values():
    context, _ = toy_profile_context()
    table = profile_table("toy", context, np.array([[1.5]]), np.array([0]), ks=(1, 10))
    assert tuple(table.columns) == PROFILE_COLUMNS
    assert len(table) == len(PROFILE_RANKINGS) * 2 and set(table["m"]) == {"0", str(M_FIXED), "-"}
    all_candidates = table[table["k"] == 10]  # k above the candidate count retains all four boxes
    assert (all_candidates["mean_supporters"] == 1.5).all() and (all_candidates["share_trivial"] == 0.5).all()
    assert (table["n_test"] == 1).all()


@pytest.mark.parametrize("seed", range(2))
def test_profile_table_matches_grid_and_check(seed):
    context, queries = random_context(seed)
    y_true = context.classes[np.arange(len(queries)) % 2]
    table = profile_table("toy", context, queries, y_true)
    assert tuple(table.columns) == PROFILE_COLUMNS and len(table) == len(PROFILE_RANKINGS) * len(PROFILE_K)
    grid = evaluate_grid(context, queries, metrics=("graded_hypothesis", "qw_precision"), strategies=("shared",))
    rows = []
    for metric in ("graded_hypothesis", "qw_precision"):
        for k in PROFILE_K:
            s = classification_scores(y_true, grid.labels[(metric, "shared", k)])
            rows.append({"split": 0, "metric": metric, "strategy": "shared", "k": k} | s)
    reference = pd.DataFrame(rows)
    assert check_profile(table, reference) < 1e-12
    with pytest.raises(RuntimeError):
        check_profile(table, reference.assign(f1=reference["f1"] + 0.01))
    with pytest.raises(RuntimeError):
        check_profile(table, reference[reference["k"] != 5])


def test_own_scores_m_fixed_is_graded_hypothesis():
    _, cs = toy_profile_context()
    np.testing.assert_allclose(own_scores(cs, M_FIXED), score(cs, "graded_hypothesis"), rtol=0, atol=1e-15)
