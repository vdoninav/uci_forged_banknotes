"""Statistics and resampling helpers of experiments/e08_stability.py (fast, no full run)."""
import numpy as np
import pandas as pd
import pytest

from itertools import combinations

from experiments.e08_stability import (
    N_DRAWS,
    N_QUERIES,
    RANDOM,
    SUBSAMPLE,
    add_excess,
    agreement_row,
    canonical_ids,
    concordance_row,
    descending_ranks,
    draw_generator,
    flip_rate,
    kendall_w,
    mean_pairwise_tau,
    overlap,
    random_row,
    sample_queries,
    subsample,
    tied_pair_share,
)
from src.topk_selection import random_draw


def test_descending_ranks_average_ties():
    ranks = descending_ranks(np.array([[0.9, 0.5, 0.9, 0.1]]))
    assert ranks.tolist() == [[1.5, 3.0, 1.5, 4.0]]


def test_kendall_w_perfect_and_reversed():
    perfect = np.tile([0.9, 0.8, 0.7, 0.6], (5, 1))
    w, p = kendall_w(perfect)
    assert w == pytest.approx(1.0) and p < 0.05
    opposite = np.array([[0.9, 0.8, 0.7, 0.6], [0.6, 0.7, 0.8, 0.9]])
    assert kendall_w(opposite)[0] == pytest.approx(0.0)


def test_kendall_w_tie_correction_matches_hand_computation():
    scores = np.array([[1.0, 1.0, 0.5], [1.0, 0.5, 0.2]])  # ranks (1.5,1.5,3) and (1,2,3)
    # R = (2.5, 3.5, 6), mean 4, S = 2.25 + 0.25 + 4 = 6.5; ties: one pair in split 0 -> T = 6
    expected = 12 * 6.5 / (4 * (27 - 3) - 2 * 6)
    assert kendall_w(scores)[0] == pytest.approx(expected)


def test_kendall_w_all_tied_is_undefined():
    assert np.isnan(kendall_w(np.ones((3, 4)))[0])


def test_mean_pairwise_tau_skips_constant_rows():
    scores = np.array([[0.1, 0.2, 0.3], [0.1, 0.2, 0.3], [0.5, 0.5, 0.5]])
    tau, n_pairs = mean_pairwise_tau(scores)
    assert n_pairs == 1 and tau == pytest.approx(1.0)


def test_tied_pair_share():
    assert tied_pair_share(np.array([[1.0, 1.0, 0.0], [0.0, 0.5, 1.0]])) == pytest.approx(0.5 * (1 / 3))


def test_concordance_row_identifies_consistent_best():
    table = pd.DataFrame(
        [(s, m, f) for s in range(4) for m, f in (("a", 0.9), ("b", 0.5 + 0.01 * s), ("c", 0.1))],
        columns=["split", "metric", "f1"],
    )
    row = concordance_row(table, "metric")
    assert row["top_item"] == "a" and row["top_item_best_share"] == 1.0
    assert row["kendall_w"] == pytest.approx(1.0)
    assert row["consensus_order"].startswith("a(1.00) > b(2.00)")


def test_agreement_row_regret_and_ties():
    configs = pd.DataFrame(
        {
            "metric": ["x", "y", "z"],
            "strategy": ["shared"] * 3,
            "k": [1, 1, 1],
            "val_f1": [0.9, 0.9, 0.5],
            "f1": [0.8, 0.95, 0.99],
        }
    )
    row = agreement_row(configs, pd.Series({"metric": "x", "strategy": "shared", "k": 1}))
    assert row["regret"] == pytest.approx(0.19)
    assert row["n_tied"] == 2 and row["tied_mean_test_f1"] == pytest.approx(0.875)
    assert not row["within_tol"]


def test_overlap_correction_ignores_unavailable_sources():
    ra, rb = frozenset({1, 2}), frozenset({1, 3})
    sa, sb = frozenset({1, 2}), frozenset({1, 3})  # 2 is missing from b, 3 from a
    raw, corrected = overlap(ra, rb, sa, sb)
    assert raw == pytest.approx(1 / 3) and corrected == pytest.approx(1.0)
    assert np.isnan(overlap(frozenset({2}), frozenset({3}), sa, sb)[1])


def test_flip_rate():
    labels = np.array([[0, 1], [0, 0], [0, 1]])
    assert flip_rate(labels).tolist() == pytest.approx([0.0, 2 / 3])


def test_canonical_ids_map_duplicates_to_smallest_id():
    X = np.array([[1.0, 2.0], [1.0, 2.0], [3.0, 4.0], [1.0, 2.0]])
    y = np.array([0, 0, 1, 1])
    assert canonical_ids(X, y, np.array([7, 3, 5, 9])) == {7: 3, 3: 3, 5: 5, 9: 9}


def test_subsample_and_query_sample_are_seeded_and_stratified():
    y = np.array([0] * 60 + [1] * 40)
    first, again, other = subsample(y, 0), subsample(y, 0), subsample(y, 1)
    assert np.array_equal(first, again) and not np.array_equal(first, other)
    assert len(first) == int(SUBSAMPLE * len(y)) and y[first].sum() == 32
    assert len(np.unique(first)) == len(first)
    test = np.arange(500, 800)
    queries = sample_queries(test)
    assert len(queries) == N_QUERIES and np.array_equal(queries, sample_queries(test))
    assert np.isin(queries, test).all()


def test_random_draws_are_seeded_and_independent_between_subsamples():
    pool = np.arange(50)
    first = random_draw(pool, 5, draw_generator(0, 3, 5, 0))
    assert np.array_equal(first, random_draw(pool, 5, draw_generator(0, 3, 5, 0)))
    assert not np.array_equal(first, random_draw(pool, 5, draw_generator(1, 3, 5, 0)))
    assert not np.array_equal(first, random_draw(pool, 5, draw_generator(0, 3, 5, 1)))


def test_random_reference_matches_brute_force_expectation():
    # two subsamples with the same pool {0, 1, 2}, k = 2: enumerate all pairs of 2-subsets
    pool = np.arange(3)
    subsets = [frozenset(c) for c in combinations(pool.tolist(), 2)]
    exact = np.mean([len(a & b) / len(a | b) for a in subsets for b in subsets])
    assert exact == pytest.approx(5 / 9)
    draws = [
        overlap(*(frozenset(random_draw(pool, 2, draw_generator(b, 0, 2, d)).tolist()) for b in (0, 1)),
                frozenset(pool.tolist()), frozenset(pool.tolist()))[0]
        for d in range(2000)
    ]  # fmt: skip
    assert np.mean(draws) == pytest.approx(exact, abs=0.03)


def synthetic_resamples(k: int) -> list[dict]:
    """Two subsamples, one object: draw d retains {d} in both when d is even, disjoint sources when odd."""
    available = frozenset(range(30))
    keys = [(RANDOM, k, d) for d in range(N_DRAWS)]
    first = {"available": available, "retained": {key: [frozenset({key[2]})] for key in keys}}
    second = {"available": available, "retained": {key: [frozenset({key[2] + 10 * (key[2] % 2)})] for key in keys}}
    for r in (first, second):
        r["labels"] = {key: [1] for key in keys}
    return [first, second]


def test_random_row_averages_the_draws_by_hand():
    row = random_row(synthetic_resamples(1), 1, np.array([1]))
    evens = len(range(0, N_DRAWS, 2))
    assert row["metric"] == RANDOM and row["n_draws"] == N_DRAWS
    assert row["jaccard"] == pytest.approx(evens / N_DRAWS)
    assert row["jaccard_corrected"] == pytest.approx(evens / N_DRAWS)
    assert row["stable_prediction_share"] == 1.0
    assert row["distinct_sources"] == pytest.approx(1 + (N_DRAWS - evens) / N_DRAWS)  # odd draws: 2 sources


def test_add_excess_subtracts_random_at_same_k():
    table = pd.DataFrame(
        {
            "metric": ["m", "m", RANDOM, RANDOM],
            "k": [1, 3, 1, 3],
            "jaccard": [0.5, 0.6, 0.1, 0.2],
            "jaccard_corrected": [0.7, 0.8, 0.3, 0.1],
        }
    )
    out = add_excess(table)
    assert out["jaccard_excess"].tolist() == pytest.approx([0.4, 0.4, 0.0, 0.0])
    assert out["jaccard_corrected_excess"].tolist() == pytest.approx([0.4, 0.7, 0.0, 0.0])
