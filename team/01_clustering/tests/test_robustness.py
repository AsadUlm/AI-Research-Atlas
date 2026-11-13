"""Tests for the Phase 2.1 statistical helpers (synthetic arrays only)."""

import numpy as np
import pandas as pd
import pytest
from atlas_kmeans import robustness as rb


def test_jaccard_matrix_values():
    a = np.array([0, 0, 0, 1, 1, 1])
    b = np.array([0, 0, 1, 1, 1, 1])
    matrix = rb.jaccard_matrix(a, b)
    assert matrix.loc[0, 0] == pytest.approx(2 / 3)
    assert matrix.loc[1, 1] == pytest.approx(3 / 4)
    assert matrix.loc[1, 0] == 0
    with pytest.raises(ValueError):
        rb.jaccard_matrix(a, b[:3])


def test_match_cluster_ignores_label_numbers_and_detects_splits():
    a = np.array([0] * 6 + [1] * 4)
    relabelled = np.array([5] * 6 + [2] * 4)
    match = rb.match_cluster(a, relabelled, 0)
    assert match["best_cluster"] == 5 and match["best_jaccard"] == pytest.approx(1.0)
    split = np.array([7, 7, 7, 8, 8, 8] + [9] * 4)  # cluster 0 splits into 7 and 8
    match = rb.match_cluster(a, split, 0)
    assert match["best_jaccard"] == pytest.approx(0.5)
    assert sorted(match["union_clusters"]) == [7, 8]
    assert match["union_jaccard"] == pytest.approx(1.0)
    assert match["recall_of_baseline_cluster"] == pytest.approx(0.5)


def test_bootstrap_is_reproducible_stratified_and_centred():
    rng = np.random.default_rng(0)
    years = np.repeat([2019, 2020], [400, 100])
    labels = np.concatenate([rng.choice(3, 400, p=[0.5, 0.3, 0.2]), rng.choice(3, 100, p=[0.1, 0.1, 0.8])])
    first = rb.bootstrap_year_shares(labels, years, 3, 500, seed=1)
    second = rb.bootstrap_year_shares(labels, years, 3, 500, seed=1)
    assert np.array_equal(first[2019], second[2019])
    assert first[2019].shape == (500, 3)
    assert np.allclose(first[2020].sum(axis=1), 1.0)
    observed = np.bincount(labels[years == 2020], minlength=3) / 100
    assert np.allclose(first[2020].mean(axis=0), observed, atol=0.02)
    # smaller year -> wider interval for a similar proportion
    low, high = rb.percentile_interval(first[2020][:, 2])
    assert low < observed[2] < high
    assert first[2020][:, 2].std() > first[2019][:, 0].std()


def test_two_proportion_p_value():
    assert rb.two_proportion_p_value(50, 100, 50, 100) == pytest.approx(1.0)
    assert rb.two_proportion_p_value(10, 100, 30, 100) == pytest.approx(0.000407, abs=1e-4)
    assert rb.two_proportion_p_value(0, 10, 0, 10) == 1.0


def test_benjamini_hochberg_matches_hand_calculation():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    adjusted = rb.benjamini_hochberg(p)
    assert np.allclose(adjusted, [0.04, 0.0533333, 0.0533333, 0.20])
    assert np.all(adjusted >= p)


def test_standardized_share_removes_composition_effect():
    # Within each type the share is identical in both groups; only the type mix differs.
    strata_a = np.array(["x"] * 80 + ["y"] * 20)
    strata_b = np.array(["x"] * 20 + ["y"] * 80)
    member_a = np.array([1] * 8 + [0] * 72 + [1] * 10 + [0] * 10)   # x: 10%, y: 50%
    member_b = np.array([1] * 2 + [0] * 18 + [1] * 40 + [0] * 40)   # x: 10%, y: 50%
    weights = pd.Series({"x": 0.5, "y": 0.5})
    assert member_a.mean() != member_b.mean()
    assert rb.standardized_share(member_a, strata_a, weights) == pytest.approx(0.30)
    assert rb.standardized_share(member_b, strata_b, weights) == pytest.approx(0.30)


def test_share_by_year():
    share = rb.share_by_year(np.array([1, 0, 1, 1]), np.array([2019, 2019, 2020, 2020]))
    assert share.loc[2019] == 0.5 and share.loc[2020] == 1.0
