"""Yearly distribution and change tests (synthetic assignments)."""

import numpy as np
import pandas as pd
import pytest
from atlas_kmeans import trend_analysis as trends


@pytest.fixture
def assignments() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for year in range(2019, 2026):
        n = 100 + (year - 2019) * 10
        # cluster 0 grows over time, cluster 2 shrinks
        p0 = 0.2 + 0.05 * (year - 2019)
        probabilities = [p0, 0.4, 0.4 - (p0 - 0.2)]
        for label in rng.choice(3, size=n, p=probabilities):
            rows.append({"year": year, "cluster_id": int(label),
                         "dataset_split": "held_out" if year >= 2024 else "development",
                         "sampling_weight": float(year - 2018)})
    return pd.DataFrame(rows)


def test_within_year_shares_sum_to_one_with_correct_denominator(assignments):
    yearly = trends.yearly_distribution(assignments, 3, {y: 500 for y in range(2019, 2026)})
    sums = yearly.groupby("year")["within_year_share"].sum()
    assert np.allclose(sums, 1.0)
    totals = assignments.groupby("year").size()
    assert (yearly["eligible_documents"] == yearly["year"].map(totals)).all()
    assert (yearly["sampled_papers"] == 500).all()
    assert (yearly["share_ci_low"] <= yearly["within_year_share"]).all()
    assert (yearly["within_year_share"] <= yearly["share_ci_high"]).all()


def test_empty_cluster_year_gets_zero_count(assignments):
    yearly = trends.yearly_distribution(assignments, 4, {})
    assert (yearly.loc[yearly["cluster_id"] == 3, "count"] == 0).all()


def test_wilson_interval_known_value():
    low, high = trends.wilson_interval(np.array([10]), np.array([100]))
    assert low[0] == pytest.approx(0.0552, abs=1e-3)
    assert high[0] == pytest.approx(0.1744, abs=1e-3)


def test_ols_slope():
    assert trends.ols_slope(np.array([1, 2, 3]), np.array([1.0, 3.0, 5.0])) == pytest.approx(2.0)
    assert np.isnan(trends.ols_slope(np.array([1]), np.array([1.0])))


def test_change_table_detects_direction_and_weights(assignments):
    yearly = trends.yearly_distribution(assignments, 3, {})
    change = trends.cluster_change_table(assignments, yearly, 3).set_index("cluster_id")
    assert change.loc[0, "slope_pp_per_year"] > 0
    assert change.loc[2, "slope_pp_per_year"] < 0
    assert change.loc[0, "direction"] == "higher in 2024-2025"
    member = assignments["cluster_id"] == 0
    weights = assignments["sampling_weight"]
    assert change.loc[0, "pooled_share_weighted"] == pytest.approx(weights[member].sum() / weights.sum())
    assert change.loc[0, "pooled_share_unweighted"] == pytest.approx(member.mean())


def test_permutation_test_detects_shift_and_its_absence():
    labels = np.array([0] * 100 + [1] * 100)
    shifted = np.array(["development"] * 100 + ["held_out"] * 100)
    result = trends.period_shift_permutation_test(labels, shifted, 2, 200, 1)
    assert result["jsd_development_vs_heldout_bits"] == pytest.approx(1.0)
    assert result["permutation_p_value"] < 0.01
    mixed = np.tile(["development", "held_out"], 100)
    assert trends.period_shift_permutation_test(labels, mixed, 2, 200, 1)["permutation_p_value"] > 0.5


def test_chi_square_and_yearly_divergence(assignments):
    chi = trends.chi_square_by_year(assignments, 3)
    assert 0 <= chi["cramers_v"] <= 1 and chi["n"] == len(assignments)
    divergence = trends.yearly_divergence(trends.yearly_distribution(assignments, 3, {}))
    assert divergence.loc[0, "jsd_vs_first_year_bits"] == pytest.approx(0.0)
    assert np.isnan(divergence.loc[0, "jsd_vs_previous_year_bits"])
