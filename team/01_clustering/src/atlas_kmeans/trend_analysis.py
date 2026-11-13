"""Descriptive analysis of cluster shares across publication years.

All shares are *within the text-eligible sampled corpus*: each year contributes
exactly 2,858 sampled papers by design, of which only those with a usable
abstract are clustered. Shares therefore describe the composition of the
sample, not the growth of AI publishing (see the population tables for that).
The same frozen model assigns every year, so cluster IDs are comparable.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from . import evaluation as ev


def wilson_interval(count: np.ndarray, total: np.ndarray, confidence: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Wilson score interval for a binomial proportion (vectorised)."""
    count = np.asarray(count, dtype=float)
    total = np.asarray(total, dtype=float)
    z = stats.norm.ppf(0.5 + confidence / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = count / total
        denominator = 1 + z**2 / total
        centre = (p + z**2 / (2 * total)) / denominator
        half = z * np.sqrt(p * (1 - p) / total + z**2 / (4 * total**2)) / denominator
    return centre - half, centre + half


def yearly_distribution(
    assignments: pd.DataFrame, k: int, sampled_per_year: dict[int, int], confidence: float = 0.95
) -> pd.DataFrame:
    """Counts and within-year shares of each cluster, with Wilson intervals.

    The denominator (``eligible_documents``) is the number of clustered,
    text-eligible documents in that year; ``sampled_papers`` is the full
    yearly sample size, kept to show how much text is missing.
    """
    years = sorted(assignments["year"].unique())
    grid = pd.MultiIndex.from_product([years, range(k)], names=["year", "cluster_id"])
    counts = assignments.groupby(["year", "cluster_id"]).size().reindex(grid, fill_value=0)
    table = counts.rename("count").reset_index()
    totals = assignments.groupby("year").size()
    table["eligible_documents"] = table["year"].map(totals).astype(int)
    table["sampled_papers"] = table["year"].map(sampled_per_year).astype("Int64")
    table["within_year_share"] = table["count"] / table["eligible_documents"]
    low, high = wilson_interval(table["count"], table["eligible_documents"], confidence)
    table["share_ci_low"], table["share_ci_high"] = low, high
    period = assignments.drop_duplicates("year").set_index("year")["dataset_split"]
    table["dataset_split"] = table["year"].map(period)
    return table


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope of y on x (descriptive trend, no inference)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def cluster_change_table(
    assignments: pd.DataFrame, yearly: pd.DataFrame, k: int, confidence: float = 0.95
) -> pd.DataFrame:
    """Per-cluster change in share, development vs held-out and first vs last year.

    ``direction`` is descriptive: it reports whether the 95% interval of the
    held-out minus development share difference excludes zero. With many
    clusters, some such differences are expected by chance alone.
    """
    z = stats.norm.ppf(0.5 + confidence / 2)
    first, last = yearly["year"].min(), yearly["year"].max()
    dev = assignments[assignments["dataset_split"] == "development"]
    held = assignments[assignments["dataset_split"] == "held_out"]
    weights = assignments["sampling_weight"].to_numpy(dtype=float)
    rows = []
    for cluster_id in range(k):
        part = yearly[yearly["cluster_id"] == cluster_id]
        share = part.set_index("year")["within_year_share"]
        member = (assignments["cluster_id"] == cluster_id).to_numpy()
        p_dev = (dev["cluster_id"] == cluster_id).mean() if len(dev) else np.nan
        p_held = (held["cluster_id"] == cluster_id).mean() if len(held) else np.nan
        se = np.sqrt(p_dev * (1 - p_dev) / max(len(dev), 1) + p_held * (1 - p_held) / max(len(held), 1))
        diff = p_held - p_dev
        low, high = diff - z * se, diff + z * se
        direction = "higher in 2024-2025" if low > 0 else "lower in 2024-2025" if high < 0 else "no clear difference"
        rows.append({
            "cluster_id": cluster_id,
            f"share_{first}": share.get(first, np.nan),
            f"share_{last}": share.get(last, np.nan),
            "change_first_to_last_pp": 100 * (share.get(last, np.nan) - share.get(first, np.nan)),
            "slope_pp_per_year": 100 * ols_slope(share.index.to_numpy(), share.to_numpy()),
            "development_share": p_dev,
            "heldout_share": p_held,
            "heldout_minus_development_pp": 100 * diff,
            "difference_ci_low_pp": 100 * low,
            "difference_ci_high_pp": 100 * high,
            "direction": direction,
            "pooled_share_unweighted": float(member.mean()),
            "pooled_share_weighted": float((weights * member).sum() / weights.sum()),
        })
    return pd.DataFrame(rows)


def chi_square_by_year(assignments: pd.DataFrame, k: int) -> dict[str, float]:
    """Chi-square test of homogeneity (cluster x year) with Cramer's V.

    With ~15,000 documents even small composition differences are
    "significant"; Cramer's V is the effect size to read.
    """
    table = pd.crosstab(assignments["cluster_id"], assignments["year"]).reindex(range(k), fill_value=0)
    table = table.loc[table.sum(axis=1) > 0]
    chi2, p_value, dof, _ = stats.chi2_contingency(table.to_numpy())
    n = table.to_numpy().sum()
    cramers_v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"chi2": float(chi2), "dof": int(dof), "p_value": float(p_value), "cramers_v": float(cramers_v), "n": int(n)}


def period_shift_permutation_test(
    labels: np.ndarray, period: np.ndarray, k: int, permutations: int, seed: int
) -> dict[str, float]:
    """Jensen-Shannon divergence between the two periods, with a permutation null.

    The null distribution shuffles period labels across documents, i.e. the
    divergence expected from sampling noise alone if both periods had the same
    cluster composition.
    """
    labels = np.asarray(labels)
    is_held = np.asarray(period) == "held_out"

    def divergence(mask: np.ndarray) -> float:
        return ev.js_divergence(ev.distribution(labels[~mask], k), ev.distribution(labels[mask], k))

    observed = divergence(is_held)
    rng = np.random.default_rng(seed)
    null = np.array([divergence(rng.permutation(is_held)) for _ in range(permutations)])
    return {
        "jsd_development_vs_heldout_bits": observed,
        "null_jsd_mean": float(null.mean()),
        "null_jsd_p95": float(np.percentile(null, 95)),
        "permutation_p_value": float((1 + (null >= observed).sum()) / (1 + permutations)),
        "permutations": int(permutations),
    }


def yearly_divergence(yearly: pd.DataFrame) -> pd.DataFrame:
    """JSD of each year's cluster distribution against the first and the previous year."""
    pivot = yearly.pivot(index="year", columns="cluster_id", values="within_year_share").sort_index()
    years = pivot.index.to_list()
    rows = []
    for position, year in enumerate(years):
        rows.append({
            "year": int(year),
            "jsd_vs_first_year_bits": ev.js_divergence(pivot.loc[years[0]], pivot.loc[year]),
            "jsd_vs_previous_year_bits": ev.js_divergence(pivot.loc[years[position - 1]], pivot.loc[year])
            if position else np.nan,
        })
    return pd.DataFrame(rows)


def eligibility_by_year(papers: pd.DataFrame) -> pd.DataFrame:
    """Sampled papers, text-eligible papers and eligibility rate per year."""
    table = papers.groupby("year")["clustering_eligible"].agg(eligible="sum", sampled="size").reset_index()
    table["eligible_share"] = table["eligible"] / table["sampled"]
    table["not_eligible"] = table["sampled"] - table["eligible"]
    return table


def summarize_trends(chi: dict[str, Any], shift: dict[str, Any]) -> dict[str, Any]:
    """Combine omnibus results into one JSON-ready dictionary."""
    return {"cluster_by_year_chi_square": chi, "development_vs_heldout_shift": shift}
