"""Statistical helpers for the Phase 2.1 audit (pure functions, unit-tested).

Nothing here fits a model. The functions work on stored cluster assignments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def jaccard_matrix(labels_a: np.ndarray, labels_b: np.ndarray) -> pd.DataFrame:
    """Jaccard overlap of every cluster in A with every cluster in B (same documents)."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label arrays must describe the same documents.")
    table = pd.crosstab(pd.Series(labels_a, name="a"), pd.Series(labels_b, name="b"))
    inter = table.to_numpy(dtype=float)
    union = inter.sum(axis=1, keepdims=True) + inter.sum(axis=0, keepdims=True) - inter
    return pd.DataFrame(inter / union, index=table.index, columns=table.columns)


def match_cluster(labels_a: np.ndarray, labels_b: np.ndarray, cluster: int, precision_floor: float = 0.5) -> dict:
    """Relate one cluster of partition A to partition B by shared membership.

    Returns the best single B cluster (highest Jaccard) and the best *union* of
    B clusters whose members come mostly (> ``precision_floor``) from the A
    cluster, which captures the case where the A cluster splits.
    """
    in_a = np.asarray(labels_a) == cluster
    labels_b = np.asarray(labels_b)
    best, best_j = None, -1.0
    union_members = np.zeros(len(labels_b), dtype=bool)
    parts = []
    for b in np.unique(labels_b):
        in_b = labels_b == b
        inter = (in_a & in_b).sum()
        j = inter / (in_a | in_b).sum()
        if j > best_j:
            best, best_j = int(b), float(j)
        if in_b.sum() and inter / in_b.sum() > precision_floor:
            union_members |= in_b
            parts.append(int(b))
    in_best = labels_b == best
    union_j = (in_a & union_members).sum() / (in_a | union_members).sum() if parts else 0.0
    return {
        "best_cluster": best,
        "best_jaccard": best_j,
        "recall_of_baseline_cluster": float((in_a & in_best).sum() / in_a.sum()),
        "precision_of_matched_cluster": float((in_a & in_best).sum() / in_best.sum()),
        "union_clusters": parts,
        "union_jaccard": float(union_j),
        "best_members": in_best,
        "union_members": union_members,
    }


def share_by_year(member: np.ndarray, years: np.ndarray) -> pd.Series:
    """Within-year share of documents for which ``member`` is true."""
    return pd.Series(np.asarray(member, dtype=float)).groupby(np.asarray(years)).mean()


def bootstrap_year_shares(
    labels: np.ndarray, years: np.ndarray, k: int, repetitions: int, seed: int
) -> dict[int, np.ndarray]:
    """Stratified-by-year document bootstrap of cluster shares.

    Resampling a year's documents with replacement and counting clusters is a
    multinomial draw with the observed proportions, so that is what is drawn.
    Returns ``{year: array(repetitions, k)}`` of resampled within-year shares.
    The model is held fixed: this reflects document-sampling variability only.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for year in np.unique(years):
        counts = np.bincount(np.asarray(labels)[np.asarray(years) == year], minlength=k)
        n = counts.sum()
        out[int(year)] = rng.multinomial(n, counts / n, size=repetitions) / n
    return out


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap replicates."""
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


def two_proportion_p_value(count_a: int, n_a: int, count_b: int, n_b: int) -> float:
    """Two-sided pooled z-test for equal proportions (independent samples)."""
    pooled = (count_a + count_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    if se == 0:
        return 1.0
    z = (count_a / n_a - count_b / n_b) / se
    return float(2 * stats.norm.sf(abs(z)))


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (false-discovery-rate control)."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty_like(p)
    out[order] = np.clip(adjusted, 0, 1)
    return out


def standardized_share(member: np.ndarray, strata: np.ndarray, weights: pd.Series) -> float:
    """Direct standardisation: stratum-specific shares averaged with fixed weights.

    Strata absent from this group contribute nothing and the remaining weights
    are renormalised.
    """
    frame = pd.DataFrame({"m": np.asarray(member, dtype=float), "s": np.asarray(strata)})
    means = frame.groupby("s")["m"].mean()
    w = weights.reindex(means.index).fillna(0.0)
    return float((means * w).sum() / w.sum()) if w.sum() else float("nan")
