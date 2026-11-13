"""Internal and external evaluation measures for clusterings.

None of these is an accuracy: K-Means is unsupervised and there are no true
labels. OpenAlex topics are used only as external *context* (NMI), never as
ground truth.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def sample_indices(n: int, size: int, seed: int) -> np.ndarray:
    """Fixed, sorted evaluation sample of ``min(n, size)`` row indices."""
    if n <= size:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False))


def silhouette(matrix: sp.spmatrix, labels: np.ndarray, indices: np.ndarray, metric: str = "cosine") -> float:
    """Silhouette score on a fixed sample; NaN when it is undefined.

    The silhouette needs at least two clusters and fewer clusters than
    documents in the sample; otherwise NaN is returned instead of raising.
    """
    labels = np.asarray(labels)[indices]
    n_labels = len(np.unique(labels))
    if n_labels < 2 or n_labels >= len(labels):
        return float("nan")
    return float(silhouette_score(matrix[indices], labels, metric=metric))


def ari(labels_a: np.ndarray, labels_b: np.ndarray) -> float:
    """Adjusted Rand Index between two labelings of the same documents."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label sets must describe the same documents.")
    return float(adjusted_rand_score(labels_a, labels_b))


def pairwise_ari(label_sets: dict[Any, np.ndarray]) -> pd.DataFrame:
    """Adjusted Rand Index for every pair of labelings of the same documents.

    ARI compares partitions, not label numbers, so permuted cluster IDs across
    runs do not matter. 1 = identical partitions, about 0 = chance agreement.
    """
    rows = [
        {"run_a": name_a, "run_b": name_b, "ari": ari(a, b)}
        for (name_a, a), (name_b, b) in itertools.combinations(label_sets.items(), 2)
    ]
    return pd.DataFrame(rows, columns=["run_a", "run_b", "ari"])


def summarize(values: pd.Series | np.ndarray) -> dict[str, float]:
    """Mean, sample standard deviation, min and count."""
    values = pd.Series(values, dtype=float).dropna()
    return {
        "mean": float(values.mean()) if len(values) else float("nan"),
        "sd": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
        "min": float(values.min()) if len(values) else float("nan"),
        "n": int(len(values)),
    }


def cluster_size_stats(labels: np.ndarray, k: int, small_share: float = 0.01) -> dict[str, float]:
    """Cluster size distribution: smallest, largest, imbalance, near-empty."""
    counts = np.bincount(np.asarray(labels), minlength=k)
    total = counts.sum()
    shares = counts / total if total else counts.astype(float)
    smallest = int(counts.min())
    return {
        "min_cluster_size": smallest,
        "max_cluster_size": int(counts.max()),
        "min_cluster_share": float(shares.min()),
        "max_cluster_share": float(shares.max()),
        "size_ratio_max_to_min": float(counts.max() / smallest) if smallest else math.inf,
        "n_clusters_below_small_share": int((shares < small_share).sum()),
        "n_empty_clusters": int((counts == 0).sum()),
    }


def random_uniform_labels(n: int, k: int, seed: int) -> np.ndarray:
    """Sanity-check baseline: every document gets a uniformly random cluster."""
    return np.random.default_rng(seed).integers(0, k, size=n)


def permuted_labels(labels: np.ndarray, seed: int) -> np.ndarray:
    """Size-matched baseline: shuffle K-Means labels, keeping cluster sizes."""
    return np.random.default_rng(seed).permutation(np.asarray(labels))


def topic_agreement(labels: np.ndarray, topics: pd.Series | np.ndarray) -> float:
    """NMI between clusters and OpenAlex primary topics (context, not truth).

    Documents without a primary topic are ignored.
    """
    topics = pd.Series(np.asarray(topics), dtype=str)
    keep = (topics != "").to_numpy()
    if keep.sum() < 2:
        return float("nan")
    return float(normalized_mutual_info_score(topics[keep], np.asarray(labels)[keep]))


def mean_inertia(model: Any, matrix: sp.spmatrix) -> float:
    """Mean squared Euclidean distance to the nearest centroid (per document).

    Dividing by the number of documents makes training and validation
    values comparable; it does not make different feature spaces comparable.
    """
    return float(-model.score(matrix) / matrix.shape[0])


def distribution(labels: np.ndarray, k: int) -> np.ndarray:
    """Cluster shares (sum to 1) over ``k`` clusters."""
    counts = np.bincount(np.asarray(labels), minlength=k).astype(float)
    return counts / counts.sum() if counts.sum() else counts


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Jensen-Shannon divergence in bits (0 = identical, 1 = disjoint)."""
    return float(jensenshannon(np.asarray(p, float), np.asarray(q, float), base=2) ** 2)
