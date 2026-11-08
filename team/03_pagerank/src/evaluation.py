"""Ranking comparison measures, written with numpy only (no scipy).

- Spearman's rho: Pearson correlation of average ranks (ties share a rank).
- Kendall's tau-b: corrects for ties, which matter here because many papers
  share the same in-degree. Discordant pairs are counted as inversions with a
  vectorised merge sort, O(n log^2 n), so it scales to million-node graphs.
- Top-K overlap: |top-K(a) ∩ top-K(b)| / K. Ties at the boundary are broken by
  node order (paper_id order in the graph), so the result is deterministic.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def average_ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank(method="average").to_numpy()


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    rx, ry = average_ranks(x), average_ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def _dense_rank(x: np.ndarray) -> np.ndarray:
    return np.unique(x, return_inverse=True)[1].astype(np.int64)


def _tied_pairs(*columns: np.ndarray) -> int:
    counts = pd.DataFrame({i: c for i, c in enumerate(columns)}).value_counts().to_numpy()
    return int((counts * (counts - 1) // 2).sum())


def count_inversions(a: np.ndarray) -> int:
    """Number of pairs i < j with a[i] > a[j] (strictly), for integer a >= 0."""
    a = np.asarray(a, dtype=np.int64).copy()
    n = len(a)
    if n < 2:
        return 0
    base = int(a.max()) + 1
    idx = np.arange(n)
    total, width = 0, 1
    while width < n:
        block = idx // (2 * width)
        is_right = (idx % (2 * width)) >= width
        key = block * base + a                   # blocks stay apart after sorting
        left = key[~is_right]                    # each left half is already sorted
        right = key[is_right]
        left_end = np.searchsorted(left, (block[is_right] + 1) * base, side="left")
        total += int((left_end - np.searchsorted(left, right, side="right")).sum())
        a = np.sort(key) - block * base          # merge every pair of halves
        width *= 2
    return total


def kendall_tau_b(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x), np.asarray(y)
    n = len(x)
    if n < 2:
        return float("nan")
    rx, ry = _dense_rank(x), _dense_rank(y)
    order = np.lexsort((ry, rx))                 # sort by x, then y
    discordant = count_inversions(ry[order])
    n0 = n * (n - 1) // 2
    n1, n2, n3 = _tied_pairs(rx), _tied_pairs(ry), _tied_pairs(rx, ry)
    denom = np.sqrt(float(n0 - n1) * float(n0 - n2))
    if denom == 0:
        return float("nan")
    return float((n0 - n1 - n2 + n3 - 2 * discordant) / denom)


def top_k(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k highest scores; ties broken by lower index first."""
    order = np.lexsort((np.arange(len(scores)), -np.asarray(scores, dtype=float)))
    return order[:k]


def top_k_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    k = min(k, len(a))
    if k == 0:
        return float("nan")
    return len(np.intersect1d(top_k(a, k), top_k(b, k))) / k
