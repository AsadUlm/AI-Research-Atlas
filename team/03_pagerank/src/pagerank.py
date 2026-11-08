"""PageRank by power iteration on a sparse citation graph.

Follows "PageRank: The Complete Algorithm" (lecture 11, page 40):

    r_old = 1/N
    repeat:
        r'_j  = sum over i -> j of  beta * r_old_i / d_i     (0 if j has no in-links)
        S     = sum_j r'_j
        r_new = r' + (1 - S) / N                              (re-insert leaked mass)
    until  ||r_new - r_old||_1 < eps                          (page 17)

- beta is the damping factor (slides: "beta", typically 0.8-0.9; page 32).
- Only the sparse edge list is used, never the dense Google matrix A
  (pages 36-39). M is implicit: column i holds 1/d_i in each row j with i -> j.
- Dead ends (papers citing nothing in the graph) leak their mass; the
  (1 - S)/N step spreads it evenly, which is the same as letting a dead end
  teleport to every node. Spider traps are handled by the teleport term.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PageRankResult:
    scores: np.ndarray
    iterations: int
    l1_change: float
    beta: float
    eps: float


def pagerank(src: np.ndarray, dst: np.ndarray, n: int, beta: float = 0.85,
             eps: float = 1e-10, max_iter: int = 1000) -> PageRankResult:
    """Return PageRank scores (summing to 1) for edges ``src[k] -> dst[k]``."""
    if not 0 < beta < 1:
        raise ValueError("beta must be strictly between 0 and 1")
    if n == 0:
        return PageRankResult(np.array([]), 0, 0.0, beta, eps)
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    out_degree = np.bincount(src, minlength=n).astype(float)
    weight = beta / out_degree[src]          # beta * M_ji for each edge i -> j

    r_old = np.full(n, 1.0 / n)
    for iteration in range(1, max_iter + 1):
        r_new = np.bincount(dst, weights=weight * r_old[src], minlength=n)
        r_new += (1.0 - r_new.sum()) / n     # re-insert leaked PageRank
        change = float(np.abs(r_new - r_old).sum())
        r_old = r_new
        if change < eps:
            return PageRankResult(r_new, iteration, change, beta, eps)
    raise RuntimeError(f"PageRank did not converge in {max_iter} iterations (L1 change {change:.3g})")
