"""Tests for PageRank, checked against the worked examples in lecture 11.

All fixtures are synthetic: the slides' toy graphs and small random graphs.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
spec = importlib.util.spec_from_file_location("team3_pagerank", SRC / "pagerank.py")
pr = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pr
spec.loader.exec_module(pr)

Y, A, M = 0, 1, 2


def dense_google_pagerank(src, dst, n, beta):
    """Reference: dense Google matrix with dead ends teleporting uniformly."""
    G = np.zeros((n, n))
    out = np.bincount(src, minlength=n)
    for i, j in zip(src, dst):
        G[j, i] += 1 / out[i]
    G[:, out == 0] = 1 / n
    A_ = beta * G + (1 - beta) / n
    vals, vecs = np.linalg.eig(A_)
    v = np.real(vecs[:, np.argmax(np.real(vals))])
    return v / v.sum()


def test_flow_example_page_18():
    # y->y, y->a, a->y, a->m, m->a; no teleport needed, limit (6/15, 6/15, 3/15).
    src = np.array([Y, Y, A, A, M])
    dst = np.array([Y, A, Y, M, A])
    res = pr.pagerank(src, dst, 3, beta=0.999999, eps=1e-13)
    assert np.allclose(res.scores, [6 / 15, 6 / 15, 3 / 15], atol=1e-5)


def test_spider_trap_with_teleport_page_33():
    # y->y, y->a, a->y, a->m, m->m (spider trap); beta = 0.8 gives (7/33, 5/33, 21/33).
    src = np.array([Y, Y, A, A, M])
    dst = np.array([Y, A, Y, M, M])
    res = pr.pagerank(src, dst, 3, beta=0.8, eps=1e-14)
    assert np.allclose(res.scores, [7 / 33, 5 / 33, 21 / 33], atol=1e-10)


def test_dead_end_mass_is_reinserted_page_40():
    # m is a dead end; scores must still sum to 1.
    src = np.array([Y, Y, A])
    dst = np.array([Y, A, M])
    res = pr.pagerank(src, dst, 3, beta=0.8)
    assert abs(res.scores.sum() - 1) < 1e-12
    assert np.allclose(res.scores, dense_google_pagerank(src, dst, 3, 0.8), atol=1e-9)


@pytest.mark.parametrize("beta", [0.5, 0.85, 0.95])
def test_matches_dense_reference_on_random_graphs(beta):
    rng = np.random.default_rng(42)
    n = 40
    src = rng.integers(0, n, 120)
    dst = rng.integers(0, n, 120)
    keep = src != dst
    src, dst = src[keep], dst[keep]
    res = pr.pagerank(src, dst, n, beta=beta, eps=1e-13)
    assert np.allclose(res.scores, dense_google_pagerank(src, dst, n, beta), atol=1e-9)
    assert res.iterations > 1 and res.l1_change < 1e-13


def test_uncited_paper_gets_only_teleport_share():
    # Isolated paper and a paper nobody cites get the minimum score.
    src = np.array([0, 1])
    dst = np.array([1, 2])
    res = pr.pagerank(src, dst, 4, beta=0.85)
    assert res.scores[3] == pytest.approx(res.scores[0])
    assert res.scores[2] > res.scores[1] > res.scores[0]


def test_invalid_beta():
    with pytest.raises(ValueError):
        pr.pagerank(np.array([0]), np.array([1]), 2, beta=1.0)
