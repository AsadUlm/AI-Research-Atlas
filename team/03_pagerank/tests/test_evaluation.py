"""Tests for the ranking measures, checked against brute-force definitions.

All fixtures are synthetic random vectors with a fixed seed.
"""
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
spec = importlib.util.spec_from_file_location("team3_evaluation", SRC / "evaluation.py")
ev = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = ev
spec.loader.exec_module(ev)


def brute_tau_b(x, y):
    c = d = tx = ty = 0
    for i, j in itertools.combinations(range(len(x)), 2):
        sx, sy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
        if sx == 0 and sy == 0:
            continue
        if sx == 0:
            tx += 1
        elif sy == 0:
            ty += 1
        elif sx == sy:
            c += 1
        else:
            d += 1
    return (c - d) / np.sqrt((c + d + tx) * (c + d + ty))


@pytest.mark.parametrize("seed", range(5))
def test_kendall_matches_brute_force_with_ties(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 70))
    x = rng.integers(0, 6, n)                 # heavy ties, like in-degree
    y = x + rng.normal(0, 2, n).round()
    assert ev.kendall_tau_b(x, y) == pytest.approx(brute_tau_b(x, y), abs=1e-12)


def test_count_inversions():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 10, 57)
    brute = sum(a[i] > a[j] for i, j in itertools.combinations(range(len(a)), 2))
    assert ev.count_inversions(a) == brute
    assert ev.count_inversions(np.arange(10)) == 0
    assert ev.count_inversions(np.arange(10)[::-1]) == 45


def test_spearman_known_values():
    x = np.array([1, 2, 3, 4, 5])
    assert ev.spearman(x, x ** 3) == pytest.approx(1.0)
    assert ev.spearman(x, -x) == pytest.approx(-1.0)
    assert np.isnan(ev.spearman(x, np.ones(5)))


def test_top_k_overlap_and_tie_break():
    a = np.array([5, 4, 3, 2, 1])
    b = np.array([1, 4, 3, 2, 5])
    assert ev.top_k_overlap(a, b, 2) == 0.5
    assert list(ev.top_k(np.array([1, 3, 3, 0]), 2)) == [1, 2]
    assert ev.top_k_overlap(a, b, 50) == 1.0  # k larger than n uses all nodes
