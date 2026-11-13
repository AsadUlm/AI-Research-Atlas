"""Evaluation measure tests (synthetic data).

Named ``test_clustering_evaluation.py`` (not ``test_evaluation.py``) so it does
not clash with Team Member 3's test module of that name in a project-wide run.
"""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from atlas_kmeans import evaluation as ev
from atlas_kmeans.experiments import select_configuration
from sklearn.metrics import adjusted_rand_score


def _two_blobs() -> tuple[sp.csr_matrix, np.ndarray]:
    rows = [[1, 0.05, 0], [0.95, 0.1, 0], [1, 0, 0.05], [0, 1, 0.05], [0.05, 0.95, 0], [0, 1, 0.1]]
    return sp.csr_matrix(np.array(rows)), np.array([0, 0, 0, 1, 1, 1])


def test_silhouette_is_high_for_separated_clusters():
    matrix, labels = _two_blobs()
    assert ev.silhouette(matrix, labels, np.arange(6)) > 0.8


@pytest.mark.parametrize("labels", [np.zeros(6, int), np.arange(6)])
def test_silhouette_undefined_cases_return_nan(labels):
    matrix, _ = _two_blobs()
    assert np.isnan(ev.silhouette(matrix, labels, np.arange(6)))


def test_silhouette_uses_only_the_sample():
    matrix, labels = _two_blobs()
    assert np.isnan(ev.silhouette(matrix, labels, np.array([0, 1, 2])))  # one cluster in sample


def test_sample_indices_are_reproducible_sorted_and_bounded():
    a, b = ev.sample_indices(100, 10, 5), ev.sample_indices(100, 10, 5)
    assert np.array_equal(a, b) and np.all(np.diff(a) > 0) and len(a) == 10
    assert np.array_equal(ev.sample_indices(4, 10, 5), np.arange(4))


def test_ari_ignores_label_permutation():
    labels = np.array([0, 0, 1, 1, 2, 2])
    permuted = np.array([2, 2, 0, 0, 1, 1])
    table = ev.pairwise_ari({"a": labels, "b": permuted, "c": np.array([0, 1, 0, 1, 0, 1])})
    assert table.loc[0, "ari"] == pytest.approx(1.0)
    assert len(table) == 3
    assert table.loc[1, "ari"] == pytest.approx(adjusted_rand_score(labels, [0, 1, 0, 1, 0, 1]))


def test_ari_rejects_different_lengths():
    with pytest.raises(ValueError):
        ev.ari(np.array([0, 1]), np.array([0, 1, 1]))


def test_cluster_size_stats():
    stats = ev.cluster_size_stats(np.array([0, 0, 0, 1]), k=3)
    assert stats["min_cluster_size"] == 0 and stats["max_cluster_size"] == 3
    assert stats["n_empty_clusters"] == 1 and stats["size_ratio_max_to_min"] == float("inf")
    assert stats["max_cluster_share"] == pytest.approx(0.75)


def test_baselines_are_reproducible_and_size_matched():
    labels = np.array([0, 0, 0, 1, 2, 2])
    assert np.array_equal(ev.random_uniform_labels(50, 4, 3), ev.random_uniform_labels(50, 4, 3))
    shuffled = ev.permuted_labels(labels, 3)
    assert np.array_equal(np.bincount(shuffled), np.bincount(labels))


def test_topic_agreement_ignores_missing_topics():
    labels = np.array([0, 0, 1, 1, 1])
    topics = np.array(["A", "A", "B", "B", ""])
    assert ev.topic_agreement(labels, topics) == pytest.approx(1.0)


def test_js_divergence_bounds():
    assert ev.js_divergence([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert ev.js_divergence([1, 0], [0, 1]) == pytest.approx(1.0)


def _grid_summary(seed_ari: dict[int, float], sil: dict[int, tuple[float, float]]) -> pd.DataFrame:
    rows = []
    for rep, factor in (("primary", 1.0), ("alt", 0.5)):
        for k in sorted(sil):
            rows.append({"representation": rep, "k": k, "silhouette_val_mean": sil[k][0], "silhouette_val_sd": sil[k][1],
                         "min_cluster_share_median": 0.05, "seed_ari_mean": seed_ari[k] * factor,
                         "nmi_val_primary_topic_mean": 0.3 * factor, "train_empty_document_share": 0.0})
    return pd.DataFrame(rows)


SELECTION_CONFIG = {
    "primary_representation": "primary",
    "selection": {"max_interpretable_k": 20, "min_cluster_share": 0.01, "min_mean_seed_ari": 0.5,
                  "rule": "r", "representation_rule": "r"},
}


def test_selection_rule_prefers_smallest_k_within_one_sd():
    summary = _grid_summary({5: 0.4, 10: 0.7, 15: 0.7, 20: 0.7, 30: 0.9},
                            {5: (0.05, 0.01), 10: (0.019, 0.001), 15: (0.0195, 0.001), 20: (0.02, 0.001),
                             30: (0.03, 0.001)})
    table, decision = select_configuration(summary, SELECTION_CONFIG)
    assert decision["representation"] == "primary"
    assert decision["admissible_k"] == [10, 15, 20]  # 5 fails ARI, 30 exceeds max K
    assert decision["best_silhouette_k"] == 20
    assert decision["selected_k"] == 10  # 0.019 >= 0.02 - 0.001
    assert table["selected"].sum() == 1
    assert decision["held_out_data_used"] is False


def test_selection_rule_falls_back_when_nothing_is_admissible():
    summary = _grid_summary({5: 0.3, 10: 0.45}, {5: (0.01, 0.001), 10: (0.02, 0.001)})
    _, decision = select_configuration(summary, SELECTION_CONFIG)
    assert decision["no_admissible_k_fallback"] and decision["selected_k"] == 10
