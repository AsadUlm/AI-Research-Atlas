"""K-Means fitting, relabelling, assignment and model persistence (synthetic data)."""

import numpy as np
import pytest
from atlas_kmeans.clustering import (
    ClusterModel,
    KMeansSettings,
    assign_to_centroids,
    fit_kmeans,
    load_model,
    relabel_centroids,
    save_model,
    size_order_mapping,
)
from atlas_kmeans.feature_extraction import fit_features
from atlas_kmeans.text_preprocessing import document_texts
from kmeans_synthetic import TFIDF


@pytest.fixture
def features(documents):
    return fit_features(document_texts(documents, "combined"), TFIDF, "tfidf")


def test_fixed_seed_is_deterministic(features):
    settings = KMeansSettings(k=3, seed=7, n_init=3)
    first, second = fit_kmeans(features.matrix, settings), fit_kmeans(features.matrix, settings)
    assert np.array_equal(first.model.labels_, second.model.labels_)
    assert np.allclose(first.model.cluster_centers_, second.model.cluster_centers_)
    assert first.converged


def test_synthetic_themes_are_recovered(documents, features):
    from atlas_kmeans.evaluation import ari

    labels = fit_kmeans(features.matrix, KMeansSettings(k=3, seed=1, n_init=5)).model.labels_
    assert ari(labels, documents["theme"]) > 0.9


def test_size_order_mapping_puts_largest_first_and_breaks_ties():
    labels = np.array([2, 2, 2, 0, 1, 1, 0])  # sizes: 0->2, 1->2, 2->3
    mapping = size_order_mapping(labels, 3)
    assert mapping.tolist() == [1, 2, 0]


def test_relabelled_centroids_reproduce_kmeans_assignments(features):
    fit = fit_kmeans(features.matrix, KMeansSettings(k=3, seed=3, n_init=3))
    mapping = size_order_mapping(fit.model.labels_, 3)
    centroids = relabel_centroids(fit.model.cluster_centers_, mapping)
    assigned = assign_to_centroids(features.matrix, centroids)
    assert np.array_equal(assigned["labels"], mapping[fit.model.labels_])
    assert np.all(np.diff(np.bincount(assigned["labels"])) <= 0)
    assert np.all((assigned["cosine_similarity"] >= 0) & (assigned["cosine_similarity"] <= 1 + 1e-9))
    assert np.all(assigned["distance"] >= 0)


def test_too_many_clusters_raise(features):
    with pytest.raises(ValueError, match="Cannot form"):
        fit_kmeans(features.matrix[:2], KMeansSettings(k=3, seed=1))


def test_model_round_trip_without_pickle(tmp_path, documents, features):
    fit = fit_kmeans(features.matrix, KMeansSettings(k=3, seed=3, n_init=2))
    model = ClusterModel(features.vectorizer, fit.model.cluster_centers_, {"k": 3})
    texts = document_texts(documents, "combined")
    expected = model.predict(texts)
    save_model(model, tmp_path)
    with np.load(tmp_path / "final_kmeans_model.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"centroids", "idf"}
    restored = load_model(tmp_path)
    result = restored.predict(texts)
    assert np.array_equal(result["labels"], expected["labels"])
    assert np.allclose(result["distance"], expected["distance"])
    assert restored.metadata == {"k": 3}
