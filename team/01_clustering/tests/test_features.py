"""TF-IDF feature tests, including leakage prevention (synthetic data)."""

import numpy as np
import scipy.sparse as sp
from atlas_kmeans.feature_extraction import fit_features, matrix_statistics, out_of_vocabulary_rate
from atlas_kmeans.text_preprocessing import document_texts
from kmeans_synthetic import HELDOUT_ONLY_TERM, TFIDF


def test_tfidf_matrix_is_sparse_normalised_and_shaped(documents):
    features = fit_features(document_texts(documents, "combined"), TFIDF, "tfidf")
    matrix = features.matrix
    assert sp.issparse(matrix)
    assert matrix.shape == (len(documents), len(features.vectorizer.vocabulary_))
    assert matrix.shape[1] <= TFIDF["max_features"]
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)).ravel())
    assert np.allclose(norms[norms > 0], 1.0)


def test_matrix_statistics_are_consistent(documents):
    matrix = fit_features(document_texts(documents, "combined"), TFIDF, "tfidf").matrix
    stats = matrix_statistics(matrix)
    assert stats["nonzeros"] == matrix.nnz
    assert abs(stats["density"] + stats["sparsity"] - 1) < 1e-12
    assert 0 < stats["density"] < 1
    assert stats["empty_documents"] == 0


def test_vectorizer_fitted_on_training_years_does_not_leak(documents):
    train = documents[documents["year"] <= 2022]
    held = documents[documents["year"] >= 2024]
    features = fit_features(document_texts(train, "combined"), TFIDF, "tfidf")
    vocabulary_before = dict(features.vectorizer.vocabulary_)
    idf_before = features.vectorizer.idf_.copy()
    features.vectorizer.transform(document_texts(held, "combined"))
    assert HELDOUT_ONLY_TERM not in features.vectorizer.vocabulary_
    assert features.vectorizer.vocabulary_ == vocabulary_before
    assert np.array_equal(features.vectorizer.idf_, idf_before)


def test_count_weighting_has_no_idf(documents):
    features = fit_features(document_texts(documents, "combined"), TFIDF, "count")
    assert not features.vectorizer.use_idf
    assert not features.vectorizer.sublinear_tf


def test_out_of_vocabulary_rate_detects_new_terms(documents):
    train = documents[documents["year"] <= 2022]
    vectorizer = fit_features(document_texts(train, "combined"), TFIDF, "tfidf").vectorizer
    assert out_of_vocabulary_rate(["image segmentation"], vectorizer) == 0.0
    assert out_of_vocabulary_rate([f"{HELDOUT_ONLY_TERM} image"], vectorizer) == 0.5
    assert np.isnan(out_of_vocabulary_rate([""], vectorizer))
