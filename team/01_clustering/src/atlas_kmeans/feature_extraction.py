"""TF-IDF (and raw-count) feature extraction with scikit-learn.

Matrices stay sparse (CSR). Nothing here converts a full document matrix to a
dense array. The vectorizer is always fitted on the permitted training texts
and only *applied* (``transform``) to later texts, which prevents vocabulary or
IDF leakage from validation and held-out years.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from .text_preprocessing import TOKEN_PATTERN, build_stop_words, normalize_text

WEIGHTINGS = ("tfidf", "count")


@dataclass
class FeatureSet:
    """A fitted vectorizer and the matrix of the texts it was fitted on."""

    vectorizer: TfidfVectorizer
    matrix: sp.csr_matrix
    fit_seconds: float


def build_vectorizer(tfidf_config: dict[str, Any], weighting: str = "tfidf") -> TfidfVectorizer:
    """Create an unfitted vectorizer from the configuration.

    ``weighting="count"`` gives L2-normalised raw term counts (no IDF, no
    sublinear scaling): the controlled comparison for the value of IDF.
    """
    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, not {weighting!r}")
    extra = (
        tfidf_config.get("boilerplate_stop_words", [])
        if tfidf_config.get("use_boilerplate_stop_words", True)
        else []
    )
    is_tfidf = weighting == "tfidf"
    return TfidfVectorizer(
        preprocessor=normalize_text,
        token_pattern=TOKEN_PATTERN,
        stop_words=build_stop_words(extra),
        ngram_range=tuple(tfidf_config["ngram_range"]),
        min_df=tfidf_config["min_df"],
        max_df=tfidf_config["max_df"],
        max_features=tfidf_config["max_features"],
        use_idf=is_tfidf,
        smooth_idf=True,
        sublinear_tf=bool(tfidf_config["sublinear_tf"]) and is_tfidf,
        norm=tfidf_config["norm"],
        dtype=np.float64,
    )


def fit_features(texts: list[str], tfidf_config: dict[str, Any], weighting: str) -> FeatureSet:
    """Fit a vectorizer on ``texts`` (training texts only) and return the matrix."""
    vectorizer = build_vectorizer(tfidf_config, weighting)
    start = time.perf_counter()
    matrix = vectorizer.fit_transform(texts).tocsr()
    return FeatureSet(vectorizer, matrix, time.perf_counter() - start)


def matrix_statistics(matrix: sp.spmatrix) -> dict[str, float | int]:
    """Shape, sparsity and memory footprint of a sparse document-term matrix."""
    matrix = sp.csr_matrix(matrix)
    n_docs, n_features = matrix.shape
    cells = max(n_docs * n_features, 1)
    nnz_per_doc = np.diff(matrix.indptr)
    sparse_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    return {
        "n_documents": int(n_docs),
        "n_features": int(n_features),
        "nonzeros": int(matrix.nnz),
        "density": float(matrix.nnz / cells),
        "sparsity": float(1 - matrix.nnz / cells),
        "mean_nonzeros_per_document": float(nnz_per_doc.mean()) if n_docs else 0.0,
        "empty_documents": int((nnz_per_doc == 0).sum()),
        "sparse_memory_mb": round(sparse_bytes / 2**20, 3),
        "dense_equivalent_memory_mb": round(cells * matrix.dtype.itemsize / 2**20, 1),
    }


def out_of_vocabulary_rate(texts: list[str], vectorizer: TfidfVectorizer) -> float:
    """Share of (stop-word-filtered) unigram tokens absent from the vocabulary.

    Measured on fitted-vocabulary terms only; it describes vocabulary drift
    between the fitting period and later texts.
    """
    analyzer = vectorizer.build_analyzer()
    vocabulary = vectorizer.vocabulary_
    total = missing = 0
    for text in texts:
        for gram in analyzer(text):
            if " " in gram:
                continue
            total += 1
            missing += gram not in vocabulary
    return missing / total if total else float("nan")


def document_frequency_table(matrix: sp.spmatrix, feature_names: np.ndarray, top: int = 30) -> list[dict[str, Any]]:
    """Most frequent terms by document frequency (share of documents)."""
    binary = sp.csr_matrix(matrix, copy=True)
    binary.data[:] = 1
    df = np.asarray(binary.sum(axis=0)).ravel() / max(matrix.shape[0], 1)
    order = np.argsort(-df, kind="stable")[:top]
    return [{"term": str(feature_names[i]), "document_share": round(float(df[i]), 4)} for i in order]
