"""K-Means fitting, cluster relabelling, assignment and safe model export.

K-Means (Lloyd's algorithm, k-means++ initialisation) minimises the
within-cluster sum of squared Euclidean distances (inertia)::

    J = sum_i || x_i - mu_{c(i)} ||^2

by alternating two steps until assignments stop changing (or the centroid
shift falls below ``tol``): assign each document to its nearest centroid, then
move each centroid to the mean of its documents. Because TF-IDF rows are
L2-normalised, ``||x - mu||^2 = 1 - 2 x.mu + ||mu||^2``, so minimising Euclidean
distance is closely related to maximising cosine similarity to the centroid.

Models are saved as plain ``.npz`` arrays plus JSON (no pickle), so loading a
model file cannot execute code.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import euclidean_distances


@dataclass(frozen=True)
class KMeansSettings:
    """Hyperparameters of one K-Means run."""

    k: int
    seed: int
    n_init: int = 10
    max_iter: int = 300
    tol: float = 1e-4
    init: str = "k-means++"

    @classmethod
    def from_config(cls, kmeans_config: dict[str, Any], k: int, seed: int) -> "KMeansSettings":
        return cls(
            k=k,
            seed=seed,
            n_init=kmeans_config["n_init"],
            max_iter=kmeans_config["max_iter"],
            tol=kmeans_config["tol"],
            init=kmeans_config["init"],
        )


@dataclass
class FitResult:
    """A fitted scikit-learn model with its runtime and convergence facts."""

    model: KMeans
    settings: KMeansSettings
    fit_seconds: float

    @property
    def converged(self) -> bool:
        return int(self.model.n_iter_) < self.settings.max_iter


def fit_kmeans(matrix: sp.spmatrix, settings: KMeansSettings) -> FitResult:
    """Fit scikit-learn's ``KMeans`` with explicit, reproducible settings."""
    if matrix.shape[0] < settings.k:
        raise ValueError(f"Cannot form {settings.k} clusters from {matrix.shape[0]} documents.")
    model = KMeans(
        n_clusters=settings.k,
        init=settings.init,
        n_init=settings.n_init,
        max_iter=settings.max_iter,
        tol=settings.tol,
        random_state=settings.seed,
        algorithm="lloyd",
    )
    start = time.perf_counter()
    model.fit(matrix)
    return FitResult(model, settings, time.perf_counter() - start)


def size_order_mapping(labels: np.ndarray, k: int) -> np.ndarray:
    """Map raw K-Means labels to IDs ordered by cluster size (0 = largest).

    Ties are broken by the original label, so the mapping is deterministic.
    ``mapping[old_label] == new_label``.
    """
    counts = np.bincount(labels, minlength=k)
    order = sorted(range(k), key=lambda old: (-counts[old], old))
    mapping = np.empty(k, dtype=int)
    for new, old in enumerate(order):
        mapping[old] = new
    return mapping


def relabel_centroids(centroids: np.ndarray, mapping: np.ndarray) -> np.ndarray:
    """Reorder centroid rows so that row ``mapping[old]`` holds centroid ``old``."""
    reordered = np.empty_like(centroids)
    reordered[mapping] = centroids
    return reordered


def assign_to_centroids(matrix: sp.spmatrix, centroids: np.ndarray) -> dict[str, np.ndarray]:
    """Nearest-centroid assignment (the K-Means rule) with distances.

    Returns labels, Euclidean distance to the assigned centroid (the quantity
    K-Means minimises) and cosine similarity to that centroid.
    """
    distances = euclidean_distances(matrix, centroids)
    labels = distances.argmin(axis=1)
    assigned = distances[np.arange(len(labels)), labels]
    norms = np.linalg.norm(centroids, axis=1)
    dots = np.asarray(matrix @ centroids.T)
    row_norms = np.sqrt(np.asarray(sp.csr_matrix(matrix).multiply(matrix).sum(axis=1)).ravel())
    denominator = row_norms * norms[labels]
    cosine = np.divide(
        dots[np.arange(len(labels)), labels],
        denominator,
        out=np.zeros(len(labels)),
        where=denominator > 0,
    )
    return {"labels": labels, "distance": assigned, "cosine_similarity": cosine}


@dataclass
class ClusterModel:
    """The frozen final model: vectorizer state plus size-ordered centroids."""

    vectorizer: TfidfVectorizer
    centroids: np.ndarray
    metadata: dict[str, Any]

    @property
    def feature_names(self) -> np.ndarray:
        return self.vectorizer.get_feature_names_out()

    def predict(self, texts: list[str]) -> dict[str, np.ndarray]:
        """Vectorise texts with the frozen vocabulary and assign clusters."""
        return assign_to_centroids(self.vectorizer.transform(texts), self.centroids)


def save_model(model: ClusterModel, directory: Path, stem: str = "final_kmeans_model") -> dict[str, Path]:
    """Save centroids, IDF values and vocabulary without pickle."""
    directory.mkdir(parents=True, exist_ok=True)
    arrays_path = directory / f"{stem}.npz"
    meta_path = directory / f"{stem}.json"
    idf = getattr(model.vectorizer, "idf_", None) if model.vectorizer.use_idf else None
    np.savez_compressed(
        arrays_path,
        centroids=model.centroids.astype(np.float64),
        idf=np.asarray(idf if idf is not None else [], dtype=np.float64),
    )
    vectorizer_params = {
        key: value
        for key, value in model.vectorizer.get_params().items()
        if key not in {"preprocessor", "tokenizer", "analyzer", "dtype", "vocabulary", "stop_words"}
    }
    payload = {
        "format": "atlas_kmeans model v1 (npz arrays + JSON; no pickle)",
        "metadata": model.metadata,
        "vectorizer_params": vectorizer_params,
        "stop_words": sorted(model.vectorizer.get_stop_words() or []),
        "vocabulary": list(map(str, model.feature_names)),
    }
    meta_path.write_text(json.dumps(payload, indent=1, default=_json_default), encoding="utf-8")
    return {"arrays": arrays_path, "metadata": meta_path}


def load_model(directory: Path, stem: str = "final_kmeans_model") -> ClusterModel:
    """Rebuild a saved model. Only numeric arrays and JSON are read."""
    from .text_preprocessing import normalize_text  # local import avoids a cycle

    payload = json.loads((directory / f"{stem}.json").read_text(encoding="utf-8"))
    with np.load(directory / f"{stem}.npz", allow_pickle=False) as arrays:
        centroids = arrays["centroids"]
        idf = arrays["idf"]
    params = dict(payload["vectorizer_params"])
    params["ngram_range"] = tuple(params["ngram_range"])
    vocabulary = {term: index for index, term in enumerate(payload["vocabulary"])}
    vectorizer = TfidfVectorizer(
        **params,
        preprocessor=normalize_text,
        stop_words=payload["stop_words"],
        vocabulary=vocabulary,
        dtype=np.float64,
    )
    vectorizer.fit([" ".join(payload["vocabulary"][:1]) or "placeholder"])
    if vectorizer.use_idf:
        vectorizer.idf_ = idf
    return ClusterModel(vectorizer, centroids, payload["metadata"])


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, tuple):
        return list(value)
    return str(value)
