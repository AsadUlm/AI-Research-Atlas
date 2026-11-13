"""Describe the final clusters for human interpretation.

Representative papers are the development-period papers with the highest
cosine similarity to their cluster centroid, never the most cited ones.
OpenAlex topics are external context for naming, not ground truth.
Suggested names come from ``config/cluster_labels.json``, which is written by
a person (or drafted by AI and marked for review) after reading these tables.
They are only used if the file's fingerprint matches the current model.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

LABEL_STATUS_REVIEW = "draft interpretation - requires human review"
LABEL_STATUS_MISSING = "no reviewed label for this model - see top terms"


def top_terms(centroids: np.ndarray, feature_names: np.ndarray, n_terms: int) -> pd.DataFrame:
    """Highest-weight terms of each centroid (long format)."""
    rows = []
    for cluster_id, centroid in enumerate(centroids):
        order = np.argsort(-centroid, kind="stable")[:n_terms]
        rows.extend(
            {"cluster_id": cluster_id, "rank": rank + 1, "term": str(feature_names[i]),
             "centroid_weight": float(centroid[i])}
            for rank, i in enumerate(order)
        )
    return pd.DataFrame(rows)


def representative_papers(assignments: pd.DataFrame, n_representative: int, n_outliers: int) -> pd.DataFrame:
    """Closest development papers to each centroid, and the farthest papers overall.

    ``assignments`` needs paper_id, year, title, cluster_id, dataset_split and
    cosine_similarity_to_centroid.
    """
    columns = ["cluster_id", "role", "rank", "paper_id", "year", "dataset_split",
               "cosine_similarity_to_centroid", "title"]
    frames = []
    for cluster_id, members in assignments.groupby("cluster_id"):
        dev = members[members["dataset_split"] == "development"]
        closest = dev.nlargest(n_representative, "cosine_similarity_to_centroid")
        farthest = members.nsmallest(n_outliers, "cosine_similarity_to_centroid")
        for role, chosen in (("representative", closest), ("far_from_centroid", farthest)):
            frames.append(chosen.assign(cluster_id=cluster_id, role=role,
                                        rank=np.arange(1, len(chosen) + 1)))
    return pd.concat(frames, ignore_index=True)[columns]


def topic_distribution(assignments: pd.DataFrame, n_topics: int) -> pd.DataFrame:
    """Most common OpenAlex primary topics within each cluster."""
    labelled = assignments[assignments["primary_topic"] != ""]
    counts = labelled.groupby(["cluster_id", "primary_topic"]).size().rename("count").reset_index()
    counts["share_of_cluster"] = counts["count"] / counts.groupby("cluster_id")["count"].transform("sum")
    counts = counts.sort_values(["cluster_id", "count", "primary_topic"], ascending=[True, False, True])
    counts["rank"] = counts.groupby("cluster_id").cumcount() + 1
    return counts[counts["rank"] <= n_topics].reset_index(drop=True)


def publication_type_mix(assignments: pd.DataFrame) -> pd.DataFrame:
    """Share of each publication type within each cluster."""
    table = pd.crosstab(assignments["cluster_id"], assignments["publication_type"], normalize="index")
    return table.round(4).reset_index()


def period_term_overlap(
    matrix: sp.csr_matrix, labels: np.ndarray, period: np.ndarray, feature_names: np.ndarray, n_terms: int
) -> pd.DataFrame:
    """Jaccard overlap of each cluster's top mean-TF-IDF terms, development vs held-out.

    A high overlap means the held-out papers assigned to a cluster use the
    same characteristic vocabulary as the development papers that defined it.
    """
    rows = []
    for cluster_id in np.unique(labels):
        tops = {}
        for name in ("development", "held_out"):
            mask = (labels == cluster_id) & (period == name)
            if mask.sum() == 0:
                tops[name] = set()
                continue
            mean = np.asarray(matrix[mask].mean(axis=0)).ravel()
            tops[name] = {str(feature_names[i]) for i in np.argsort(-mean, kind="stable")[:n_terms]}
        union = tops["development"] | tops["held_out"]
        rows.append({
            "cluster_id": int(cluster_id),
            "top_term_jaccard_dev_vs_heldout": len(tops["development"] & tops["held_out"]) / len(union) if union else np.nan,
            "terms_only_in_heldout_top": "; ".join(sorted(tops["held_out"] - tops["development"])),
            "terms_only_in_development_top": "; ".join(sorted(tops["development"] - tops["held_out"])),
        })
    return pd.DataFrame(rows)


def load_cluster_labels(path: Path, fingerprint: str) -> dict[int, str]:
    """Read suggested names if they were written for this exact model."""
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("model_fingerprint") != fingerprint:
        logger.warning(
            "Cluster labels in %s were written for model %s, not %s; ignoring them.",
            path.name, payload.get("model_fingerprint"), fingerprint,
        )
        return {}
    return {int(k): v for k, v in payload.get("labels", {}).items()}


def cluster_summary(
    assignments: pd.DataFrame,
    terms: pd.DataFrame,
    representatives: pd.DataFrame,
    topics: pd.DataFrame,
    labels: dict[int, str],
    k: int,
) -> pd.DataFrame:
    """One row per cluster for reports and team integration."""
    total = len(assignments)
    rows = []
    for cluster_id in range(k):
        members = assignments[assignments["cluster_id"] == cluster_id]
        reps = representatives[(representatives["cluster_id"] == cluster_id)
                               & (representatives["role"] == "representative")]
        cluster_topics = topics[topics["cluster_id"] == cluster_id]
        top_topic = cluster_topics.iloc[0] if len(cluster_topics) else None
        term_list = terms.loc[terms["cluster_id"] == cluster_id, "term"].tolist()
        rows.append({
            "cluster_id": cluster_id,
            "paper_count": len(members),
            "share_of_eligible": len(members) / total if total else np.nan,
            "development_count": int((members["dataset_split"] == "development").sum()),
            "heldout_count": int((members["dataset_split"] == "held_out").sum()),
            "mean_cosine_similarity_to_centroid": float(members["cosine_similarity_to_centroid"].mean()),
            "top_terms": "; ".join(term_list),
            "term_label": " / ".join(term_list[:3]),
            "top_primary_topic": top_topic["primary_topic"] if top_topic is not None else "",
            "top_primary_topic_share": float(top_topic["share_of_cluster"]) if top_topic is not None else np.nan,
            "top_primary_topics": "; ".join(
                f"{r.primary_topic} ({r.share_of_cluster:.0%})" for r in cluster_topics.itertuples()),
            "representative_paper_ids": "; ".join(reps["paper_id"]),
            "representative_titles": " || ".join(reps["title"]),
            "suggested_label": labels.get(cluster_id, ""),
            "label_status": LABEL_STATUS_REVIEW if cluster_id in labels else LABEL_STATUS_MISSING,
        })
    return pd.DataFrame(rows)
