"""Model-selection experiments on the training (2019-2022) and validation (2023) years.

Held-out years (2024-2025) are never passed to anything in this module, so
neither the vocabulary, the IDF weights, K, nor the representation can be
influenced by them.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp

from . import evaluation as ev
from .clustering import KMeansSettings, fit_kmeans
from .config import deep_merge
from .feature_extraction import fit_features, matrix_statistics
from .text_preprocessing import document_texts

logger = logging.getLogger(__name__)

KMEANS_METHOD = "kmeans"
UNIFORM_BASELINE = "random_uniform_baseline"
PERMUTED_BASELINE = "size_matched_permutation_baseline"


def _vectorize(
    train_docs: pd.DataFrame, val_docs: pd.DataFrame, representation: dict[str, str], tfidf: dict[str, Any]
) -> tuple[sp.csr_matrix, sp.csr_matrix, dict[str, Any]]:
    """Fit features on training texts only; transform validation texts."""
    features = fit_features(document_texts(train_docs, representation["text"]), tfidf, representation["weighting"])
    x_val = features.vectorizer.transform(document_texts(val_docs, representation["text"]))
    info = {
        "fit_seconds": round(features.fit_seconds, 3),
        "train": matrix_statistics(features.matrix),
        "validation": matrix_statistics(x_val),
    }
    return features.matrix, x_val, info


def _kmeans_row(fit, x_train, x_val, val_labels, val_topics, sample_train, sample_val, metric) -> dict[str, Any]:
    model = fit.model
    sizes = ev.cluster_size_stats(model.labels_, fit.settings.k)
    return {
        "method": KMEANS_METHOD,
        "seed": fit.settings.seed,
        "n_init": fit.settings.n_init,
        "n_iter": int(model.n_iter_),
        "converged": fit.converged,
        "train_inertia": float(model.inertia_),
        "train_inertia_per_doc": float(model.inertia_ / x_train.shape[0]),
        "val_inertia_per_doc": ev.mean_inertia(model, x_val),
        "silhouette_val_cosine": ev.silhouette(x_val, val_labels, sample_val, metric),
        "silhouette_train_cosine": ev.silhouette(x_train, model.labels_, sample_train, metric),
        "nmi_val_primary_topic": ev.topic_agreement(val_labels, val_topics),
        **{f"train_{key}": value for key, value in sizes.items()},
        "fit_seconds": round(fit.fit_seconds, 3),
    }


def _baseline_rows(x_val, reference_labels, k, val_topics, sample_val, metric, repeats) -> list[dict[str, Any]]:
    rows = []
    for repeat in range(repeats):
        seed = 1000 + repeat
        for method, labels in (
            (UNIFORM_BASELINE, ev.random_uniform_labels(x_val.shape[0], k, seed)),
            (PERMUTED_BASELINE, ev.permuted_labels(reference_labels, seed)),
        ):
            rows.append({
                "method": method,
                "seed": seed,
                "silhouette_val_cosine": ev.silhouette(x_val, labels, sample_val, metric),
                "nmi_val_primary_topic": ev.topic_agreement(labels, val_topics),
            })
    return rows


def run_selection_grid(
    train_docs: pd.DataFrame, val_docs: pd.DataFrame, val_topics: np.ndarray, config: dict[str, Any]
) -> dict[str, Any]:
    """Run every representation x K x seed configuration plus baselines.

    Returns ``comparison`` (one row per run), ``stability`` (one row per pair
    of runs) and ``features`` (matrix statistics per representation).
    """
    kmeans_cfg, eval_cfg = config["kmeans"], config["evaluation"]
    metric = eval_cfg["silhouette_metric"]
    sample_val = ev.sample_indices(len(val_docs), eval_cfg["silhouette_sample_size"], eval_cfg["evaluation_sample_seed"])
    sample_train = ev.sample_indices(len(train_docs), eval_cfg["silhouette_sample_size"], eval_cfg["evaluation_sample_seed"] + 1)
    comparison, stability, features = [], [], {}

    for rep_name, representation in config["representations"].items():
        x_train, x_val, info = _vectorize(train_docs, val_docs, representation, config["tfidf"])
        features[rep_name] = info
        logger.info("%s: train %s, validation %s", rep_name, x_train.shape, x_val.shape)
        context = {"representation": rep_name, "n_train": x_train.shape[0], "n_val": x_val.shape[0]}

        for k in kmeans_cfg["k_values"]:
            val_labels = {}
            for seed in kmeans_cfg["seeds"]:
                fit = fit_kmeans(x_train, KMeansSettings.from_config(kmeans_cfg, k, seed))
                labels = fit.model.predict(x_val)
                val_labels[seed] = labels
                row = _kmeans_row(fit, x_train, x_val, labels, val_topics, sample_train, sample_val, metric)
                comparison.append({**context, "k": k, **row})
                logger.info("  %s k=%d seed=%d sil=%.4f %.1fs", rep_name, k, seed,
                            row["silhouette_val_cosine"], fit.fit_seconds)
            pairs = ev.pairwise_ari(val_labels)
            stability.append(pairs.assign(representation=rep_name, k=k, stability_type="seed",
                                          evaluated_on="validation", n_documents=x_val.shape[0]))
            reference = val_labels[kmeans_cfg["seeds"][0]]
            for row in _baseline_rows(x_val, reference, k, val_topics, sample_val, metric,
                                      eval_cfg["baseline_repeats"]):
                comparison.append({**context, "k": k, **row})

        if rep_name == config["primary_representation"]:
            stability.extend(_resample_stability(x_train, x_val, rep_name, config))

    comparison_df = pd.DataFrame(comparison)
    comparison_df.insert(0, "configuration", comparison_df.apply(_configuration_name, axis=1))
    return {
        "comparison": comparison_df,
        "stability": pd.concat(stability, ignore_index=True),
        "features": features,
    }


def _configuration_name(row: pd.Series) -> str:
    return f"{row['representation']}|{row['method']}|k={row['k']}|seed={row['seed']}"


def _resample_stability(x_train, x_val, rep_name: str, config: dict[str, Any]) -> list[pd.DataFrame]:
    """ARI between models fitted on different random subsets of training docs.

    The K-Means seed is fixed to the first configured seed, so the variation
    comes from the data subsample, not the initialisation.
    """
    kmeans_cfg, eval_cfg = config["kmeans"], config["evaluation"]
    n_subset = int(round(eval_cfg["resample_fraction"] * x_train.shape[0]))
    frames = []
    for k in kmeans_cfg["k_values"]:
        labels = {}
        for resample_seed in eval_cfg["resample_seeds"]:
            rows = np.sort(np.random.default_rng(resample_seed).choice(x_train.shape[0], n_subset, replace=False))
            fit = fit_kmeans(x_train[rows], KMeansSettings.from_config(kmeans_cfg, k, kmeans_cfg["seeds"][0]))
            labels[f"resample_{resample_seed}"] = fit.model.predict(x_val)
        frames.append(ev.pairwise_ari(labels).assign(
            representation=rep_name, k=k, stability_type="resample", evaluated_on="validation",
            n_documents=x_val.shape[0]))
        logger.info("  resample stability k=%d done", k)
    return frames


def summarize_grid(comparison: pd.DataFrame, stability: pd.DataFrame, features: dict[str, Any]) -> pd.DataFrame:
    """One row per representation and K, aggregating seeds and baselines."""
    km = comparison[comparison["method"] == KMEANS_METHOD]
    grouped = km.groupby(["representation", "k"])
    summary = grouped.agg(
        silhouette_val_mean=("silhouette_val_cosine", "mean"),
        silhouette_val_sd=("silhouette_val_cosine", "std"),
        silhouette_train_mean=("silhouette_train_cosine", "mean"),
        val_inertia_per_doc_mean=("val_inertia_per_doc", "mean"),
        train_inertia_per_doc_mean=("train_inertia_per_doc", "mean"),
        nmi_val_primary_topic_mean=("nmi_val_primary_topic", "mean"),
        min_cluster_share_median=("train_min_cluster_share", "median"),
        max_cluster_share_mean=("train_max_cluster_share", "mean"),
        n_clusters_below_1pct_max=("train_n_clusters_below_small_share", "max"),
        n_iter_mean=("n_iter", "mean"),
        all_converged=("converged", "all"),
        fit_seconds_mean=("fit_seconds", "mean"),
    ).reset_index()
    for kind in ("seed", "resample"):
        part = stability[stability["stability_type"] == kind].groupby(["representation", "k"])["ari"]
        stats = part.agg(["mean", "std", "min"]).add_prefix(f"{kind}_ari_").reset_index()
        stats.columns = [c.replace("_std", "_sd") for c in stats.columns]
        summary = summary.merge(stats, on=["representation", "k"], how="left")
    for method, label in ((UNIFORM_BASELINE, "uniform"), (PERMUTED_BASELINE, "permuted")):
        base = comparison[comparison["method"] == method].groupby(["representation", "k"]).agg(
            **{f"silhouette_val_{label}_baseline": ("silhouette_val_cosine", "mean"),
               f"nmi_val_{label}_baseline": ("nmi_val_primary_topic", "mean")}).reset_index()
        summary = summary.merge(base, on=["representation", "k"], how="left")
    summary["train_empty_document_share"] = summary["representation"].map(
        lambda rep: features[rep]["train"]["empty_documents"] / features[rep]["train"]["n_documents"])
    return summary


def select_configuration(summary: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply the pre-specified representation and K selection rules."""
    rules = config["selection"]
    summary = summary.copy()
    summary["admissible"] = (
        (summary["k"] <= rules["max_interpretable_k"])
        & (summary["min_cluster_share_median"] >= rules["min_cluster_share"])
        & (summary["seed_ari_mean"] >= rules["min_mean_seed_ari"])
    )
    primary = config["primary_representation"]
    rep_stats = (
        summary[summary["k"] <= rules["max_interpretable_k"]]
        .groupby("representation")
        .agg(seed_ari=("seed_ari_mean", "mean"), topic_nmi=("nmi_val_primary_topic_mean", "mean"),
             empty_share=("train_empty_document_share", "first"))
    )
    chosen, reason = primary, "Primary representation kept: no alternative beat it on all three criteria."
    for rep, row in rep_stats.drop(index=primary).iterrows():
        base = rep_stats.loc[primary]
        if row.seed_ari > base.seed_ari and row.topic_nmi > base.topic_nmi and row.empty_share <= base.empty_share:
            chosen, reason = rep, f"{rep} beat {primary} on seed ARI, topic NMI and coverage."
            break

    candidates = summary[(summary["representation"] == chosen) & summary["admissible"]].sort_values("k")
    fallback = candidates.empty
    if fallback:
        pool = summary[(summary["representation"] == chosen) & (summary["k"] <= rules["max_interpretable_k"])]
        best_row = pool.sort_values(["seed_ari_mean", "k"], ascending=[False, True]).iloc[0]
        selected_k, threshold = int(best_row["k"]), float("nan")
        best_k, best_mean, best_sd = selected_k, float(best_row["silhouette_val_mean"]), float(best_row["silhouette_val_sd"])
    else:
        best_row = candidates.loc[candidates["silhouette_val_mean"].idxmax()]
        best_k, best_mean, best_sd = int(best_row["k"]), float(best_row["silhouette_val_mean"]), float(best_row["silhouette_val_sd"])
        threshold = best_mean - (best_sd if np.isfinite(best_sd) else 0.0)
        selected_k = int(candidates.loc[candidates["silhouette_val_mean"] >= threshold, "k"].min())

    summary["selected"] = (summary["representation"] == chosen) & (summary["k"] == selected_k)
    decision = {
        "representation": chosen,
        "representation_reason": reason,
        "representation_criteria": rep_stats.round(4).reset_index().to_dict(orient="records"),
        "selected_k": selected_k,
        "admissible_k": [int(k) for k in candidates["k"]],
        "best_silhouette_k": best_k,
        "best_silhouette_mean": best_mean,
        "best_silhouette_sd": best_sd,
        "parsimony_threshold": threshold,
        "no_admissible_k_fallback": bool(fallback),
        "rule": rules["rule"],
        "representation_rule": rules["representation_rule"],
        "held_out_data_used": False,
    }
    return summary, decision


def run_tfidf_sensitivity(
    train_docs: pd.DataFrame, val_docs: pd.DataFrame, val_topics: np.ndarray, config: dict[str, Any], k: int,
    representation: dict[str, str],
) -> pd.DataFrame:
    """Refit the selected K under alternative TF-IDF settings (train/validation only).

    Each variant is compared with the reference settings by the ARI between
    their validation partitions (seed = first seed), so the comparison does
    not depend on silhouettes measured in different feature spaces.
    """
    kmeans_cfg, eval_cfg = config["kmeans"], config["evaluation"]
    metric = eval_cfg["silhouette_metric"]
    sample_val = ev.sample_indices(len(val_docs), eval_cfg["silhouette_sample_size"], eval_cfg["evaluation_sample_seed"])
    variants = {"reference": {}, **config["sensitivity"]["tfidf_variants"]}
    reference_labels, rows = None, []
    for name, override in variants.items():
        tfidf = deep_merge(config["tfidf"], override)
        x_train, x_val, info = _vectorize(train_docs, val_docs, representation, tfidf)
        labels = {}
        sils, nmis = [], []
        for seed in kmeans_cfg["seeds"]:
            fit = fit_kmeans(x_train, KMeansSettings.from_config(kmeans_cfg, k, seed))
            labels[seed] = fit.model.predict(x_val)
            sils.append(ev.silhouette(x_val, labels[seed], sample_val, metric))
            nmis.append(ev.topic_agreement(labels[seed], val_topics))
        first = labels[kmeans_cfg["seeds"][0]]
        if reference_labels is None:
            reference_labels = first
        seed_ari = ev.summarize(ev.pairwise_ari(labels)["ari"])
        rows.append({
            "variant": name,
            "override": str(override) if override else "none",
            "k": k,
            "n_features": info["train"]["n_features"],
            "empty_train_documents": info["train"]["empty_documents"],
            "silhouette_val_mean": float(np.mean(sils)),
            "nmi_val_primary_topic_mean": float(np.mean(nmis)),
            "seed_ari_mean": seed_ari["mean"],
            "seed_ari_sd": seed_ari["sd"],
            "ari_vs_reference_partition": ev.ari(reference_labels, first),
        })
        logger.info("  sensitivity %s done", name)
    return pd.DataFrame(rows)
