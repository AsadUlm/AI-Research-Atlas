"""Command-line pipeline for the K-Means component.

Stages (run in order with ``--stage all``):

1. ``inspect``: data checks and vocabulary facts (no model is trained).
2. ``experiments``: the model-selection grid on the
   training (2019-2022) and validation (2023) years, and the selection rule.
3. ``final``: refit the selected configuration on 2019-2023, freeze it, assign
   2024-2025, interpret clusters, analyse trends, evaluate the held-out years,
   run sensitivity checks and export integration tables.
4. ``figures``: draw all figures from the saved tables only.

Run from the repository root::

    python team/01_clustering/run_pipeline.py --mode quick
    python team/01_clustering/run_pipeline.py --mode full
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import scipy
import sklearn

from . import evaluation as ev
from . import interpretation as interp
from . import trend_analysis as trends
from . import visualization as viz
from .clustering import (
    ClusterModel,
    KMeansSettings,
    assign_to_centroids,
    fit_kmeans,
    relabel_centroids,
    save_model,
    size_order_mapping,
)
from .config import config_fingerprint, load_config
from .data_loader import (
    PERIOD_DEVELOPMENT,
    SPLIT_TRAIN,
    SPLIT_VALIDATION,
    assign_split,
    check_documents_against_papers,
    load_documents,
    load_paper_metadata,
    period_of,
    verify_manifest,
)
from .experiments import run_selection_grid, run_tfidf_sensitivity, select_configuration, summarize_grid
from .feature_extraction import document_frequency_table, fit_features, matrix_statistics, out_of_vocabulary_rate
from .inspection import FLAG_COLUMNS, flagged_examples, inspect_dataset, quality_flags
from .paths import CLUSTER_LABELS_FILE, REPO_ROOT, resolve
from .text_preprocessing import document_texts

logger = logging.getLogger("atlas_kmeans")
STAGES = ("inspect", "experiments", "final", "figures")
SELECTION_KEYS = ("dataset", "split", "representations", "primary_representation", "tfidf", "kmeans",
                  "evaluation", "selection")


# --------------------------------------------------------------------------- setup


@dataclass
class Outputs:
    """Output folders of one run mode."""

    root: Path

    @property
    def tables(self) -> Path:
        return self.root / "tables"

    @property
    def figures(self) -> Path:
        return self.root / "figures"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def create(self) -> None:
        for folder in (self.tables, self.figures, self.models, self.reports):
            folder.mkdir(parents=True, exist_ok=True)


@dataclass
class Inputs:
    """Validated documents with split labels, metadata and quality flags."""

    documents: pd.DataFrame
    papers: pd.DataFrame
    flags: pd.DataFrame
    dataset_report: dict[str, Any]


def _write_json(path: Path, payload: Any) -> None:
    """Write strict JSON: NaN and infinity become null."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_finite(payload), indent=2, default=_json_default, allow_nan=False)
    path.write_text(text, encoding="utf-8")


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if np.isnan(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    return str(value)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run the earlier pipeline stage first.")
    return json.loads(path.read_text(encoding="utf-8"))


def _git(*args: str) -> str:
    try:
        result = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("git %s unavailable: %s", " ".join(args), error)
        return "unavailable"


def environment_info() -> dict[str, Any]:
    """Software and hardware facts recorded with every run."""
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "matplotlib": matplotlib.__version__,
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("branch", "--show-current"),
        "git_worktree_dirty": _git("status", "--porcelain") not in ("", "unavailable"),
    }


def selection_fingerprint(config: dict[str, Any]) -> str:
    """Hash of every setting that can change the selection experiments."""
    return config_fingerprint({key: config[key] for key in SELECTION_KEYS})


def load_inputs(config: dict[str, Any]) -> Inputs:
    """Load, verify and annotate the inputs (read-only)."""
    dataset = config["dataset"]
    documents_path = resolve(dataset["documents_path"])
    papers_path = resolve(dataset["papers_path"])
    manifest = resolve(dataset["manifest_path"]) if dataset.get("manifest_path") else None
    report = verify_manifest(
        manifest,
        {"clustering_documents.csv": documents_path, "papers.csv": papers_path},
        dataset.get("expected_version"),
    )
    documents = load_documents(documents_path)
    papers = load_paper_metadata(papers_path)
    report["documents_vs_papers"] = check_documents_against_papers(documents, papers)
    documents["selection_role"] = assign_split(documents["year"], config["split"])
    documents["dataset_split"] = period_of(documents["selection_role"])
    documents = documents.merge(
        papers[["paper_id", "primary_topic", "publication_type", "sampling_weight"]], on="paper_id", how="left")
    logger.info("Loaded %d documents (%s)", len(documents), report.get("dataset_version"))
    return Inputs(documents, papers, quality_flags(documents, config), report)


# --------------------------------------------------------------------------- stage 1


def stage_inspect(config: dict[str, Any], inputs: Inputs, out: Outputs) -> dict[str, Any]:
    """Data checks and feature facts, before any model is trained (cheap to rerun)."""
    docs, flags = inputs.documents, inputs.flags
    inspection = inspect_dataset(docs, inputs.papers, flags, docs["selection_role"])
    inspection["dataset"] = inputs.dataset_report
    _write_json(out.reports / "dataset_inspection.json", inspection)
    flags.to_csv(out.tables / "document_quality_flags.csv", index=False)
    flagged_examples(docs, flags).to_csv(out.tables / "flagged_documents_for_review.csv", index=False)
    train = docs[docs["selection_role"] == SPLIT_TRAIN].reset_index(drop=True)
    _write_json(out.reports / "feature_report.json", feature_report(train, config))
    return inspection


def stage_experiments(config: dict[str, Any], inputs: Inputs, out: Outputs) -> dict[str, Any]:
    """Run the selection grid on training/validation years and apply the selection rule."""
    docs = inputs.documents
    train = docs[docs["selection_role"] == SPLIT_TRAIN].reset_index(drop=True)
    val = docs[docs["selection_role"] == SPLIT_VALIDATION].reset_index(drop=True)
    grid =run_selection_grid(train, val, val["primary_topic"].to_numpy(), config)
    summary = summarize_grid(grid["comparison"], grid["stability"], grid["features"])
    summary, decision = select_configuration(summary, config)
    decision["selection_fingerprint"] = selection_fingerprint(config)
    decision["mode"] = config["mode"]
    decision["n_train"], decision["n_validation"] = len(train), len(val)

    grid["comparison"].insert(0, "run_mode", config["mode"])
    grid["comparison"].to_csv(out.tables / "model_comparison.csv", index=False)
    grid["stability"].to_csv(out.tables / "stability_results.csv", index=False)
    summary.to_csv(out.tables / "k_selection_summary.csv", index=False)
    _write_json(out.reports / "selection_decision.json", decision)
    _write_json(out.reports / "feature_matrices.json", grid["features"])
    logger.info("Selected %s with K=%d", decision["representation"], decision["selected_k"])
    return decision


def feature_report(train: pd.DataFrame, config: dict[str, Any]) -> dict[str, Any]:
    """Vocabulary facts for the primary representation on the training years."""
    representation = config["representations"][config["primary_representation"]]
    texts = document_texts(train, representation["text"])
    fitted = fit_features(texts, config["tfidf"], representation["weighting"])
    unlimited = fit_features(texts, {**config["tfidf"], "max_features": None, "max_df": 1.0}, representation["weighting"])
    names = fitted.vectorizer.get_feature_names_out()
    binary = unlimited.matrix.copy()
    binary.data[:] = 1
    document_share = np.asarray(binary.sum(axis=0)).ravel() / binary.shape[0]
    removed_by_max_df = int((document_share > config["tfidf"]["max_df"]).sum())
    return {
        "representation": config["primary_representation"],
        "fitted_on": "training years only",
        "vocabulary_size": int(len(names)),
        "terms_passing_min_df": int(len(document_share)),
        "terms_removed_by_max_df": removed_by_max_df,
        "vocabulary_size_before_max_features_cap": int(len(document_share)) - removed_by_max_df,
        "max_document_share_of_any_term": float(document_share.max()),
        "bigram_share_of_vocabulary": float(np.mean([" " in n for n in names])),
        "top_terms_by_document_frequency": document_frequency_table(fitted.matrix, names, 30),
        "matrix": matrix_statistics(fitted.matrix),
        "fit_seconds": round(fitted.fit_seconds, 3),
    }


# --------------------------------------------------------------------------- stage 2


def stage_final(config: dict[str, Any], inputs: Inputs, out: Outputs) -> dict[str, Any]:
    """Fit, freeze and analyse the selected configuration."""
    decision = _read_json(out.reports / "selection_decision.json")
    if decision["selection_fingerprint"] != selection_fingerprint(config):
        raise RuntimeError("The configuration changed since the selection stage. Re-run '--stage experiments'.")
    docs = inputs.documents
    rep_name, k = decision["representation"], int(decision["selected_k"])
    representation = config["representations"][rep_name]
    kmeans_cfg = config["kmeans"]
    is_dev = (docs["dataset_split"] == PERIOD_DEVELOPMENT).to_numpy()

    # Fit on development years only; held-out texts are transformed, never fitted.
    texts = document_texts(docs, representation["text"])
    dev_texts = [t for t, keep in zip(texts, is_dev) if keep]
    features = fit_features(dev_texts, config["tfidf"], representation["weighting"])
    vectorizer = features.vectorizer
    matrix = vectorizer.transform(texts).tocsr()
    settings = KMeansSettings.from_config(kmeans_cfg, k, config["final"]["seed"])
    fit = fit_kmeans(features.matrix, settings)
    mapping = size_order_mapping(fit.model.labels_, k)
    centroids = relabel_centroids(fit.model.cluster_centers_, mapping)
    assigned = assign_to_centroids(matrix, centroids)
    if not np.array_equal(assigned["labels"][is_dev], mapping[fit.model.labels_]):
        logger.warning("Nearest-centroid assignment differs from K-Means labels for some development documents.")

    model_fp = hashlib.sha256(json.dumps({
        "data": inputs.dataset_report["file_sha256"]["clustering_documents.csv"],
        "representation": representation, "tfidf": config["tfidf"], "k": k, "seed": settings.seed,
        "n_init": settings.n_init, "max_iter": settings.max_iter, "tol": settings.tol,
        "split": config["split"]}, sort_keys=True).encode()).hexdigest()[:12]
    model_meta = {
        "model_fingerprint": model_fp, "mode": config["mode"], "representation": rep_name, "k": k,
        "settings": settings.__dict__, "n_iter": int(fit.model.n_iter_), "converged": fit.converged,
        "development_inertia": float(fit.model.inertia_), "fit_seconds": round(fit.fit_seconds, 3),
        "vectorizer_fit_seconds": round(features.fit_seconds, 3), "fitted_on_years": "development (2019-2023)",
        "cluster_id_order": "0 = largest development cluster", "dataset_version": inputs.dataset_report.get("dataset_version"),
        "development_matrix": matrix_statistics(features.matrix),
    }
    files = save_model(ClusterModel(vectorizer, centroids, model_meta), out.models)
    logger.info("Final model %s: K=%d, %d iterations, %.1fs", model_fp, k, fit.model.n_iter_, fit.fit_seconds)

    assignments = docs[["paper_id", "year", "title", "dataset_split", "selection_role", "primary_topic",
                        "publication_type", "sampling_weight"]].copy()
    assignments["cluster_id"] = assigned["labels"]
    assignments["distance_to_centroid"] = assigned["distance"]
    assignments["cosine_similarity_to_centroid"] = assigned["cosine_similarity"]
    flag_text = inputs.flags[FLAG_COLUMNS].apply(lambda r: ";".join(n for n, v in r.items() if v), axis=1)
    assignments["quality_flags"] = flag_text.to_numpy()

    feature_names = vectorizer.get_feature_names_out()
    icfg = config["interpretation"]
    terms = interp.top_terms(centroids, feature_names, icfg["top_terms"])
    reps = interp.representative_papers(assignments, icfg["representative_papers"], icfg["outlier_papers"])
    topics = interp.topic_distribution(assignments, icfg["top_topics"])
    suggested = interp.load_cluster_labels(CLUSTER_LABELS_FILE, model_fp) if config["mode"] == "full" else {}
    summary = interp.cluster_summary(assignments, terms, reps, topics, suggested, k)
    overlap = interp.period_term_overlap(matrix, assigned["labels"], docs["dataset_split"].to_numpy(),
                                         feature_names, icfg["composition_top_terms"])

    tcfg = config["trends"]
    sampled = inputs.papers.groupby("year").size().to_dict()
    yearly = trends.yearly_distribution(assignments, k, sampled, tcfg["confidence_level"])
    change = trends.cluster_change_table(assignments, yearly, k, tcfg["confidence_level"])
    trend_report = trends.summarize_trends(
        trends.chi_square_by_year(assignments, k),
        trends.period_shift_permutation_test(assigned["labels"], docs["dataset_split"].to_numpy(), k,
                                             tcfg["permutations"], tcfg["permutation_seed"]))
    trend_report["population_context"] = population_context(config)
    eligibility = trends.eligibility_by_year(inputs.papers)

    heldout, by_year = heldout_evaluation(config, docs, matrix, assigned, features.matrix, texts, vectorizer, k, is_dev)
    sensitivity_tfidf = run_tfidf_sensitivity(
        docs[docs["selection_role"] == SPLIT_TRAIN].reset_index(drop=True),
        docs[docs["selection_role"] == SPLIT_VALIDATION].reset_index(drop=True),
        docs.loc[docs["selection_role"] == SPLIT_VALIDATION, "primary_topic"].to_numpy(), config, k, representation)
    sensitivity_exclusion = exclusion_sensitivity(config, docs, inputs.flags, texts, representation, settings,
                                                  assigned["labels"])

    tables = out.tables
    # Rounded to 12 decimals: multithreaded summation can change the last binary digit
    # between runs (about 1e-16), which would otherwise make identical results differ byte-wise.
    assignments[["paper_id", "year", "cluster_id", "dataset_split", "distance_to_centroid",
                 "cosine_similarity_to_centroid", "selection_role", "quality_flags"]].round(
        {"distance_to_centroid": 12, "cosine_similarity_to_centroid": 12}).to_csv(
        tables / "paper_clusters.csv", index=False)
    summary.to_csv(tables / "cluster_summary.csv", index=False)
    yearly.to_csv(tables / "cluster_yearly_distribution.csv", index=False)
    terms.to_csv(tables / "cluster_top_terms.csv", index=False)
    reps.to_csv(tables / "cluster_representative_papers.csv", index=False)
    topics.to_csv(tables / "cluster_topic_distribution.csv", index=False)
    interp.publication_type_mix(assignments).to_csv(tables / "cluster_publication_types.csv", index=False)
    overlap.to_csv(tables / "cluster_term_overlap_dev_vs_heldout.csv", index=False)
    change.to_csv(tables / "cluster_share_change.csv", index=False)
    trends.yearly_divergence(yearly).to_csv(tables / "yearly_distribution_divergence.csv", index=False)
    eligibility.to_csv(tables / "eligibility_by_year.csv", index=False)
    by_year.to_csv(tables / "heldout_generalization_by_year.csv", index=False)
    sensitivity_tfidf.to_csv(tables / "sensitivity_tfidf.csv", index=False)
    _write_json(out.reports / "sensitivity_exclusions.json", sensitivity_exclusion)
    _write_json(out.reports / "heldout_evaluation.json", heldout)
    _write_json(out.reports / "trend_tests.json", trend_report)
    _write_json(out.models / "model_card.json", {**model_meta, "files": {k_: p.name for k_, p in files.items()},
                                                  "loading": "atlas_kmeans.clustering.load_model(directory)"})
    return {"model_fingerprint": model_fp, "k": k, "representation": rep_name}


def heldout_evaluation(config, docs, matrix, assigned, dev_matrix, texts, vectorizer, k, is_dev):
    """RQ4: how well the frozen 2019-2023 model describes 2024-2025 papers."""
    eval_cfg, kmeans_cfg = config["evaluation"], config["kmeans"]
    metric, size, seed = eval_cfg["silhouette_metric"], eval_cfg["silhouette_sample_size"], eval_cfg["evaluation_sample_seed"]
    labels = assigned["labels"]
    dev_idx, held_idx = np.flatnonzero(is_dev), np.flatnonzero(~is_dev)
    x_dev, x_held = matrix[dev_idx], matrix[held_idx]
    sample_dev = ev.sample_indices(len(dev_idx), size, seed)
    sample_held = ev.sample_indices(len(held_idx), size, seed + 2)

    # Seed stability of the frozen-model procedure, measured on both periods.
    dev_labels, held_labels = {}, {}
    for s in kmeans_cfg["seeds"]:
        model = fit_kmeans(dev_matrix, KMeansSettings.from_config(kmeans_cfg, k, s)).model
        dev_labels[s], held_labels[s] = model.predict(x_dev), model.predict(x_held)

    # Diagnostic only (never used for selection): a model fitted on held-out papers themselves.
    refit = fit_kmeans(x_held, KMeansSettings.from_config(kmeans_cfg, k, config["final"]["seed"])).model
    frozen_held = labels[held_idx]
    report = {
        "mode": config["mode"],
        "n_development": int(len(dev_idx)),
        "n_heldout": int(len(held_idx)),
        "silhouette_development_sample": ev.silhouette(x_dev, labels[dev_idx], sample_dev, metric),
        "silhouette_heldout_frozen_model": ev.silhouette(x_held, frozen_held, sample_held, metric),
        "silhouette_heldout_refit_diagnostic": ev.silhouette(x_held, refit.labels_, sample_held, metric),
        "ari_frozen_vs_heldout_refit": ev.ari(frozen_held, refit.labels_),
        "seed_ari_development": ev.summarize(ev.pairwise_ari(dev_labels)["ari"]),
        "seed_ari_heldout": ev.summarize(ev.pairwise_ari(held_labels)["ari"]),
        "mean_cosine_similarity_development": float(assigned["cosine_similarity"][dev_idx].mean()),
        "mean_cosine_similarity_heldout": float(assigned["cosine_similarity"][held_idx].mean()),
        "nmi_primary_topic_development": ev.topic_agreement(labels[dev_idx], docs["primary_topic"].to_numpy()[dev_idx]),
        "nmi_primary_topic_heldout": ev.topic_agreement(frozen_held, docs["primary_topic"].to_numpy()[held_idx]),
        "heldout_sizes": ev.cluster_size_stats(frozen_held, k),
        "notes": ("The refit model is a diagnostic fitted on 2024-2025 papers in the frozen 2019-2023 feature space. "
                  "It is not used for selection or assignments. Development similarity is in-sample."),
    }
    rows = []
    for year, part in docs.groupby("year"):
        index = part.index.to_numpy()
        cosine = assigned["cosine_similarity"][index]
        rows.append({
            "year": int(year),
            "dataset_split": part["dataset_split"].iat[0],
            "documents": len(index),
            "mean_cosine_similarity": float(cosine.mean()),
            "sem_cosine_similarity": float(cosine.std(ddof=1) / np.sqrt(len(index))),
            "mean_distance_to_centroid": float(assigned["distance"][index].mean()),
            "oov_rate": out_of_vocabulary_rate([texts[i] for i in index], vectorizer),
        })
    return report, pd.DataFrame(rows)


def exclusion_sensitivity(config, docs, flags, texts, representation, settings, final_labels) -> dict[str, Any]:
    """Refit without flagged documents and compare partitions of the kept ones."""
    flagged = flags[config["sensitivity"]["exclude_quality_flags"]].any(axis=1).to_numpy()
    is_dev = (docs["dataset_split"] == PERIOD_DEVELOPMENT).to_numpy()
    keep_dev = is_dev & ~flagged
    report = {"excluded_flags": config["sensitivity"]["exclude_quality_flags"], "documents_flagged": int(flagged.sum())}
    if keep_dev.sum() < 10 * settings.k:
        logger.warning("Exclusion sensitivity skipped: only %d unflagged development documents.", keep_dev.sum())
        return {**report, "skipped": True, "reason": "too few unflagged development documents"}
    features = fit_features([t for t, keep in zip(texts, keep_dev) if keep], config["tfidf"], representation["weighting"])
    model = fit_kmeans(features.matrix, settings).model
    kept = ~flagged
    new_labels = model.predict(features.vectorizer.transform([t for t, keep in zip(texts, kept) if keep]))
    return {
        **report,
        "skipped": False,
        "development_documents_refit": int(keep_dev.sum()),
        "documents_compared": int(kept.sum()),
        "ari_vs_final_model": ev.ari(final_labels[kept], new_labels),
        "interpretation": "ARI near the seed-to-seed ARI means flagged documents do not drive the clustering.",
    }


def population_context(config: dict[str, Any]) -> dict[str, Any]:
    """OpenAlex population counts (documented shared table), for growth statements."""
    path = resolve(config["dataset"]["population_by_year_path"])
    if not path.exists():
        return {"available": False}
    table = pd.read_csv(path)
    return {
        "available": True,
        "source": config["dataset"]["population_by_year_path"],
        "definition": "Works matching the project's AI definition in OpenAlex, counted on 2026-11-05.",
        "population_definition_by_year": dict(zip(table["year"].astype(int), table["population_definition"].astype(int))),
        "abstract_share_by_year": dict(zip(table["year"].astype(int), table["abstract_share"].astype(float))),
    }


# --------------------------------------------------------------------------- stage 3


def stage_figures(config: dict[str, Any], out: Outputs) -> list[Path]:
    """Draw every figure from the saved tables (no model fitting)."""
    t = out.tables
    decision = _read_json(out.reports / "selection_decision.json")
    summary = pd.read_csv(t / "cluster_summary.csv", keep_default_na=False,
                          dtype={"suggested_label": str, "term_label": str})
    k_summary = pd.read_csv(t / "k_selection_summary.csv")
    heldout_start = config["split"]["heldout_years"][0]
    f = out.figures
    return [
        viz.plot_eligibility(pd.read_csv(t / "eligibility_by_year.csv"), f / "fig1_eligible_documents_by_year.png"),
        viz.plot_k_selection(k_summary, decision, config["selection"]["max_interpretable_k"], f / "fig2_k_selection_silhouette_inertia.png"),
        viz.plot_stability(k_summary, decision, config["selection"]["min_mean_seed_ari"], f / "fig3_stability_ari.png"),
        viz.plot_cluster_sizes(summary, f / "fig4_cluster_sizes.png"),
        viz.plot_top_terms(pd.read_csv(t / "cluster_top_terms.csv", keep_default_na=False), summary, f / "fig5_cluster_top_terms.png"),
        viz.plot_share_heatmap(pd.read_csv(t / "cluster_yearly_distribution.csv"), summary, heldout_start, f / "fig6_cluster_share_by_year.png"),
        viz.plot_share_change(pd.read_csv(t / "cluster_share_change.csv"), summary, f / "fig7_share_change_dev_vs_heldout.png"),
        viz.plot_generalization(pd.read_csv(t / "heldout_generalization_by_year.csv"), heldout_start, f / "fig8_heldout_generalization.png"),
    ]


# --------------------------------------------------------------------------- CLI


def run(mode: str, stage: str = "all", config_path: Path | None = None) -> dict[str, Any]:
    """Run one or all stages and record run metadata."""
    config = load_config(mode, config_path)
    out = Outputs(resolve(config["output_dir"]))
    out.create()
    stages = STAGES if stage == "all" else (stage,)
    metadata_path = out.reports / "run_metadata.json"
    metadata = _read_json(metadata_path) if metadata_path.exists() else {"stages": {}}
    inputs = load_inputs(config) if {"inspect", "experiments", "final"} & set(stages) else None
    result: dict[str, Any] = {}
    for name in stages:
        start = time.perf_counter()
        logger.info("=== stage %s (%s mode) ===", name, mode)
        if name == "inspect":
            result["inspection"] = stage_inspect(config, inputs, out)
        elif name == "experiments":
            result["decision"] = stage_experiments(config, inputs, out)
        elif name == "final":
            result["final"] = stage_final(config, inputs, out)
        else:
            result["figures"] = [p.name for p in stage_figures(config, out)]
        metadata["stages"][name] = {
            "completed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "runtime_seconds": round(time.perf_counter() - start, 1),
        }
    metadata.update({
        "mode": mode,
        "result_label": "FULL experiment on atlas-v1.0-20k" if mode == "full" else "QUICK development run - not a final result",
        "config": config,
        "config_fingerprint": config_fingerprint(config),
        "selection_fingerprint": selection_fingerprint(config),
        "environment": environment_info(),
        "last_updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    })
    if inputs is not None:
        metadata["dataset"] = inputs.dataset_report
    _write_json(metadata_path, metadata)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="K-Means clustering pipeline (AI Research Atlas, Team Member 1)")
    parser.add_argument("--mode", choices=("quick", "full"), default="quick")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--config", type=Path, default=None, help="Alternative configuration file")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.mode, args.stage, args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
