"""Phase 2.1: post-hoc audit experiments around the frozen K=20 baseline.

Two stages, run from the repository root::

    python team/01_clustering/run_advanced.py --stage fit       # model fits (minutes)
    python team/01_clustering/run_advanced.py --stage analyze   # resampling, tables, figures (seconds)

Everything is written to ``results/advanced_experiments/``. The baseline
tables, reports, figures and model are only read, never rewritten. These are
sensitivity analyses performed AFTER the baseline was selected: they must not
be described as part of the original model selection.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_mutual_info_score
from sklearn.preprocessing import normalize

from . import evaluation as ev
from . import robustness as rb
from . import visualization as viz
from .clustering import KMeansSettings, fit_kmeans, size_order_mapping
from .config import load_config
from .feature_extraction import fit_features
from .interpretation import top_terms
from .paths import CLUSTER_LABELS_FILE, CONFIG_DIR, resolve
from .pipeline import _write_json, environment_info, load_inputs
from .text_preprocessing import document_texts
from .trend_analysis import wilson_interval

logger = logging.getLogger("atlas_kmeans.advanced")
ADVANCED_CONFIG = CONFIG_DIR / "advanced.json"
PROPOSED_LABELS = CONFIG_DIR / "cluster_labels_proposed.json"


# ----------------------------------------------------------------------------- helpers


class Ledger:
    """Experiment ledger: what was run, on what, for how long."""

    def __init__(self, dataset_version: str) -> None:
        self.rows: list[dict[str, Any]] = []
        self.version = dataset_version

    def record(self, configuration: str, purpose: str, training: str, evaluation: str, seeds: Any,
               start: float, outputs: list[str], n_fits: int, status: str = "completed") -> None:
        self.rows.append({
            "configuration": configuration, "purpose": purpose, "input_version": self.version,
            "training_split": training, "evaluation_split": evaluation, "seeds": seeds, "kmeans_fits": n_fits,
            "runtime_seconds": round(time.perf_counter() - start, 1), "output_files": outputs, "status": status,
        })
        logger.info("done: %s (%.1fs)", configuration, time.perf_counter() - start)


def ami(labels: np.ndarray, topics: np.ndarray) -> float:
    """Adjusted mutual information with OpenAlex primary topics (chance-corrected NMI)."""
    topics = np.asarray(topics, dtype=str)
    keep = topics != ""
    return float(adjusted_mutual_info_score(topics[keep], np.asarray(labels)[keep]))


def lsa_project(svd: TruncatedSVD | None, matrix: sp.csr_matrix) -> Any:
    """TF-IDF rows, or their L2-normalised LSA projection when ``svd`` is given."""
    return matrix if svd is None else normalize(svd.transform(matrix))


def fit_svd(matrix: sp.csr_matrix, components: int | None, seed: int) -> tuple[TruncatedSVD | None, float, float]:
    """Fit TruncatedSVD on the fitting-period TF-IDF matrix only."""
    if components is None:
        return None, 0.0, float("nan")
    start = time.perf_counter()
    svd = TruncatedSVD(n_components=components, algorithm="randomized", random_state=seed).fit(matrix)
    return svd, time.perf_counter() - start, float(svd.explained_variance_ratio_.sum())


def baseline_labels(documents: pd.DataFrame, tables: Path) -> np.ndarray:
    """Baseline cluster IDs aligned to the document order (read-only)."""
    saved = pd.read_csv(tables / "paper_clusters.csv", dtype={"paper_id": str}, keep_default_na=False)
    merged = documents[["paper_id"]].merge(saved[["paper_id", "cluster_id"]], on="paper_id", how="left")
    if merged["cluster_id"].isna().any():
        raise RuntimeError("Baseline paper_clusters.csv does not cover every document.")
    return merged["cluster_id"].to_numpy(dtype=int)


def subsample_sets(n: int, count: int, size: int) -> list[np.ndarray]:
    """Fixed evaluation subsamples (seeds 0..count-1), reused for every configuration."""
    return [np.sort(np.random.default_rng(seed).choice(n, min(size, n), replace=False)) for seed in range(count)]


# ----------------------------------------------------------------------------- stage: fit


def validation_runs(config, adv, x_train, x_val, topics_val, k0, ledger) -> pd.DataFrame:
    """Train-period fits scored on the validation year, for K and LSA comparisons."""
    kcfg, ecfg = config["kmeans"], config["evaluation"]
    fixed = ev.sample_indices(x_val.shape[0], ecfg["silhouette_sample_size"], ecfg["evaluation_sample_seed"])
    subs = subsample_sets(x_val.shape[0], adv["evaluation_subsamples"], adv["evaluation_subsample_size"])
    specs = [("tfidf", None, k) for k in sorted(set(adv["k_values"]) | {k0})]
    specs += [(f"lsa{n}", n, k0) for n in adv["lsa_components"]]
    rows = []
    for name, components, k in specs:
        start = time.perf_counter()
        svd, svd_seconds, explained = fit_svd(x_train, components, adv["svd_seed"])
        z_train, z_val = lsa_project(svd, x_train), lsa_project(svd, x_val)
        labels = {}
        for seed in adv["seeds"]:
            fit = fit_kmeans(z_train, KMeansSettings.from_config(kcfg, k, seed))
            lab = fit.model.predict(z_val)
            labels[seed] = lab
            shuffled = ev.permuted_labels(lab, 1000)
            sub = [ev.silhouette(x_val, lab, s) for s in subs]
            sub_shuffled = [ev.silhouette(x_val, shuffled, s) for s in subs]
            sizes = ev.cluster_size_stats(fit.model.labels_, k)
            rows.append({
                "representation": name, "k": k, "seed": seed, "fitted_on": "train 2019-2022",
                "evaluated_on": "validation 2023",
                "silhouette_val_own_space": ev.silhouette(z_val, lab, fixed),
                "silhouette_val_tfidf_space": ev.silhouette(x_val, lab, fixed),
                "silhouette_tfidf_subsample_mean": float(np.mean(sub)),
                "silhouette_tfidf_subsample_sd": float(np.std(sub, ddof=1)),
                "silhouette_tfidf_shuffled_mean": float(np.mean(sub_shuffled)),
                "nmi_val": ev.topic_agreement(lab, topics_val), "ami_val": ami(lab, topics_val),
                "nmi_val_shuffled": ev.topic_agreement(shuffled, topics_val), "ami_val_shuffled": ami(shuffled, topics_val),
                "train_inertia_per_doc_own_space": float(fit.model.inertia_ / z_train.shape[0]),
                "train_min_cluster_share": sizes["min_cluster_share"], "train_max_cluster_share": sizes["max_cluster_share"],
                "train_clusters_below_1pct": sizes["n_clusters_below_small_share"],
                "n_iter": int(fit.model.n_iter_), "kmeans_fit_seconds": round(fit.fit_seconds, 3),
                "svd_fit_seconds": round(svd_seconds, 3), "svd_explained_variance": explained,
            })
        pairs = ev.pairwise_ari(labels)["ari"]
        for row in rows[-len(adv["seeds"]):]:
            row["seed_ari_mean"], row["seed_ari_sd"], row["seed_ari_min"] = pairs.mean(), pairs.std(ddof=1), pairs.min()
        ledger.record(f"{name} K={k}", "K sensitivity" if components is None else "LSA representation comparison",
                      "train 2019-2022", "validation 2023", adv["seeds"], start, ["validation_runs.csv"], len(adv["seeds"]))
    return pd.DataFrame(rows)


def summarize_validation(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds per configuration (SD over seeds for silhouette)."""
    keys = ["representation", "k"]
    agg = runs.groupby(keys, sort=False).agg(
        silhouette_val_tfidf_space=("silhouette_val_tfidf_space", "mean"),
        silhouette_seed_sd=("silhouette_val_tfidf_space", "std"),
        silhouette_eval_sample_sd=("silhouette_tfidf_subsample_sd", "mean"),
        silhouette_shuffled=("silhouette_tfidf_shuffled_mean", "mean"),
        silhouette_val_own_space=("silhouette_val_own_space", "mean"),
        seed_ari_mean=("seed_ari_mean", "first"), seed_ari_sd=("seed_ari_sd", "first"), seed_ari_min=("seed_ari_min", "first"),
        nmi_val=("nmi_val", "mean"), ami_val=("ami_val", "mean"),
        nmi_val_shuffled=("nmi_val_shuffled", "mean"), ami_val_shuffled=("ami_val_shuffled", "mean"),
        train_inertia_per_doc_own_space=("train_inertia_per_doc_own_space", "mean"),
        min_cluster_share=("train_min_cluster_share", "mean"), max_cluster_share=("train_max_cluster_share", "mean"),
        clusters_below_1pct_max=("train_clusters_below_1pct", "max"),
        kmeans_fit_seconds=("kmeans_fit_seconds", "mean"), svd_fit_seconds=("svd_fit_seconds", "first"),
        svd_explained_variance=("svd_explained_variance", "first"), n_seeds=("seed", "size"),
    ).reset_index()
    return agg


def development_models(config, adv, docs, texts, flags, x_dev, x_all, baseline, k0, ledger):
    """Development-period fits that assign every year (for correspondence and trends)."""
    kcfg, ecfg = config["kmeans"], config["evaluation"]
    is_dev = (docs["dataset_split"] == "development").to_numpy()
    topics = docs["primary_topic"].to_numpy()
    held = np.flatnonzero(~is_dev)
    held_sample = ev.sample_indices(len(held), ecfg["silhouette_sample_size"], ecfg["evaluation_sample_seed"] + 2)
    final_seed = config["final"]["seed"]
    specs = [(f"tfidf_k{k}_s{final_seed}", None, k, final_seed) for k in sorted(set(adv["k_values"]) | {k0})]
    specs += [(f"tfidf_k{k0}_s{s}", None, k0, s) for s in adv["seeds"] if s != final_seed]
    specs += [(f"lsa{n}_k{k0}_s{final_seed}", n, k0, final_seed) for n in adv["lsa_components"]]
    assignments = pd.DataFrame({"paper_id": docs["paper_id"], "year": docs["year"], "baseline": baseline})
    rows = []

    def describe(name, labels, mask, seconds, extra):
        h = held[mask[held]] if mask is not None else held
        sample = held_sample if mask is None else ev.sample_indices(len(h), ecfg["silhouette_sample_size"], 0)
        keep = np.ones(len(labels), bool) if mask is None else mask
        sizes = ev.cluster_size_stats(labels[h], int(labels[keep].max()) + 1)
        rows.append({
            "model": name, **extra, "fitted_on": "development 2019-2023", "fit_seconds": round(seconds, 2),
            "ari_vs_baseline_all_documents": ev.ari(baseline[keep], labels[keep]),
            "ari_vs_baseline_heldout": ev.ari(baseline[h], labels[h]),
            "silhouette_heldout_tfidf_space": ev.silhouette(x_all[h], labels[h], sample),
            "nmi_development": ev.topic_agreement(labels[keep & is_dev], topics[keep & is_dev]),
            "ami_development": ami(labels[keep & is_dev], topics[keep & is_dev]),
            "nmi_heldout": ev.topic_agreement(labels[h], topics[h]), "ami_heldout": ami(labels[h], topics[h]),
            "heldout_min_cluster_share": sizes["min_cluster_share"], "heldout_max_cluster_share": sizes["max_cluster_share"],
            "heldout_clusters_below_1pct": sizes["n_clusters_below_small_share"],
        })

    for name, components, k, seed in specs:
        start = time.perf_counter()
        svd, _, _ = fit_svd(x_dev, components, adv["svd_seed"])
        fit = fit_kmeans(lsa_project(svd, x_dev), KMeansSettings.from_config(kcfg, k, seed))
        mapping = size_order_mapping(fit.model.labels_, k)
        labels = mapping[fit.model.predict(lsa_project(svd, x_all))]
        assignments[name] = labels
        describe(name, labels, None, time.perf_counter() - start, {"k": k, "seed": seed, "lsa_components": components})
        ledger.record(name, "development-fitted model for correspondence/trend sensitivity", "development 2019-2023",
                      "all years (assignment); held-out 2024-2025 (metrics)", seed, start,
                      ["alt_model_assignments.csv", "development_models.csv"], 1)

    # Refit without flagged documents (vocabulary refitted too), assigned to unflagged documents only.
    start = time.perf_counter()
    flagged = flags[config["sensitivity"]["exclude_quality_flags"]].any(axis=1).to_numpy()
    kept_dev = is_dev & ~flagged
    feats = fit_features([t for t, m in zip(texts, kept_dev) if m], config["tfidf"], "tfidf")
    fit = fit_kmeans(feats.matrix, KMeansSettings.from_config(kcfg, k0, final_seed))
    mapping = size_order_mapping(fit.model.labels_, k0)
    labels = np.full(len(docs), -1)
    labels[~flagged] = mapping[fit.model.predict(feats.vectorizer.transform([t for t, m in zip(texts, ~flagged) if m]))]
    name = f"tfidf_k{k0}_s{final_seed}_no_flagged"
    assignments[name] = labels
    describe(name, labels, ~flagged, time.perf_counter() - start, {"k": k0, "seed": final_seed, "lsa_components": None})
    ledger.record(name, "refit without flagged documents", "development 2019-2023, unflagged", "unflagged documents",
                  final_seed, start, ["alt_model_assignments.csv", "development_models.csv"], 1)
    return assignments, pd.DataFrame(rows)


def drift_audit(config, adv, docs, x_all, baseline, assignments, k0, ledger) -> pd.DataFrame:
    """Controlled versions of the 'held-out refit vs frozen model' comparison.

    All partitions are compared on exactly the same 2024-2025 documents, in the
    frozen 2019-2023 TF-IDF space. The size-matched development subsample is
    the missing control: it shows how much agreement drops just because a model
    is fitted on a *different, smaller sample from the same period*.
    """
    start = time.perf_counter()
    kcfg = config["kmeans"]
    is_dev = (docs["dataset_split"] == "development").to_numpy()
    x_dev, x_held = x_all[is_dev], x_all[~is_dev]
    frozen = baseline[~is_dev]
    seed0 = config["final"]["seed"]
    rows, fits = [], 0

    def add(kind, description, run, labels):
        rows.append({"comparison": kind, "description": description, "run": run, "n_documents": len(frozen),
                     "ari_vs_frozen": ev.ari(frozen, labels),
                     "ami_vs_frozen": float(adjusted_mutual_info_score(frozen, labels))})

    for seed in adv["seeds"]:
        if seed != seed0:
            add("development_full_other_seed", "fitted on all development papers, different seed", f"seed={seed}",
                assignments[f"tfidf_k{k0}_s{seed}"].to_numpy()[~is_dev])
    refits = {}
    for seed in adv["seeds"]:
        model = fit_kmeans(x_held, KMeansSettings.from_config(kcfg, k0, seed)).model
        refits[seed] = model.labels_
        fits += 1
        add("heldout_refit", "fitted on the 2024-2025 papers themselves", f"seed={seed}", model.labels_)
    subsample_labels = {}
    for sub_seed in adv["drift_subsample_seeds"]:
        chosen = np.sort(np.random.default_rng(sub_seed).choice(x_dev.shape[0], x_held.shape[0], replace=False))
        model = fit_kmeans(x_dev[chosen], KMeansSettings.from_config(kcfg, k0, seed0)).model
        subsample_labels[sub_seed] = model.predict(x_held)
        fits += 1
        add("development_subsample_size_matched",
            f"fitted on a random {x_held.shape[0]}-paper subsample of development papers", f"subsample={sub_seed}",
            subsample_labels[sub_seed])
    table = pd.DataFrame(rows)
    for kind, group in (("heldout_refit_pairs", refits), ("development_subsample_pairs", subsample_labels)):
        pairs = ev.pairwise_ari(group)
        for row in pairs.itertuples():
            table.loc[len(table)] = {"comparison": kind, "description": "agreement between two such models (not vs frozen)",
                                     "run": f"{row.run_a} vs {row.run_b}", "n_documents": len(frozen),
                                     "ari_vs_frozen": row.ari, "ami_vs_frozen": np.nan}
    ledger.record("drift audit", "controlled comparison of held-out refit vs frozen model",
                  "held-out 2024-2025 / development subsamples (frozen TF-IDF space)", "held-out 2024-2025",
                  {"kmeans": adv["seeds"], "subsample": adv["drift_subsample_seeds"]}, start,
                  ["temporal_drift_audit.csv"], fits)
    return table


def reproduction_check(runs: pd.DataFrame, tables: Path, assignments: pd.DataFrame, k0: int, seed0: int) -> dict[str, Any]:
    """Compare freshly computed baseline numbers with the stored baseline artifacts."""
    stored = pd.read_csv(tables / "model_comparison.csv")
    stored = stored[(stored["method"] == "kmeans") & (stored["representation"] == "title_abstract_tfidf")]
    fresh = runs[runs["representation"] == "tfidf"].merge(stored, on=["k", "seed"], suffixes=("", "_stored"))
    refit = assignments[f"tfidf_k{k0}_s{seed0}"].to_numpy()
    return {
        "validation_runs_compared": int(len(fresh)),
        "max_abs_diff_silhouette_val": float((fresh["silhouette_val_own_space"] - fresh["silhouette_val_cosine"]).abs().max()),
        "max_abs_diff_nmi_val": float((fresh["nmi_val"] - fresh["nmi_val_primary_topic"]).abs().max()),
        "max_abs_diff_train_inertia_per_doc": float(
            (fresh["train_inertia_per_doc_own_space"] - fresh["train_inertia_per_doc"]).abs().max()),
        "final_model_refit_identical_to_paper_clusters": bool(np.array_equal(refit, assignments["baseline"].to_numpy())),
        "final_model_refit_ari_vs_paper_clusters": ev.ari(refit, assignments["baseline"].to_numpy()),
    }


def stage_fit(config, adv, inputs, base: Path, out: Path) -> dict[str, Any]:
    docs = inputs.documents
    decision = json.loads((base / "reports" / "selection_decision.json").read_text(encoding="utf-8"))
    k0 = int(decision["selected_k"])
    texts = document_texts(docs, "combined")
    role = docs["selection_role"].to_numpy()
    is_dev = (docs["dataset_split"] == "development").to_numpy()
    baseline = baseline_labels(docs, base / "tables")
    ledger = Ledger(inputs.dataset_report.get("dataset_version"))

    train_features = fit_features([t for t, r in zip(texts, role) if r == "train"], config["tfidf"], "tfidf")
    x_val = train_features.vectorizer.transform([t for t, r in zip(texts, role) if r == "validation"])
    runs = validation_runs(config, adv, train_features.matrix, x_val,
                           docs.loc[role == "validation", "primary_topic"].to_numpy(), k0, ledger)
    dev_features = fit_features([t for t, m in zip(texts, is_dev) if m], config["tfidf"], "tfidf")
    x_all = dev_features.vectorizer.transform(texts).tocsr()
    assignments, dev_models = development_models(config, adv, docs, texts, inputs.flags, dev_features.matrix, x_all,
                                                 baseline, k0, ledger)
    drift = drift_audit(config, adv, docs, x_all, baseline, assignments, k0, ledger)

    summary = summarize_validation(runs)
    runs.to_csv(out / "validation_runs.csv", index=False)
    summary[summary["representation"] == "tfidf"].to_csv(out / "k_sensitivity.csv", index=False)
    summary[summary["k"] == k0].to_csv(out / "representation_comparison.csv", index=False)
    assignments.to_csv(out / "alt_model_assignments.csv", index=False)
    dev_models.to_csv(out / "development_models.csv", index=False)
    drift.to_csv(out / "temporal_drift_audit.csv", index=False)
    check = reproduction_check(runs, base / "tables", assignments, k0, config["final"]["seed"])
    return {"ledger": ledger.rows, "reproduction_check": check, "baseline_k": k0}


# ----------------------------------------------------------------------------- stage: analyze


def trend_row(member: np.ndarray, years: np.ndarray, is_held: np.ndarray) -> dict[str, float]:
    share = rb.share_by_year(member, years)
    return {"share_first_year": share.iloc[0], "share_last_year": share.iloc[-1],
            "change_first_to_last_pp": 100 * (share.iloc[-1] - share.iloc[0]),
            "heldout_minus_development_pp": 100 * (member[is_held].mean() - member[~is_held].mean())}


def analyze_trends(adv, docs, papers, assignments, k0, out: Path) -> None:
    years = docs["year"].to_numpy()
    is_held = (docs["dataset_split"] == "held_out").to_numpy()
    base = assignments["baseline"].to_numpy()
    focus = [c for c in adv["focus_clusters"] if c < k0]
    year_list = np.unique(years)

    # D1: denominators
    den = papers.groupby("year")["clustering_eligible"].agg(sampled_papers="size", eligible_papers="sum").reset_index()
    den["missing_text_rate"] = 1 - den["eligible_papers"] / den["sampled_papers"]
    den["clustered_papers"] = den["year"].map(pd.Series(years).value_counts())
    for c in focus:
        counts = pd.Series(years[base == c]).value_counts()
        den[f"C{c}_count"] = den["year"].map(counts).fillna(0).astype(int)
        den[f"C{c}_share_of_clustered"] = den[f"C{c}_count"] / den["clustered_papers"]
        den[f"C{c}_share_of_all_sampled"] = den[f"C{c}_count"] / den["sampled_papers"]
    den.to_csv(out / "trend_denominators.csv", index=False)

    # D2: stratified-by-year bootstrap (model fixed)
    boot = rb.bootstrap_year_shares(base, years, k0, adv["bootstrap_repetitions"], adv["bootstrap_seed"])
    n_year = {int(y): int((years == y).sum()) for y in year_list}
    rows = []
    for y in year_list:
        for c in range(k0):
            low, high = rb.percentile_interval(boot[int(y)][:, c])
            rows.append({"cluster_id": c, "year": int(y), "clustered_papers": n_year[int(y)],
                         "share": float((base[years == y] == c).mean()), "bootstrap_ci_low": low, "bootstrap_ci_high": high})
    pd.DataFrame(rows).to_csv(out / "trend_uncertainty.csv", index=False)

    dev_years = [int(y) for y in year_list if not is_held[years == y][0]]
    held_years = [int(y) for y in year_list if is_held[years == y][0]]

    def period(year_set):
        total = sum(n_year[y] for y in year_set)
        return sum(boot[y] * n_year[y] for y in year_set) / total

    first, last = int(year_list[0]), int(year_list[-1])
    change_boot = 100 * (boot[last] - boot[first])
    diff_boot = 100 * (period(held_years) - period(dev_years))
    rows = []
    for c in range(k0):
        member = base == c
        info = trend_row(member, years, is_held)
        p = rb.two_proportion_p_value(int(member[is_held].sum()), int(is_held.sum()),
                                      int(member[~is_held].sum()), int((~is_held).sum()))
        rows.append({"cluster_id": c, "focus_cluster": c in focus, **info,
                     "change_ci_low_pp": rb.percentile_interval(change_boot[:, c])[0],
                     "change_ci_high_pp": rb.percentile_interval(change_boot[:, c])[1],
                     "heldout_minus_development_ci_low_pp": rb.percentile_interval(diff_boot[:, c])[0],
                     "heldout_minus_development_ci_high_pp": rb.percentile_interval(diff_boot[:, c])[1],
                     "p_value_heldout_vs_development": p})
    change = pd.DataFrame(rows)
    change["p_value_bh_adjusted"] = rb.benjamini_hochberg(change["p_value_heldout_vs_development"].to_numpy())
    change["bootstrap_repetitions"] = adv["bootstrap_repetitions"]
    change.to_csv(out / "trend_change_uncertainty.csv", index=False)

    # D3: sensitivity of the focus trends to modelling choices
    rows = []
    for model in [c for c in assignments.columns if c not in ("paper_id", "year", "baseline")]:
        alt = assignments[model].to_numpy()
        keep = alt >= 0
        for c in focus:
            match = rb.match_cluster(base[keep], alt[keep], c)
            reference = trend_row((base == c)[keep], years[keep], is_held[keep])
            best = trend_row(match["best_members"], years[keep], is_held[keep])
            union = trend_row(match["union_members"], years[keep], is_held[keep]) if match["union_clusters"] else {}
            j = max(match["best_jaccard"], match["union_jaccard"])
            use = best if match["best_jaccard"] >= match["union_jaccard"] else union
            status = ("reliable" if j >= adv["match_reliable_jaccard"] else
                      "partial" if j >= adv["match_partial_jaccard"] else "inconclusive")
            same = np.sign(use["heldout_minus_development_pp"]) == np.sign(reference["heldout_minus_development_pp"])
            rows.append({
                "baseline_cluster": c, "model": model, "documents_compared": int(keep.sum()),
                "best_match_cluster": match["best_cluster"], "best_match_jaccard": match["best_jaccard"],
                "recall_of_baseline_cluster": match["recall_of_baseline_cluster"],
                "precision_of_matched_cluster": match["precision_of_matched_cluster"],
                "union_match_clusters": ";".join(map(str, match["union_clusters"])), "union_match_jaccard": match["union_jaccard"],
                "match_status": status,
                "baseline_change_first_to_last_pp": reference["change_first_to_last_pp"],
                "baseline_heldout_minus_development_pp": reference["heldout_minus_development_pp"],
                "matched_share_first_year": use["share_first_year"], "matched_share_last_year": use["share_last_year"],
                "matched_change_first_to_last_pp": use["change_first_to_last_pp"],
                "matched_heldout_minus_development_pp": use["heldout_minus_development_pp"],
                "direction_consistent": bool(same) if status != "inconclusive" else "inconclusive",
            })
    pd.DataFrame(rows).to_csv(out / "trend_robustness.csv", index=False)

    # D4: eligibility and publication type
    elig = papers.groupby(["year", "publication_type"])["clustering_eligible"].agg(sampled="size", eligible="sum").reset_index()
    elig["eligible_share"] = elig["eligible"] / elig["sampled"]
    elig.to_csv(out / "eligibility_by_year_and_type.csv", index=False)
    types = docs["publication_type"].to_numpy()
    weights = pd.Series(types).value_counts(normalize=True)
    rows, std_rows = [], []
    for c in focus:
        member = base == c
        for kind in np.unique(types):
            for name, mask in (("development", ~is_held), ("held_out", is_held)):
                cell = mask & (types == kind)
                count, n = int(member[cell].sum()), int(cell.sum())
                low, high = wilson_interval(np.array([count]), np.array([max(n, 1)]))
                rows.append({"cluster_id": c, "publication_type": kind, "period": name, "documents": n, "count": count,
                             "share": count / n if n else np.nan, "wilson_ci_low": float(low[0]), "wilson_ci_high": float(high[0])})
        for y in year_list:
            sel = years == y
            std_rows.append({"cluster_id": c, "year": int(y), "raw_share": float(member[sel].mean()),
                             "type_standardized_share": rb.standardized_share(member[sel], types[sel], weights)})
    pd.DataFrame(rows).to_csv(out / "focus_trends_by_publication_type.csv", index=False)
    pd.DataFrame(std_rows).to_csv(out / "trend_type_standardized.csv", index=False)


def analyze_correspondence(config, docs, texts, assignments, k0, out: Path) -> sp.csr_matrix:
    """How baseline clusters relate to K=15/K=25/LSA clusters, with top terms of every model."""
    is_dev = (docs["dataset_split"] == "development").to_numpy()
    feats = fit_features([t for t, m in zip(texts, is_dev) if m], config["tfidf"], "tfidf")
    names = feats.vectorizer.get_feature_names_out()
    x_all = feats.vectorizer.transform(texts).tocsr()
    base = assignments["baseline"].to_numpy()
    term_rows, rows, flow = [], [], []
    for model in [c for c in assignments.columns if c not in ("paper_id", "year", "baseline") and "no_flagged" not in c]:
        alt = assignments[model].to_numpy()
        k = int(alt.max()) + 1
        means = np.vstack([np.asarray(x_all[(alt == c) & is_dev].mean(axis=0)).ravel() for c in range(k)])
        terms = top_terms(means, names, 10)
        label = terms.groupby("cluster_id")["term"].apply("; ".join)
        term_rows.append(terms.assign(model=model))
        for c in range(k0):
            match = rb.match_cluster(base, alt, c)
            rows.append({"model": model, "baseline_cluster": c, "baseline_size": int((base == c).sum()),
                         "best_match_cluster": match["best_cluster"], "best_match_jaccard": match["best_jaccard"],
                         "recall_of_baseline_cluster": match["recall_of_baseline_cluster"],
                         "precision_of_matched_cluster": match["precision_of_matched_cluster"],
                         "best_match_top_terms": label[match["best_cluster"]]})
        table = pd.crosstab(base, alt)
        for c in range(k0):
            for alt_c, count in table.loc[c].items():
                if count / table.loc[c].sum() >= 0.05:
                    flow.append({"model": model, "baseline_cluster": c, "alt_cluster": int(alt_c), "documents": int(count),
                                 "share_of_baseline_cluster": count / table.loc[c].sum(),
                                 "share_of_alt_cluster": count / table[alt_c].sum(), "alt_cluster_top_terms": label[alt_c]})
    pd.concat(term_rows).to_csv(out / "alt_model_top_terms.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "cluster_correspondence.csv", index=False)
    pd.DataFrame(flow).to_csv(out / "cluster_flow.csv", index=False)
    return x_all


def analyze_interpretation(adv, docs, base_dir: Path, assignments, k0, out: Path) -> None:
    """Evidence table for the cluster-label review (labels themselves are human/AI judgments)."""
    tables = base_dir / "tables"
    saved = pd.read_csv(tables / "paper_clusters.csv", dtype={"paper_id": str}, keep_default_na=False)
    frame = docs[["paper_id", "year", "title", "primary_topic", "dataset_split"]].merge(
        saved[["paper_id", "cluster_id", "cosine_similarity_to_centroid"]], on="paper_id")
    terms = pd.read_csv(tables / "cluster_top_terms.csv", keep_default_na=False)
    summary = pd.read_csv(tables / "cluster_summary.csv", keep_default_na=False)
    proposed = json.loads(PROPOSED_LABELS.read_text(encoding="utf-8"))["clusters"] if PROPOSED_LABELS.exists() else {}
    label_file = json.loads(CLUSTER_LABELS_FILE.read_text(encoding="utf-8")) if CLUSTER_LABELS_FILE.exists() else {}
    original = label_file.get("previous_labels", {})
    rng = np.random.default_rng(adv["review_sample_seed"])
    recurrence = pd.read_csv(out / "cluster_correspondence.csv")
    recurrence = recurrence[~recurrence["model"].str.endswith(f"k{k0}_s42")].groupby("baseline_cluster")["best_match_jaccard"]
    rows, papers_rows = [], []
    for c in range(k0):
        members = frame[frame["cluster_id"] == c]
        dev = members[members["dataset_split"] == "development"]
        closest = dev.nlargest(10, "cosine_similarity_to_centroid")
        sample = members.loc[rng.choice(members.index, size=min(adv["review_sample_size"], len(members)), replace=False)]
        for role, part in (("closest_to_centroid", closest), ("random_sample", sample)):
            papers_rows.append(part.assign(role=role)[["cluster_id", "role", "paper_id", "year", "primary_topic",
                                                       "cosine_similarity_to_centroid", "title"]])
        topic_share = members.loc[members["primary_topic"] != "", "primary_topic"].value_counts(normalize=True)
        review = proposed.get(str(c), {})
        rows.append({
            "cluster_id": c,
            "original_label": original.get(str(c), summary.loc[summary["cluster_id"] == c, "suggested_label"].iat[0]),
            "current_label": summary.loc[summary["cluster_id"] == c, "suggested_label"].iat[0],
            "label_changed": bool(review.get("applied", False)),
            "longer_descriptive_alternative": review.get("proposed_label", ""),
            "share_of_documents": len(members) / len(frame),
            "top_10_terms": "; ".join(terms[(terms["cluster_id"] == c) & (terms["rank"] <= 10)]["term"]),
            "representative_papers": " || ".join(f"{r.paper_id}: {r.title}" for r in closest.head(3).itertuples()),
            "top_topic": topic_share.index[0], "top_topic_share": float(topic_share.iloc[0]),
            "top3_topic_share": float(topic_share.iloc[:3].sum()),
            "topics_needed_for_half": int((topic_share.cumsum() < 0.5).sum() + 1),
            "mean_cosine_to_centroid": float(members["cosine_similarity_to_centroid"].mean()),
            "recurrence_min_jaccard_other_models": float(recurrence.min().loc[c]),
            "recurrence_median_jaccard_other_models": float(recurrence.median().loc[c]),
            "interpretability_rating": review.get("rating", ""),
            "problems_detected": review.get("problems", ""),
            "explanation": review.get("explanation", ""),
            "manual_review_required": review.get("manual_review_required", True),
        })
    pd.DataFrame(rows).to_csv(out / "cluster_interpretation_review.csv", index=False)
    pd.concat(papers_rows).to_csv(out / "cluster_review_papers.csv", index=False)

    # New terminology in the frozen model
    text = docs["combined_text"].str.lower()
    held = (docs["dataset_split"] == "held_out").to_numpy()
    base = assignments["baseline"].to_numpy()
    cosine = frame.set_index("paper_id").loc[docs["paper_id"], "cosine_similarity_to_centroid"].to_numpy()
    rows = []
    for name, pattern in adv["new_terms"].items():
        has = text.str.contains(re.compile(pattern)).to_numpy()
        top = pd.Series(base[has & held]).value_counts(normalize=True).head(3)
        rows.append({
            "term": name, "pattern": pattern,
            "development_documents": int((has & ~held).sum()), "development_share": float(has[~held].mean()),
            "heldout_documents": int((has & held).sum()), "heldout_share": float(has[held].mean()),
            "top_heldout_clusters": "; ".join(f"C{c} ({s:.0%})" for c, s in top.items()),
            "mean_cosine_heldout_with_term": float(cosine[has & held].mean()) if (has & held).any() else np.nan,
            "mean_cosine_heldout_without_term": float(cosine[~has & held].mean()),
        })
    pd.DataFrame(rows).to_csv(out / "new_terminology.csv", index=False)


def make_figures(adv, out: Path, base_dir: Path) -> list[str]:
    """Three figures, each drawn from a CSV in the same folder."""
    import matplotlib.pyplot as plt

    viz._style()
    figures = out / "figures"
    names = viz.cluster_names(pd.read_csv(base_dir / "tables" / "cluster_summary.csv", keep_default_na=False,
                                          dtype={"suggested_label": str, "term_label": str}))
    made = []

    # A: bootstrap bands for the focus clusters
    unc = pd.read_csv(out / "trend_uncertainty.csv")
    focus = [c for c in adv["focus_clusters"] if c in set(unc["cluster_id"])]
    fig, axes = plt.subplots(1, len(focus), figsize=(3.4 * len(focus), 3.4), sharey=True, squeeze=False)
    for ax, c in zip(axes[0], focus):
        part = unc[unc["cluster_id"] == c].sort_values("year")
        ax.fill_between(part["year"], 100 * part["bootstrap_ci_low"], 100 * part["bootstrap_ci_high"], color="#cde2fb")
        ax.plot(part["year"], 100 * part["share"], color=viz.SERIES[0], marker="o", linewidth=2)
        ax.set_title(names.get(c, f"C{c}"), fontsize=9)
        ax.set_xticks(part["year"])
        ax.tick_params(axis="x", labelsize=8)
        ax.set_ylim(0, None)
    axes[0][0].set_ylabel("% of that year's clustered documents")
    fig.suptitle("Within-year share of four clusters with 95% bootstrap bands (model fixed)", fontweight="bold", y=1.02)
    made.append(viz._save(fig, figures / "figA_focus_trends_bootstrap.png",
                          "Bands: stratified-by-year document bootstrap, 1,000 repetitions. They show sampling variability "
                          "of the clustered sample only, not model or population uncertainty.").name)

    # B: validation comparison of K and LSA alternatives
    runs = pd.read_csv(out / "validation_runs.csv")
    runs["config"] = np.where(runs["representation"] == "tfidf", "TF-IDF K=" + runs["k"].astype(str),
                              runs["representation"].str.upper().str.replace("LSA", "LSA-") + " K=" + runs["k"].astype(str))
    order = list(dict.fromkeys(runs["config"]))
    metrics = [("silhouette_val_tfidf_space", "Cosine silhouette (TF-IDF space)"), ("seed_ari_mean", "Seed ARI (3 pairs)"),
               ("ami_val", "Topic AMI")]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    baseline_name = [c for c in order if c.startswith("TF-IDF K=20")]
    for ax, (column, title) in zip(axes, metrics):
        stats = runs.groupby("config")[column].agg(["mean", "min", "max"]).reindex(order)
        colors = [viz.SERIES[0] if c in baseline_name else viz.MUTED for c in order]
        ax.hlines(range(len(order)), stats["min"], stats["max"], color=colors, linewidth=2)
        ax.scatter(stats["mean"], range(len(order)), color=colors, s=45, zorder=3)
        ax.set_yticks(range(len(order)), order if ax is axes[0] else [""] * len(order))
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", visible=False)
    fig.suptitle("Validation-year comparison (fitted 2019-2022, scored on 2023); baseline in blue", fontweight="bold", y=1.03)
    made.append(viz._save(fig, figures / "figB_k_and_lsa_validation.png",
                          "Dot = mean over 3 seeds, line = range over seeds (for ARI: the mean of 3 seed pairs). "
                          "Axes do not start at 0. Post-hoc sensitivity analysis, not model selection.").name)

    # C: drift audit
    drift = pd.read_csv(out / "temporal_drift_audit.csv")
    drift = drift[~drift["comparison"].str.endswith("_pairs")]
    labels = {"development_full_other_seed": "All 2019-2023 papers, other seed",
              "development_subsample_size_matched": "Size-matched subsample of 2019-2023 papers",
              "heldout_refit": "2024-2025 papers themselves"}
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    for y, kind in enumerate(labels):
        values = drift.loc[drift["comparison"] == kind, "ari_vs_frozen"]
        color = viz.SERIES[1] if kind == "heldout_refit" else viz.SERIES[0]
        ax.scatter(values, [y] * len(values), color=color, s=50, zorder=3)
        ax.text(values.max() + 0.02, y, f"mean {values.mean():.2f}", va="center", fontsize=8.5, color=viz.INK_2)
    ax.set_yticks(range(len(labels)), list(labels.values()))
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("ARI with the frozen model's partition of the same 2024-2025 papers")
    ax.grid(axis="y", visible=False)
    ax.set_title("Agreement with the frozen model, by what the comparison model was fitted on")
    fig.tight_layout()
    made.append(viz._save(fig, figures / "figC_drift_audit.png",
                          "Each dot is one model (K=20) in the frozen 2019-2023 TF-IDF space. ARI is chance-corrected "
                          "pair agreement, not a percentage of documents.").name)
    return made


def stage_analyze(config, adv, inputs, base: Path, out: Path) -> dict[str, Any]:
    start = time.perf_counter()
    docs = inputs.documents
    assignments = pd.read_csv(out / "alt_model_assignments.csv", dtype={"paper_id": str})
    if not assignments["paper_id"].equals(docs["paper_id"]):
        raise RuntimeError("alt_model_assignments.csv is not aligned with the documents; re-run --stage fit.")
    k0 = int(assignments["baseline"].max()) + 1
    analyze_trends(adv, docs, inputs.papers, assignments, k0, out)
    analyze_correspondence(config, docs, document_texts(docs, "combined"), assignments, k0, out)
    analyze_interpretation(adv, docs, base, assignments, k0, out)
    figures = make_figures(adv, out, base)
    return {"analysis_runtime_seconds": round(time.perf_counter() - start, 1), "figures": figures}


def stage_timing(config, adv, inputs, base: Path, out: Path, repeats: int = 3) -> dict[str, Any]:
    """Wall-clock breakdown of each pipeline step (training-period fit, one seed, K = baseline K).

    'Model fit' is K-Means only. 'Total pipeline' adds TF-IDF fitting and, for
    LSA, the SVD fit and the projection plus L2 normalisation.
    """
    docs = inputs.documents
    k0 = int(json.loads((base / "reports" / "selection_decision.json").read_text(encoding="utf-8"))["selected_k"])
    texts = document_texts(docs, "combined")
    role = docs["selection_role"].to_numpy()
    train = [t for t, r in zip(texts, role) if r == "train"]
    val = [t for t, r in zip(texts, role) if r == "validation"]
    rows = []
    for repeat in range(repeats):
        start = time.perf_counter()
        features = fit_features(train, config["tfidf"], "tfidf")
        x_val = features.vectorizer.transform(val)
        tfidf_seconds = time.perf_counter() - start
        for name, components in [("tfidf", None)] + [(f"lsa{n}", n) for n in adv["lsa_components"]]:
            svd, svd_seconds, _ = fit_svd(features.matrix, components, adv["svd_seed"])
            start = time.perf_counter()
            z_train, _ = lsa_project(svd, features.matrix), lsa_project(svd, x_val)
            project_seconds = time.perf_counter() - start if components else 0.0
            fit = fit_kmeans(z_train, KMeansSettings.from_config(config["kmeans"], k0, config["final"]["seed"]))
            rows.append({"representation": name, "k": k0, "repeat": repeat, "n_train": len(train), "n_validation": len(val),
                         "tfidf_fit_transform_seconds": tfidf_seconds, "svd_fit_seconds": svd_seconds,
                         "svd_project_and_normalize_seconds": project_seconds, "kmeans_fit_seconds": fit.fit_seconds,
                         "total_pipeline_seconds": tfidf_seconds + svd_seconds + project_seconds + fit.fit_seconds})
    table = pd.DataFrame(rows)
    table.to_csv(out / "runtime_breakdown.csv", index=False)
    return {"repeats": repeats, "kmeans_fits": len(rows)}


# ----------------------------------------------------------------------------- CLI


def run(mode: str = "full", stage: str = "all") -> dict[str, Any]:
    config = load_config(mode)
    adv = json.loads(ADVANCED_CONFIG.read_text(encoding="utf-8"))
    base = resolve(config["output_dir"])
    out = base / adv["output_subdir"]
    (out / "figures").mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(config)
    manifest_path = out / "experiment_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if stage in ("all", "fit"):
        manifest["fit"] = stage_fit(config, adv, inputs, base, out)
    if stage in ("all", "analyze"):
        manifest["analyze"] = stage_analyze(config, adv, inputs, base, out)
    if stage in ("all", "timing"):
        manifest["timing"] = stage_timing(config, adv, inputs, base, out)
    manifest.update({
        "mode": mode, "nature": "post-hoc sensitivity analyses; the K=20 baseline is unchanged",
        "advanced_config": adv, "dataset": inputs.dataset_report, "environment": environment_info(),
        "last_updated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    })
    _write_json(manifest_path, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2.1 audit experiments (post-hoc, baseline untouched)")
    parser.add_argument("--mode", choices=("quick", "full"), default="full")
    parser.add_argument("--stage", choices=("all", "fit", "analyze", "timing"), default="all")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run(args.mode, args.stage)
    return 0
