"""End-to-end pipeline test on synthetic inputs, plus configuration checks.

Named ``test_clustering_pipeline.py`` (not ``test_pipeline.py``) so it does
not clash with Team Member 3's test module of that name.
"""

import json

import pandas as pd
import pytest
from atlas_kmeans.config import ConfigError, config_fingerprint, load_config
from atlas_kmeans.pipeline import run
from kmeans_synthetic import HELDOUT_ONLY_TERM, write_synthetic_project


@pytest.fixture(scope="module")
def pipeline_run(tmp_path_factory):
    """Run all stages once on synthetic data and return the output folder."""
    project = write_synthetic_project(tmp_path_factory.mktemp("pipeline"))
    run("quick", "all", project["config"])
    return project


def _tables(project):
    return project["results"] / "tables"


def test_paper_clusters_schema_and_ids(pipeline_run):
    clusters = pd.read_csv(_tables(pipeline_run) / "paper_clusters.csv", dtype={"paper_id": str}, keep_default_na=False)
    documents = pd.read_csv(pipeline_run["documents"], dtype={"paper_id": str}, keep_default_na=False)
    required = ["paper_id", "year", "cluster_id", "dataset_split", "distance_to_centroid"]
    assert set(required) <= set(clusters.columns)
    assert sorted(clusters["paper_id"]) == sorted(documents["paper_id"])  # IDs preserved, none invented
    assert clusters["paper_id"].is_unique
    k = json.loads((pipeline_run["results"] / "reports" / "selection_decision.json").read_text())["selected_k"]
    assert clusters["cluster_id"].between(0, k - 1).all()
    assert set(clusters["dataset_split"]) == {"development", "held_out"}
    assert (clusters.loc[clusters["year"] >= 2024, "dataset_split"] == "held_out").all()


def test_summary_and_yearly_tables(pipeline_run):
    summary = pd.read_csv(_tables(pipeline_run) / "cluster_summary.csv", keep_default_na=False)
    for column in ["cluster_id", "paper_count", "share_of_eligible", "top_terms", "representative_paper_ids",
                   "suggested_label", "label_status"]:
        assert column in summary.columns
    assert summary["share_of_eligible"].sum() == pytest.approx(1.0)
    yearly = pd.read_csv(_tables(pipeline_run) / "cluster_yearly_distribution.csv")
    for column in ["year", "cluster_id", "count", "within_year_share", "eligible_documents", "sampled_papers"]:
        assert column in yearly.columns
    assert yearly.groupby("year")["within_year_share"].sum().round(9).eq(1).all()
    assert (yearly["sampled_papers"] > yearly["eligible_documents"]).all()  # 2 ineligible papers per year


def test_comparison_and_stability_tables(pipeline_run):
    comparison = pd.read_csv(_tables(pipeline_run) / "model_comparison.csv")
    for column in ["configuration", "representation", "k", "seed", "silhouette_val_cosine", "train_inertia",
                   "fit_seconds", "nmi_val_primary_topic", "run_mode"]:
        assert column in comparison.columns
    assert set(comparison["method"]) == {"kmeans", "random_uniform_baseline", "size_matched_permutation_baseline"}
    assert (comparison["run_mode"] == "quick").all()
    stability = pd.read_csv(_tables(pipeline_run) / "stability_results.csv")
    assert {"seed", "resample"} == set(stability["stability_type"])
    assert stability["ari"].between(-1, 1).all()


def test_selection_never_sees_heldout_years(pipeline_run):
    decision = json.loads((pipeline_run["results"] / "reports" / "selection_decision.json").read_text())
    documents = pd.read_csv(pipeline_run["documents"])
    assert decision["held_out_data_used"] is False
    assert decision["n_train"] + decision["n_validation"] == int((documents["year"] <= 2023).sum())


def test_final_vocabulary_is_fitted_on_development_years_only(pipeline_run):
    model = json.loads((pipeline_run["results"] / "models" / "final_kmeans_model.json").read_text())
    assert HELDOUT_ONLY_TERM not in model["vocabulary"]
    assert model["metadata"]["fitted_on_years"].startswith("development")


def test_all_figures_and_metadata_written(pipeline_run):
    figures = sorted(p.name for p in (pipeline_run["results"] / "figures").glob("*.png"))
    assert len(figures) == 8
    metadata = json.loads((pipeline_run["results"] / "reports" / "run_metadata.json").read_text())
    assert metadata["mode"] == "quick" and "QUICK" in metadata["result_label"]
    assert metadata["environment"]["scikit_learn"]
    assert set(metadata["stages"]) == {"inspect", "experiments", "final", "figures"}


def test_final_stage_refuses_changed_selection_config(pipeline_run, tmp_path):
    config = json.loads(pipeline_run["config"].read_text())
    config["modes"]["quick"]["kmeans"]["seeds"] = [1, 3]
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(config))
    with pytest.raises(RuntimeError, match="configuration changed"):
        run("quick", "final", changed)


def test_configuration_is_reproducible_and_validated(tmp_path):
    first, second = load_config("full"), load_config("full")
    assert config_fingerprint(first) == config_fingerprint(second)
    quick = load_config("quick")
    assert quick["kmeans"]["k_values"] != first["kmeans"]["k_values"]
    assert quick["tfidf"] == first["tfidf"]  # quick mode overrides only what it names
    with pytest.raises(ConfigError):
        load_config("fast")
    bad = json.loads(json.dumps(first))
    bad.pop("mode")
    bad["split"]["validation_years"] = [2021, 2021]
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ConfigError, match="chronological"):
        load_config("full", path)


def test_exclusion_sensitivity_skips_when_too_few_documents_remain(documents):
    from atlas_kmeans.clustering import KMeansSettings
    from atlas_kmeans.config import load_config
    from atlas_kmeans.pipeline import exclusion_sensitivity

    config = load_config("full")
    docs = documents.assign(dataset_split=["development" if y <= 2023 else "held_out" for y in documents["year"]])
    flags = pd.DataFrame({name: True for name in config["sensitivity"]["exclude_quality_flags"]}, index=docs.index)
    result = exclusion_sensitivity(config, docs, flags, docs["combined_text"].tolist(),
                                   {"text": "combined", "weighting": "tfidf"}, KMeansSettings(k=3, seed=1), None)
    assert result["skipped"] is True and result["documents_flagged"] == len(docs)
