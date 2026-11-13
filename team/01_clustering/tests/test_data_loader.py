"""Input contract tests (synthetic data only)."""

import json

import pandas as pd
import pytest
from atlas_kmeans.data_loader import (
    DataValidationError,
    assign_split,
    check_documents_against_papers,
    file_sha256,
    load_documents,
    period_of,
    validate_documents,
    verify_manifest,
)

SPLIT = {"train_years": [2019, 2022], "validation_years": [2023, 2023], "heldout_years": [2024, 2025]}


def test_missing_required_column_is_rejected(documents):
    with pytest.raises(DataValidationError, match="combined_text"):
        validate_documents(documents.drop(columns="combined_text"))


def test_invalid_work_id_is_rejected(documents):
    documents.loc[0, "paper_id"] = "https://openalex.org/W1"
    with pytest.raises(DataValidationError, match="OpenAlex work IDs"):
        validate_documents(documents)


def test_exact_duplicate_rows_are_dropped(documents):
    doubled = pd.concat([documents, documents.iloc[:3]], ignore_index=True)
    result = validate_documents(doubled)
    assert len(result) == len(documents)
    assert result["paper_id"].is_unique


def test_conflicting_duplicate_ids_raise(documents):
    conflict = documents.iloc[[0]].assign(title="A different title")
    with pytest.raises(DataValidationError, match="conflicting"):
        validate_documents(pd.concat([documents, conflict], ignore_index=True))


def test_empty_text_is_rejected(documents):
    documents.loc[2, "combined_text"] = "   "
    with pytest.raises(DataValidationError, match="empty combined_text"):
        validate_documents(documents)


def test_paper_ids_and_na_like_text_are_preserved(tmp_path, documents):
    documents.loc[0, "title"] = "NA"
    documents.loc[0, "combined_text"] = "NA. " + documents.loc[0, "abstract"]
    path = tmp_path / "docs.csv"
    documents.to_csv(path, index=False)
    loaded = load_documents(path)
    assert loaded.loc[0, "title"] == "NA"
    assert loaded["paper_id"].tolist() == documents["paper_id"].tolist()


def test_missing_file_has_actionable_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset_archive install"):
        load_documents(tmp_path / "absent.csv")


def test_split_is_chronological_and_complete():
    years = pd.Series([2019, 2022, 2023, 2024, 2025])
    split = assign_split(years, SPLIT)
    assert split.tolist() == ["train", "train", "validation", "held_out", "held_out"]
    assert period_of(split).tolist() == ["development"] * 3 + ["held_out"] * 2


def test_year_outside_split_raises():
    with pytest.raises(DataValidationError, match="2018"):
        assign_split(pd.Series([2018]), SPLIT)


def test_manifest_hash_mismatch_raises(tmp_path):
    data = tmp_path / "clustering_documents.csv"
    data.write_text("paper_id\nW1\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": "v1", "files": {"clustering_documents.csv": {"sha256": "0" * 64}}}))
    with pytest.raises(DataValidationError, match="differ"):
        verify_manifest(manifest, {"clustering_documents.csv": data}, "v1")


def test_manifest_match_and_version(tmp_path):
    data = tmp_path / "clustering_documents.csv"
    data.write_text("paper_id\nW1\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"version": "v1", "files": {
        "clustering_documents.csv": {"sha256": file_sha256(data)}}}))
    report = verify_manifest(manifest, {"clustering_documents.csv": data}, "v1")
    assert report["manifest_checked"] and report["dataset_version"] == "v1"
    with pytest.raises(DataValidationError, match="version"):
        verify_manifest(manifest, {"clustering_documents.csv": data}, "v2")


def test_documents_must_be_eligible_papers(documents):
    from kmeans_synthetic import make_papers

    papers = make_papers(documents)
    assert set(check_documents_against_papers(documents, papers).values()) == {0}
    papers.loc[papers["paper_id"] == documents.loc[0, "paper_id"], "clustering_eligible"] = False
    with pytest.raises(DataValidationError):
        check_documents_against_papers(documents, papers)
