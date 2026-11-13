"""Load and validate the shared, read-only input files.

Nothing here writes to ``data/``. Files are read with ``keep_default_na=False``
so that empty cells stay empty strings (project convention) and texts such as
"None" or "NA" are not turned into missing values.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

DOCUMENT_COLUMNS = ["paper_id", "year", "title", "abstract", "combined_text"]
PAPER_METADATA_COLUMNS = [
    "paper_id",
    "year",
    "primary_topic",
    "publication_type",
    "language",
    "abstract_status",
    "clustering_eligible",
    "sampling_weight",
]
WORK_ID = re.compile(r"^W\d+$")
SPLIT_TRAIN = "train"
SPLIT_VALIDATION = "validation"
SPLIT_HELDOUT = "held_out"
PERIOD_DEVELOPMENT = "development"
PERIOD_HELDOUT = "held_out"


class DataValidationError(ValueError):
    """Raised when an input file breaks the documented data contract."""


def read_shared_csv(path: Path) -> pd.DataFrame:
    """Read a shared CSV with the project's missing-value convention."""
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}. Install the dataset release with "
            "'python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip' "
            "(see the repository README, section 'Getting the dataset')."
        )
    return pd.read_csv(path, keep_default_na=False, dtype={"paper_id": str})


def validate_documents(documents: pd.DataFrame) -> pd.DataFrame:
    """Check the clustering-document contract and resolve exact duplicate rows.

    Exact duplicate rows are dropped with a warning. Two rows that share a
    ``paper_id`` but differ in content are a contract violation and raise.
    """
    missing = [c for c in DOCUMENT_COLUMNS if c not in documents.columns]
    if missing:
        raise DataValidationError(f"Missing required columns: {missing}")
    documents = documents[DOCUMENT_COLUMNS].copy()

    bad_ids = ~documents["paper_id"].astype(str).str.match(WORK_ID)
    if bad_ids.any():
        examples = documents.loc[bad_ids, "paper_id"].head(3).tolist()
        raise DataValidationError(
            f"{int(bad_ids.sum())} paper IDs are not short OpenAlex work IDs, e.g. {examples}"
        )

    exact_duplicates = documents.duplicated(keep="first")
    if exact_duplicates.any():
        logger.warning("Dropping %d exact duplicate rows", int(exact_duplicates.sum()))
        documents = documents[~exact_duplicates]
    conflicting = documents["paper_id"].duplicated(keep=False)
    if conflicting.any():
        ids = sorted(documents.loc[conflicting, "paper_id"].unique())[:5]
        raise DataValidationError(
            f"paper_id values with conflicting content: {ids}. "
            "Fix the shared dataset rather than choosing a row silently."
        )

    try:
        documents["year"] = documents["year"].astype(int)
    except (TypeError, ValueError) as error:
        raise DataValidationError(f"Non-integer publication year: {error}") from error

    for column in ("title", "abstract", "combined_text"):
        documents[column] = documents[column].astype(str)
    empty = documents["combined_text"].str.strip() == ""
    if empty.any():
        raise DataValidationError(
            f"{int(empty.sum())} documents have empty combined_text; "
            "clustering_documents.csv should contain eligible papers only."
        )
    return documents.reset_index(drop=True)


def load_documents(path: Path) -> pd.DataFrame:
    """Load and validate ``clustering_documents.csv``."""
    return validate_documents(read_shared_csv(path))


def load_paper_metadata(path: Path) -> pd.DataFrame:
    """Load the interpretation metadata from ``papers.csv`` (never model input)."""
    papers = read_shared_csv(path)
    missing = [c for c in PAPER_METADATA_COLUMNS if c not in papers.columns]
    if missing:
        raise DataValidationError(f"papers.csv is missing columns: {missing}")
    if papers["paper_id"].duplicated().any():
        raise DataValidationError("papers.csv has duplicate paper_id values.")
    papers = papers[PAPER_METADATA_COLUMNS].copy()
    papers["year"] = papers["year"].astype(int)
    papers["clustering_eligible"] = papers["clustering_eligible"].astype(str) == "True"
    papers["sampling_weight"] = pd.to_numeric(papers["sampling_weight"], errors="raise")
    return papers


def check_documents_against_papers(documents: pd.DataFrame, papers: pd.DataFrame) -> dict[str, int]:
    """Confirm every document is an eligible paper with a matching year."""
    merged = documents[["paper_id", "year"]].merge(
        papers[["paper_id", "year", "clustering_eligible"]],
        on="paper_id",
        how="left",
        suffixes=("", "_papers"),
        indicator=True,
    )
    not_found = int((merged["_merge"] == "left_only").sum())
    year_mismatch = int((merged["year"] != merged["year_papers"]).sum()) - not_found
    not_eligible = int((~merged["clustering_eligible"].fillna(False).astype(bool)).sum()) - not_found
    eligible_missing = int(
        papers["clustering_eligible"].sum() - (merged["_merge"] == "both").sum()
    )
    result = {
        "documents_not_in_papers": not_found,
        "year_mismatches": year_mismatch,
        "documents_not_marked_eligible": not_eligible,
        "eligible_papers_missing_from_documents": eligible_missing,
    }
    if any(result.values()):
        raise DataValidationError(f"Documents and papers.csv disagree: {result}")
    return result


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(
    manifest_path: Path | None, files: dict[str, Path], expected_version: str | None
) -> dict[str, Any]:
    """Compare input files with the dataset manifest's recorded hashes.

    Returns a report. Raises if the version or any hash disagrees, because
    results computed on a different dataset must not be labelled as this one.
    """
    hashes = {name: file_sha256(path) for name, path in files.items()}
    report: dict[str, Any] = {"file_sha256": hashes, "manifest_checked": False}
    if manifest_path is None or not manifest_path.exists():
        report["dataset_version"] = "unverified"
        logger.warning("No dataset manifest found; input hashes recorded but not verified.")
        return report
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    version = manifest.get("version")
    if expected_version and version != expected_version:
        raise DataValidationError(
            f"Manifest version {version!r} differs from expected {expected_version!r}."
        )
    mismatched = [
        name
        for name, digest in hashes.items()
        if manifest.get("files", {}).get(name, {}).get("sha256") != digest
    ]
    if mismatched:
        raise DataValidationError(
            f"Files differ from {manifest_path.name}: {mismatched}. "
            "Run 'python -m src.shared.dataset_comparison --verify' and reinstall the release."
        )
    report.update({"manifest_checked": True, "dataset_version": version})
    return report


def assign_split(years: pd.Series, split_config: dict[str, list[int]]) -> pd.Series:
    """Label each year as train, validation or held_out (chronological)."""

    def label(year: int) -> str:
        for name, key in (
            (SPLIT_TRAIN, "train_years"),
            (SPLIT_VALIDATION, "validation_years"),
            (SPLIT_HELDOUT, "heldout_years"),
        ):
            start, end = split_config[key]
            if start <= year <= end:
                return name
        raise DataValidationError(f"Year {year} is outside every configured split.")

    return years.map(label)


def period_of(split: pd.Series) -> pd.Series:
    """Collapse train and validation into the development period."""
    return split.map(
        lambda value: PERIOD_HELDOUT if value == SPLIT_HELDOUT else PERIOD_DEVELOPMENT
    )
