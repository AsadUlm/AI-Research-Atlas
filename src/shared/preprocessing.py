"""Turn raw OpenAlex records into the shared tabular datasets.

Raw JSONL files are only ever read. ``papers.csv`` keeps every paper with a
valid ID, and quality problems are recorded as columns rather than by removing
rows. Filtered subsets, such as ``clustering_documents.csv``, are separate
files.

Three dataset versions exist, listed in ``DATASETS``. The main one is written to
``data/processed/``, and the smaller ones to subfolders.

Run from the repository root::

    python -m src.shared.preprocessing                  # main dataset
    python -m src.shared.preprocessing --dataset 5k

The pilot in ``data/processed/pilot_700/`` is frozen and is never rebuilt in
place, because the abstract rules have since been improved.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import logging
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
RAW_PILOT = RAW_DIR / "openalex_pilot.jsonl"
RAW_EXPANSION_5K = RAW_DIR / "openalex_expansion_5k.jsonl"
RAW_EXPANSION_20K = RAW_DIR / "openalex_expansion_20k.jsonl"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
PILOT_DIR = PROCESSED_DIR / "pilot_700"
SAMPLE_5K_DIR = PROCESSED_DIR / "sample_5k"

# Shortest abstract kept for clustering. About the 1st percentile of pilot
# abstracts; anything shorter gives TF-IDF too little to work with.
MIN_ABSTRACT_WORDS = 30
# Below this share of Latin letters, an abstract is not English even when
# OpenAlex labels the work English.
MIN_LATIN_SHARE = 0.8
# Citation strings and notices are short; real abstracts rarely match below it.
PLACEHOLDER_MAX_WORDS = 60
# Share of tokens that are common English words. Set on the 5,000-paper dataset,
# where it fell in an empty gap. On 20,000 papers the boundary is imperfect: a few
# flagged texts are English lists or notices, and a rare foreign abstract passes.
MIN_ENGLISH_WORD_SHARE = 0.10
ENGLISH_WORDS = frozenset(
    "the of and to in a is for that with on as are this we by an be from which it can".split()
)

SOURCE_KEYWORD = "keyword"
SOURCE_TOPIC = "topic"
SOURCE_PRIMARY_TOPIC = "primary_topic"

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_TOO_SHORT = "too_short"
STATUS_NON_LATIN = "non_latin"
STATUS_NON_ENGLISH = "non_english"
STATUS_PLACEHOLDER = "placeholder"

PAPERS_COLUMNS = [
    "paper_id",
    "title",
    "year",
    "publication_date",
    "abstract",
    "keywords",
    "topics",
    "primary_topic",
    "cited_by_count",
    # Additional columns: identifiers and quality flags.
    "primary_topic_id",
    "topic_ids",
    "keyword_ids",
    "publication_type",
    "language",
    "doi",
    "referenced_works_count",
    "abstract_word_count",
    "abstract_status",
    "clustering_eligible",
]
# Added only to versions built with run_dataset. The pilot keeps its schema.
PROVENANCE_COLUMNS = ["sampling_stage", "sampling_weight"]
PAPER_TOPICS_COLUMNS = ["paper_id", "year", "topic", "topic_source"]
CITATION_EDGES_COLUMNS = ["citing_paper_id", "cited_paper_id", "cited_paper_in_sample"]
CLUSTERING_COLUMNS = ["paper_id", "year", "title", "abstract", "combined_text"]


@dataclass(frozen=True)
class DatasetSpec:
    """One dataset version: its raw sources, in stage order, and its outputs."""

    version: str
    sources: tuple[tuple[str, Path], ...]
    output_dir: Path
    metadata_path: Path


DATASETS = {
    "pilot": DatasetSpec(
        "atlas-pilot-700",
        (("pilot", RAW_PILOT),),
        PILOT_DIR,
        RAW_DIR / "openalex_pilot_metadata.json",
    ),
    "5k": DatasetSpec(
        "atlas-v1.0-5k",
        (("pilot", RAW_PILOT), ("expansion_5k", RAW_EXPANSION_5K)),
        SAMPLE_5K_DIR,
        RAW_DIR / "openalex_sample_5k_metadata.json",
    ),
    "main": DatasetSpec(
        "atlas-v1.0-20k",
        (
            ("pilot", RAW_PILOT),
            ("expansion_5k", RAW_EXPANSION_5K),
            ("expansion_20k", RAW_EXPANSION_20K),
        ),
        PROCESSED_DIR,
        RAW_DIR / "openalex_main_metadata.json",
    ),
}

_WORK_ID = re.compile(r"(?:^|/)(W\d+)/?$", re.IGNORECASE)
_TOPIC_ID = re.compile(r"(?:^|/)(T\d+)/?$", re.IGNORECASE)
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_LATIN_WORD = re.compile(r"[a-z]+")
# "Abstract Meaning Representation" and similar begin with a real term.
_ABSTRACT_LABEL = re.compile(
    r"^\W*abstract\b(?!\s+(?:meaning|syntax|interpretation|argumentation|algebra|state))"
    r"[\s:.\-–—]*",
    re.IGNORECASE,
)
_REPOSITORY_HEADER = re.compile(r"^Author\(s\):.*?\|\s*Abstract:\s*", re.DOTALL)
_PLACEHOLDER = re.compile(
    r"\bProceedings of the\b"
    r"|\bsupplementary (?:data|material)\b"
    r"|\bapproved for publication\b"
    r"|\bsubmissions were accepted\b",
    re.IGNORECASE,
)
# Two or more "First Last," names at the start of the text: a citation string.
_NAME = r"[A-Z][\w'’-]+(?: [A-Z][\w'’.-]*){1,3}"
_AUTHOR_LIST = re.compile(rf"^(?:{_NAME}, ){{2,}}")


def normalize_work_id(value: Any) -> str | None:
    """Return the canonical short ID (``W123``), or None if there is not one."""
    if not isinstance(value, str):
        return None
    match = _WORK_ID.search(value.strip())
    return match.group(1).upper() if match else None


def normalize_topic_id(value: Any) -> str | None:
    """Return the canonical short topic ID (``T123``), or None."""
    if not isinstance(value, str):
        return None
    match = _TOPIC_ID.search(value.strip())
    return match.group(1).upper() if match else None


def reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str:
    """Rebuild text from an OpenAlex ``{word: [positions]}`` index."""
    if not inverted_index:
        return ""
    positions: dict[int, str] = {}
    for word, indexes in inverted_index.items():
        for index in indexes:
            positions[index] = word
    return " ".join(positions[index] for index in sorted(positions))


def clean_text(text: Any) -> str:
    """Remove markup, entities, control characters and extra whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = html.unescape(text)
    cleaned = _TAG.sub(" ", cleaned)
    cleaned = _CONTROL.sub(" ", cleaned)
    cleaned = unicodedata.normalize("NFC", cleaned)
    return " ".join(cleaned.split())


def clean_abstract(text: Any) -> str:
    """Clean an abstract and drop any leading "Abstract" label or header."""
    cleaned = clean_text(text)
    cleaned = _REPOSITORY_HEADER.sub("", cleaned)
    return _ABSTRACT_LABEL.sub("", cleaned, count=1).strip()


def latin_share(text: str) -> float:
    """Share of alphabetic characters written in Latin script."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    latin = sum("LATIN" in unicodedata.name(c, "") for c in letters)
    return latin / len(letters)


def english_word_share(text: str) -> float:
    """Share of tokens that are common English words."""
    words = _LATIN_WORD.findall(text.lower())
    if not words:
        return 0.0
    return sum(word in ENGLISH_WORDS for word in words) / len(words)


def abstract_status(abstract: str) -> str:
    """Classify an abstract's usefulness for text mining."""
    if not abstract:
        return STATUS_MISSING
    if latin_share(abstract) < MIN_LATIN_SHARE:
        return STATUS_NON_LATIN
    words = len(abstract.split())
    if words <= PLACEHOLDER_MAX_WORDS and (
        _PLACEHOLDER.search(abstract) or _AUTHOR_LIST.match(abstract)
    ):
        return STATUS_PLACEHOLDER
    if words < MIN_ABSTRACT_WORDS:
        return STATUS_TOO_SHORT
    if english_word_share(abstract) < MIN_ENGLISH_WORD_SHARE:
        return STATUS_NON_ENGLISH
    return STATUS_OK


def combine_text(title: str, abstract: str) -> str:
    """Join title and abstract for vectorizing, without URLs."""
    joined = f"{title.rstrip('.')}. {abstract}" if title else abstract
    return " ".join(_URL.sub(" ", joined).split())


def _labels(items: Iterable[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Clean label records, keeping the first of any repeated display name."""
    seen: set[str] = set()
    labels = []
    for item in items or []:
        name = clean_text(item.get("display_name"))
        if name and name not in seen:
            seen.add(name)
            labels.append({**item, "display_name": name})
    return labels


def to_json_list(values: list[Any]) -> str:
    """Encode a list for a CSV cell. Use ``parse_list`` to read it back."""
    return json.dumps(values, ensure_ascii=False)


def parse_list(cell: Any) -> list[Any]:
    """Decode a list column; empty and missing cells become an empty list."""
    if not isinstance(cell, str) or not cell.strip():
        return []
    return json.loads(cell)


def load_raw(path: Path) -> list[dict[str, Any]]:
    """Read JSONL records without modifying the file."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def deduplicate_works(
    records: Iterable[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep the first record per normalized ID and report everything else.

    Returns ``(unique_records, issues)``. Each issue names what was set aside,
    so no record disappears without a trace.
    """
    unique: dict[str, dict[str, Any]] = {}
    issues: list[dict[str, Any]] = []
    for position, record in enumerate(records):
        paper_id = normalize_work_id(record.get("id"))
        if paper_id is None:
            issues.append(
                {"position": position, "paper_id": None, "issue": "invalid_id",
                 "raw_id": record.get("id")}
            )
        elif paper_id in unique:
            conflict = record != unique[paper_id]
            issues.append(
                {"position": position, "paper_id": paper_id,
                 "issue": "duplicate_conflicting" if conflict else "duplicate_identical",
                 "raw_id": record.get("id")}
            )
        else:
            unique[paper_id] = record
    return list(unique.values()), issues


def build_paper_row(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one raw work to a ``papers.csv`` row."""
    keywords = _labels(record.get("keywords"))
    primary = record.get("primary_topic") or {}
    topics = _labels(record.get("topics"))
    abstract = clean_abstract(reconstruct_abstract(record.get("abstract_inverted_index")))
    status = abstract_status(abstract)
    title = clean_text(record.get("title"))
    references = record.get("referenced_works") or []
    return {
        "paper_id": normalize_work_id(record.get("id")),
        "title": title,
        "year": record.get("publication_year"),
        "publication_date": record.get("publication_date") or "",
        "abstract": abstract,
        "keywords": to_json_list([k["display_name"] for k in keywords]),
        "topics": to_json_list([t["display_name"] for t in topics]),
        "primary_topic": clean_text(primary.get("display_name")),
        "cited_by_count": record.get("cited_by_count"),
        "primary_topic_id": normalize_topic_id(primary.get("id")) or "",
        "topic_ids": to_json_list([normalize_topic_id(t.get("id")) for t in topics]),
        "keyword_ids": to_json_list([k.get("id") for k in keywords]),
        "publication_type": record.get("type") or "",
        "language": record.get("language") or "",
        "doi": record.get("doi") or "",
        "referenced_works_count": len(references),
        "abstract_word_count": len(abstract.split()),
        "abstract_status": status,
        "clustering_eligible": bool(title) and status == STATUS_OK,
    }


def build_papers(records: list[dict[str, Any]]) -> pd.DataFrame:
    rows = [build_paper_row(record) for record in records]
    return pd.DataFrame(rows, columns=PAPERS_COLUMNS).astype({"year": "Int64"})


def build_paper_topics(records: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per paper-label association.

    The primary topic is also the first of a work's topics, so it appears once
    as ``primary_topic`` and the rest appear as ``topic``. Keywords are kept
    apart even when their text equals a topic name.
    """
    rows = []
    for record in records:
        paper_id = normalize_work_id(record.get("id"))
        year = record.get("publication_year")
        primary = clean_text((record.get("primary_topic") or {}).get("display_name"))
        if primary:
            rows.append((paper_id, year, primary, SOURCE_PRIMARY_TOPIC))
        for topic in _labels(record.get("topics")):
            if topic["display_name"] != primary:
                rows.append((paper_id, year, topic["display_name"], SOURCE_TOPIC))
        for keyword in _labels(record.get("keywords")):
            rows.append((paper_id, year, keyword["display_name"], SOURCE_KEYWORD))
    return pd.DataFrame(rows, columns=PAPER_TOPICS_COLUMNS).astype({"year": "Int64"})


def build_citation_edges(records: list[dict[str, Any]]) -> tuple[pd.DataFrame, int]:
    """Directed ``citing -> cited`` edges, including papers outside the sample.

    Returns the edges and how many unusable reference IDs were skipped.
    """
    sample = {normalize_work_id(record.get("id")) for record in records}
    rows = []
    skipped = 0
    for record in records:
        citing = normalize_work_id(record.get("id"))
        seen: set[str] = set()
        for reference in record.get("referenced_works") or []:
            cited = normalize_work_id(reference)
            if cited is None:
                skipped += 1
            elif cited not in seen:
                seen.add(cited)
                rows.append((citing, cited, cited in sample))
    return pd.DataFrame(rows, columns=CITATION_EDGES_COLUMNS), skipped


def build_clustering_documents(papers: pd.DataFrame) -> pd.DataFrame:
    """Subset of papers with usable text. No vectorizing happens here."""
    documents = papers.loc[papers["clustering_eligible"], ["paper_id", "year", "title", "abstract"]]
    documents = documents.copy()
    documents["combined_text"] = [
        combine_text(title, abstract)
        for title, abstract in zip(documents["title"], documents["abstract"])
    ]
    return documents[CLUSTERING_COLUMNS].reset_index(drop=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_outputs(
    records: list[dict[str, Any]],
    output_dir: Path,
    paper_columns: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Build the four shared tables and write them to ``output_dir``."""
    papers = build_papers(records)
    for name, values in (paper_columns or {}).items():
        papers[name] = values
    paper_topics = build_paper_topics(records)
    edges, skipped_references = build_citation_edges(records)
    documents = build_clustering_documents(papers)

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "papers": papers,
        "paper_topics": paper_topics,
        "citation_edges": edges,
        "clustering_documents": documents,
    }
    for name, frame in outputs.items():
        # Fixed line endings keep Git diffs clean across operating systems.
        frame.to_csv(output_dir / f"{name}.csv", index=False, lineterminator="\n")
    return {**outputs, "skipped_references": skipped_references}


def run_preprocessing(raw_path: Path, output_dir: Path) -> dict[str, Any]:
    """Build one raw file into the shared tables, with no sampling columns.

    Both paths are required, so that no default can replace a dataset.
    """
    raw_records = load_raw(raw_path)
    records, issues = deduplicate_works(raw_records)
    outputs = _write_outputs(records, output_dir)
    papers, paper_topics = outputs["papers"], outputs["paper_topics"]
    edges, documents = outputs["citation_edges"], outputs["clustering_documents"]
    skipped_references = outputs["skipped_references"]

    report = {
        "raw_file": raw_path.name,
        "raw_records": len(raw_records),
        "papers": len(papers),
        "duplicate_records": sum(i["issue"].startswith("duplicate") for i in issues),
        "invalid_id_records": sum(i["issue"] == "invalid_id" for i in issues),
        "record_issues": issues,
        "skipped_reference_ids": skipped_references,
        "paper_topic_rows": len(paper_topics),
        "citation_edges": len(edges),
        "clustering_documents": len(documents),
        "abstract_status_counts": papers["abstract_status"].value_counts().to_dict(),
    }
    (output_dir / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def sampling_weights(metadata: dict[str, Any]) -> dict[int, float]:
    """Population works represented by one sampled paper, per year."""
    return {
        row["year"]: row["population_matching_filter"] / row["collected"]
        for row in metadata["per_year"]
    }


def run_dataset(name: str = "main") -> dict[str, Any]:
    """Build a dataset version with provenance columns and a manifest."""
    if name == "pilot":
        raise ValueError("The pilot is frozen. Build a copy with run_preprocessing instead.")
    spec = DATASETS[name]

    started = time.perf_counter()
    raw_records: list[dict[str, Any]] = []
    stage_of: dict[str, str] = {}
    for stage, path in spec.sources:
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} is not in data/raw/. It is not tracked by Git: "
                "see docs/data_collection.md for how to obtain it."
            )
        for record in load_raw(path):
            raw_records.append(record)
            stage_of.setdefault(normalize_work_id(record.get("id")) or "", stage)
    loaded = time.perf_counter()

    records, issues = deduplicate_works(raw_records)
    metadata = json.loads(spec.metadata_path.read_text(encoding="utf-8"))
    weights = sampling_weights(metadata)
    paper_ids = [normalize_work_id(record["id"]) for record in records]
    extra = {
        "sampling_stage": [stage_of[paper_id] for paper_id in paper_ids],
        "sampling_weight": [
            round(weights[record["publication_year"]], 4) for record in records
        ],
    }
    outputs = _write_outputs(records, spec.output_dir, extra)
    papers = outputs["papers"]
    finished = time.perf_counter()

    tables = ("papers", "paper_topics", "citation_edges", "clustering_documents")
    manifest = {
        "version": spec.version,
        "definition_fingerprint": metadata["definition"]["fingerprint"],
        "collection_timestamp_utc": metadata["collection_timestamp_utc"],
        "raw_files": {path.name: file_sha256(path) for _, path in spec.sources},
        "preprocessing": {
            "min_abstract_words": MIN_ABSTRACT_WORDS,
            "min_latin_share": MIN_LATIN_SHARE,
            "placeholder_max_words": PLACEHOLDER_MAX_WORDS,
            "min_english_word_share": MIN_ENGLISH_WORD_SHARE,
        },
        "files": {
            f"{table}.csv": {
                "rows": len(outputs[table]),
                "bytes": (spec.output_dir / f"{table}.csv").stat().st_size,
                "sha256": file_sha256(spec.output_dir / f"{table}.csv"),
            }
            for table in tables
        },
    }
    (spec.output_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    report = {
        "version": spec.version,
        "raw_records": len(raw_records),
        "papers": len(papers),
        "papers_by_stage": papers["sampling_stage"].value_counts().to_dict(),
        "duplicate_records": sum(i["issue"].startswith("duplicate") for i in issues),
        "invalid_id_records": sum(i["issue"] == "invalid_id" for i in issues),
        "record_issues": issues,
        "skipped_reference_ids": outputs["skipped_references"],
        "paper_topic_rows": len(outputs["paper_topics"]),
        "citation_edges": len(outputs["citation_edges"]),
        "clustering_documents": len(outputs["clustering_documents"]),
        "abstract_status_counts": papers["abstract_status"].value_counts().to_dict(),
        "performance_seconds": {
            "load_raw": round(loaded - started, 2),
            "build_and_write": round(finished - loaded, 2),
        },
    }
    (spec.output_dir / "preprocessing_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the shared processed datasets")
    parser.add_argument("--dataset", choices=("5k", "main"), default="main")
    parser.add_argument("--raw", type=Path, help="build one raw file instead")
    parser.add_argument("--output-dir", type=Path, help="required with --raw")
    args = parser.parse_args(argv)
    if bool(args.raw) != bool(args.output_dir):
        parser.error("--raw and --output-dir must be given together")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    if args.raw:
        report = run_preprocessing(args.raw, args.output_dir)
    else:
        report = run_dataset(args.dataset)
    print(json.dumps({k: v for k, v in report.items() if k != "record_issues"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
