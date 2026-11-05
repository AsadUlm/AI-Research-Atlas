"""Build and install the shared dataset archive (``atlas-v1.0-20k.zip``).

The archive holds the processed data the three team members need, with paths
relative to the repository root, so unpacking it at the root puts every file in
place. Raw API records are not included: they are large and only needed to
rebuild the processed files.

The ZIP is deterministic: same inputs give the same bytes, so its SHA-256 can be
published and checked.

Run from the repository root::

    python -m src.shared.dataset_archive build
    python -m src.shared.dataset_archive install path/to/atlas-v1.0-20k.zip
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

from src.shared.dataset_comparison import verify_manifest
from src.shared.preprocessing import REPO_ROOT, file_sha256

ARCHIVE_NAME = "atlas-v1.0-20k.zip"
DIST_DIR = REPO_ROOT / "dist"
INDEX_NAME = "ARCHIVE_CONTENTS.json"
README_NAME = "ARCHIVE_README.txt"
FIXED_TIME = (2026, 11, 5, 0, 0, 0)  # constant, so rebuilding gives identical bytes

REQUIRED_FOLDERS = ("sample_5k", "citation_feasibility")
MAIN_TABLES = ("papers", "paper_topics", "citation_edges", "clustering_documents")
POPULATION_TABLES = (
    "population_by_year.csv",
    "population_by_area_year.csv",
    "population_by_topic_year.csv",
    "population_by_type_year.csv",
    "population_snapshot.json",
    "topic_sample_vs_population.csv",
)

README_TEXT = """AI Research Atlas: dataset archive atlas-v1.0-20k
================================================

20,006 OpenAlex papers, 2019-2025, 2,858 per year. Collected 2026-11-05.

Install: unzip this file at the repository root (the folder holding README.md).
Paths inside are relative to it. Or run:

    python -m src.shared.dataset_archive install atlas-v1.0-20k.zip

Then check the files against the manifest:

    python -m src.shared.dataset_comparison --verify

Contents
  data/processed/              main dataset: papers, paper_topics, citation_edges,
                               clustering_documents, dataset_manifest.json
  data/processed/sample_5k/    5,005-paper subset, for faster development runs
  data/processed/citation_feasibility/
                               two small test graphs for Member 3
  data/raw/*_metadata.json     exact queries, seeds and timestamps
  results/tables/population_*  OpenAlex population counts, for growth analysis
  docs/data_dictionary.md      every column
  ARCHIVE_CONTENTS.json        SHA-256 of every file in this archive

Not included: raw API records (about 108 MB). They are only needed to rebuild
the processed files. Collecting again returns different papers, so share the
stored files and do not recollect.

Load CSVs with keep_default_na=False. Equal yearly sample sizes cannot show
growth: use the population tables, or sampling_weight in papers.csv.
"""


def archive_members() -> list[Path]:
    """Repository-relative paths of every file in the archive, sorted."""
    processed = Path("data/processed")
    paths = [processed / f"{name}.csv" for name in MAIN_TABLES]
    paths += [processed / "dataset_manifest.json", processed / "preprocessing_report.json"]
    for folder in REQUIRED_FOLDERS:
        directory = REPO_ROOT / processed / folder
        if directory.is_dir():
            paths += sorted(
                p.relative_to(REPO_ROOT)
                for p in directory.iterdir()
                if p.is_file() and p.name != ".gitkeep"
            )
    paths += [
        Path("data/raw/openalex_main_metadata.json"),
        Path("data/raw/openalex_sample_5k_metadata.json"),
        Path("data/raw/openalex_pilot_metadata.json"),
    ]
    paths += [Path("results/tables") / name for name in POPULATION_TABLES]
    paths.append(Path("docs/data_dictionary.md"))
    return sorted(set(paths), key=lambda p: p.as_posix())


def _add(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, FIXED_TIME)
    info.compress_type = zipfile.ZIP_DEFLATED
    info.external_attr = 0o644 << 16
    archive.writestr(info, data)


def build(output_dir: Path = DIST_DIR) -> dict[str, object]:
    """Verify the data, then write the archive and its checksum file."""
    problems = verify_manifest()
    if problems:
        raise SystemExit("Refusing to archive; dataset differs from manifest: " + "; ".join(problems))
    members = archive_members()
    missing = [p.as_posix() for p in members if not (REPO_ROOT / p).is_file()]
    for folder in REQUIRED_FOLDERS:
        if not any(p.as_posix().startswith(f"data/processed/{folder}/") for p in members):
            missing.append(f"data/processed/{folder}/ (empty or absent)")
    if missing:
        raise SystemExit(f"Missing files: {missing}")

    contents = {
        p.as_posix(): {
            "bytes": (REPO_ROOT / p).stat().st_size,
            "sha256": file_sha256(REPO_ROOT / p),
        }
        for p in members
    }
    index = {"archive": ARCHIVE_NAME, "dataset_version": "atlas-v1.0-20k", "files": contents}
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / ARCHIVE_NAME
    with zipfile.ZipFile(target, "w") as archive:
        _add(archive, README_NAME, README_TEXT.encode("utf-8"))
        _add(archive, INDEX_NAME, json.dumps(index, indent=2).encode("utf-8"))
        for path in members:
            _add(archive, path.as_posix(), (REPO_ROOT / path).read_bytes())

    digest = file_sha256(target)
    checksum_file = output_dir / f"{ARCHIVE_NAME}.sha256"
    # "hash  name" with two spaces: the format `sha256sum -c` reads.
    checksum_file.write_text(f"{digest}  {ARCHIVE_NAME}\n", encoding="utf-8", newline="\n")
    return {"archive": str(target), "sha256": digest, "bytes": target.stat().st_size,
            "files": len(members), "checksum_file": str(checksum_file)}


def install(archive_path: Path, destination: Path = REPO_ROOT) -> list[str]:
    """Unpack into ``destination`` after checking every file; return problems.

    Nothing is written unless the archive is complete and every hash matches.
    """
    with zipfile.ZipFile(archive_path) as archive:
        index = json.loads(archive.read(INDEX_NAME))
        problems = []
        payload = {}
        for name, entry in index["files"].items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                problems.append(f"{name}: unsafe path")
                continue
            try:
                data = archive.read(name)
            except KeyError:
                problems.append(f"{name}: missing from archive")
                continue
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                problems.append(f"{name}: hash differs")
            payload[name] = data
    if problems:
        return problems
    for name, data in payload.items():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or install the dataset archive")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    add = sub.add_parser("install")
    add.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        print(json.dumps(build(), indent=2))
        return 0
    problems = install(args.archive)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    problems = verify_manifest()
    print("\n".join(problems) or "Installed. All dataset files match the manifest.")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
