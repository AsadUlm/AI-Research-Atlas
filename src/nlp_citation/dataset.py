"""Freeze the validated cursor checkpoint and build sparse citation datasets."""

from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import platform
import sqlite3
import subprocess
import tempfile
from array import array
from collections import Counter, defaultdict
from contextlib import ExitStack, closing
from datetime import date
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from src.shared.ai_definition import PUBLICATION_TYPES
from src.shared.preprocessing import build_paper_row, file_sha256, normalize_work_id

from .collect import (
    PAGE_SIZE,
    QUERY,
    ROOT,
    STATE,
    TOPICS,
    VERSION,
    canonical,
    digest,
    memberships,
    now,
    open_state,
    page_params,
    pages,
    request_key,
    usage,
)

PROCESSED = ROOT / "data" / "processed"
CUTOFF = "2023-12-31"
MANIFEST = "dataset_manifest.json"
LEGACY_MEMBERS = frozenset(
    {
        "nodes.csv",
        "historical_nodes.csv",
        "papers.csv",
        "edges.csv",
        "historical_edges.csv",
        "heldout_reference_edges.csv",
        "topic_memberships.csv",
        "source_works.jsonl.gz",
        "degree_distribution.csv",
        "coverage_by_year.csv",
        "graph_statistics.json",
        "collection_report.json",
        "overlap.json",
    }
)
SCHEMA_VERSION = 2
DOCS = ROOT / "docs" / "nlp_citation"
PACKAGED_DOCS = {
    "DATA_DICTIONARY.md": "data_dictionary.md",
    "INSTALL.md": "pagerank_handoff.md",
}
MEMBERS = (
    LEGACY_MEMBERS | set(PACKAGED_DOCS) | {"cursor_pages.csv", "validation_report.json"}
)
NODE_KEYS = ("paper_id", "year", "publication_date")
TOPIC_FIELDS = ("paper_id", "topic_id", "is_primary")
PAGE_FIELDS = (
    "page",
    "records",
    "api_count",
    "fetched_at_utc",
    "response_sha256",
    "terminal",
)
EDGE_FIELDS = (
    "citing_paper_id",
    "cited_paper_id",
    "citing_year",
    "cited_year",
    "citing_publication_date",
    "cited_publication_date",
    "chronology",
)
NODE_FIELDS = (
    "paper_id",
    "openalex_id",
    "title",
    "year",
    "publication_date",
    "publication_type",
    "language",
    "doi",
    "primary_topic_id",
    "primary_topic",
    "abstract",
    "has_abstract",
    "abstract_status",
    "clustering_eligible",
    "present_day_cited_by_count",
    "openalex_referenced_works_count",
    "reference_list_available",
    "is_retracted",
    "source_updated_date",
)


def json_file(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def csv_writer(stack: ExitStack, path: Path, columns: tuple[str, ...]):
    writer = csv.writer(
        stack.enter_context(path.open("w", encoding="utf-8", newline="")),
        lineterminator="\n",
    )
    writer.writerow(columns)
    return writer


def stage(
    source: sqlite3.Connection, staged: sqlite3.Connection, out: Path, *, pilot: bool
) -> dict:
    staged.executescript("""
        CREATE TABLE works (id TEXT PRIMARY KEY, payload TEXT, page INTEGER, fetched TEXT);
        CREATE TABLE duplicates (id TEXT, payload TEXT, page INTEGER, fetched TEXT);
        CREATE INDEX duplicate_work_id ON duplicates (id, page);
    """)
    counts = Counter()
    api_counts = set()
    observed_pages = set()
    terminal = False
    first_at = last_at = last_count = last_hash = None
    with ExitStack() as stack, staged:
        report = csv_writer(stack, out / "cursor_pages.csv", PAGE_FIELDS)
        for page_no, (cursor, works, meta) in enumerate(
            pages(source, max_pages=2 if pilot else None), 1
        ):
            ids = [normalize_work_id(work["id"]) for work in works]
            signature = digest(canonical(sorted(ids)))
            if signature in observed_pages:
                raise ValueError(
                    "Repeated work IDs constitute an entire replayed cursor page"
                )
            observed_pages.add(signature)
            counts["pages"] += 1
            counts["raw_rows"] += len(works)
            terminal = meta["next_cursor"] is None
            counts["short_nonterminal_pages"] += int(
                not terminal and len(works) < PAGE_SIZE
            )
            last_count = meta["count"]
            api_counts.add(last_count)
            fetched, checksum = source.execute(
                "SELECT timestamp, sha256 FROM responses WHERE key=?",
                (request_key("/works", page_params(cursor)),),
            ).fetchone()
            first_at = first_at or fetched
            last_at = fetched
            last_hash = checksum
            report.writerow(
                (page_no, len(works), last_count, fetched, checksum, terminal)
            )
            for pid, work in zip(ids, works):
                if pid is None:
                    raise ValueError("Invalid work identifier")
                publication(work)
                payload = canonical(work)
                observation = (pid, payload, page_no, fetched)
                claim = staged.execute(
                    "INSERT OR IGNORE INTO works VALUES (?, ?, ?, ?)", observation
                )
                if not claim.rowcount:
                    staged.execute(
                        "INSERT INTO duplicates VALUES (?, ?, ?, ?)", observation
                    )
                    previous = staged.execute(
                        "SELECT payload FROM works WHERE id=?", (pid,)
                    ).fetchone()[0]
                    counts["duplicate_work_rows"] += 1
                    counts["duplicate_work_metadata_conflicts"] += int(
                        previous != payload
                    )
    unique = staged.execute("SELECT COUNT(*) FROM works").fetchone()[0]
    if not unique:
        raise ValueError("No checkpoint records")
    if not pilot and not terminal:
        raise ValueError("Cannot freeze census: incomplete cursor chain")
    if not pilot and len(api_counts) == 1 and counts["raw_rows"] != last_count:
        raise ValueError(
            "Cursor exhausted, but raw rows disagree with a stable API count"
        )
    return {
        **counts,
        "duplicate_work_rows": counts["duplicate_work_rows"],
        "duplicate_work_metadata_conflicts": counts[
            "duplicate_work_metadata_conflicts"
        ],
        "api_counts": sorted(api_counts),
        "terminal_page_api_count": last_count if terminal else None,
        "unique_works": unique,
        "unique_minus_terminal_api_count": unique - last_count if terminal else None,
        "terminal_cursor_seen": terminal,
        "terminal_response_sha256": last_hash if terminal else None,
        "first_page_fetched_at_utc": first_at,
        "last_page_fetched_at_utc": last_at,
        "usage": usage(source),
        "canonical_observation": "first occurrence in the saved cursor chain",
    }


def publication(work: dict) -> tuple[int, str]:
    year, stamp = work["publication_year"], work.get("publication_date") or ""
    if (
        type(year) is not int
        or not 2019 <= year <= 2025
        or work.get("type") not in PUBLICATION_TYPES
        or work.get("language") != "en"
        or work.get("is_retracted") is not False
    ):
        raise ValueError("Work violates the census population filter")
    if stamp:
        value = date.fromisoformat(stamp)
        if value.year != year or value.isoformat() != stamp:
            raise ValueError("Publication date/year mismatch")
    return year, stamp


def export_nodes(
    staged: sqlite3.Connection, out: Path
) -> tuple[dict, list, set, dict, Counter, dict]:
    ids: dict[str, int] = {}
    dates, eligible = [], set()
    stats, topic_counts, pairs = Counter(), Counter(), Counter()
    yearly = defaultdict(Counter)
    duplicate_ids = {
        row[0] for row in staged.execute("SELECT DISTINCT id FROM duplicates")
    }
    with ExitStack() as stack:
        nodes = csv_writer(stack, out / "nodes.csv", NODE_KEYS)
        historical_nodes = csv_writer(stack, out / "historical_nodes.csv", NODE_KEYS)
        metadata = csv_writer(stack, out / "papers.csv", NODE_FIELDS)
        topics = csv_writer(stack, out / "topic_memberships.csv", TOPIC_FIELDS)
        binary = stack.enter_context((out / "source_works.jsonl.gz").open("wb"))
        zipped = stack.enter_context(
            gzip.GzipFile(
                filename="", fileobj=binary, mode="wb", compresslevel=6, mtime=0
            )
        )
        raw = stack.enter_context(
            io.TextIOWrapper(zipped, encoding="utf-8", newline="\n")
        )
        for pid, payload, page_no, fetched in staged.execute(
            "SELECT * FROM works ORDER BY id"
        ):
            work = json.loads(payload)
            year, stamp = publication(work)
            ids[pid] = len(dates)
            dates.append((year, stamp))
            row = build_paper_row(work)
            selected_topics = memberships(work)
            extra_rows = []
            if pid in duplicate_ids:
                for extra, extra_page, extra_fetched in staged.execute(
                    "SELECT payload, page, fetched FROM duplicates WHERE id=? ORDER BY page, rowid",
                    (pid,),
                ):
                    extra_work = json.loads(extra)
                    selected_topics.update(memberships(extra_work))
                    extra_rows.append(
                        {
                            "page": extra_page,
                            "fetched_at_utc": extra_fetched,
                            "canonical_observation": False,
                            "work": extra_work,
                        }
                    )
            selected = sorted(selected_topics)
            if not selected:
                raise ValueError(f"Missing selected topic membership: {pid}")
            if row["clustering_eligible"]:
                eligible.add(pid)
            for field in (
                "title",
                "doi",
                "primary_topic_id",
                "publication_date",
                "abstract",
                "publication_type",
                "language",
            ):
                stats[f"missing_{field}"] += int(not row[field])
            references = work.get("referenced_works")
            if references is not None and not isinstance(references, list):
                raise ValueError(f"Invalid reference list: {pid}")
            yearly[year].update(
                papers=1,
                with_references=int(bool(references)),
                with_abstracts=int(bool(row["abstract"])),
                clustering_eligible=int(row["clustering_eligible"]),
            )
            stats["papers_with_references"] += int(bool(references))
            stats["missing_reference_lists"] += int(references is None)
            stats["missing_present_day_cited_by_count"] += int(
                work.get("cited_by_count") is None
            )
            stats["missing_source_updated_date"] += int(not work.get("updated_date"))
            stats["selected_memberships"] += len(selected)
            stats["works_in_multiple_selected_topics"] += int(len(selected) > 1)
            values = {
                **row,
                "openalex_id": f"https://openalex.org/{pid}",
                "has_abstract": bool(row["abstract"]),
                "present_day_cited_by_count": work.get("cited_by_count"),
                "openalex_referenced_works_count": work.get("referenced_works_count"),
                "reference_list_available": references is not None,
                "is_retracted": work["is_retracted"],
                "source_updated_date": work.get("updated_date"),
            }
            nodes.writerow((pid, year, stamp))
            if stamp and stamp <= CUTOFF:
                historical_nodes.writerow((pid, year, stamp))
            metadata.writerow(values[field] for field in NODE_FIELDS)
            for i, tid in enumerate(selected):
                topics.writerow((pid, tid, tid == row["primary_topic_id"]))
                topic_counts[tid] += 1
                pairs.update(f"{tid}|{other}" for other in selected[i + 1 :])
            raw.write(
                canonical(
                    {
                        "page": page_no,
                        "fetched_at_utc": fetched,
                        "canonical_observation": True,
                        "work": work,
                    }
                )
                + "\n"
            )
            for extra_row in extra_rows:
                raw.write(canonical(extra_row) + "\n")
    stats["clustering_eligible"] = len(eligible)
    return (
        ids,
        dates,
        eligible,
        yearly,
        stats,
        {
            "membership_counts": dict(sorted(topic_counts.items())),
            "pair_membership_counts": dict(sorted(pairs.items())),
        },
    )


def chronology(year: int, stamp: str, other_year: int, other_stamp: str) -> str:
    if year < other_year:
        return "inverted_year"
    if year > other_year:
        return "consistent"
    if not (stamp and other_stamp):
        return "unknown_chronology"
    return "inverted_same_year_date" if stamp < other_stamp else "consistent"


def export_edges(
    staged: sqlite3.Connection,
    out: Path,
    ids: dict,
    dates: list,
    yearly: dict,
    stats: Counter,
) -> tuple[array, array]:
    src, dst = array("i"), array("i")
    exclusions = (
        "duplicate_edges",
        "self_loops",
        "invalid_endpoints",
        "external_references",
    )
    stats.update(
        dict.fromkeys(
            (
                *exclusions,
                "raw_reference_entries",
                "inverted_year",
                "inverted_same_year_date",
                "unknown_chronology",
                "historical_edges",
                "heldout_edges",
            ),
            0,
        )
    )
    with ExitStack() as stack:
        edges, historical, heldout = [
            csv_writer(stack, out / name, EDGE_FIELDS)
            for name in (
                "edges.csv",
                "historical_edges.csv",
                "heldout_reference_edges.csv",
            )
        ]
        for pid, payload in staged.execute("SELECT id, payload FROM works ORDER BY id"):
            i = ids[pid]
            year, stamp = dates[i]
            refs = json.loads(payload).get("referenced_works") or []
            valid = [ref for value in refs if (ref := normalize_work_id(value))]
            unique = sorted(set(valid))
            stats["raw_reference_entries"] += len(refs)
            stats["invalid_endpoints"] += len(refs) - len(valid)
            stats["duplicate_edges"] += len(valid) - len(unique)
            for target in unique:
                if pid == target:
                    stats["self_loops"] += 1
                    continue
                j = ids.get(target)
                if j is None:
                    stats["external_references"] += 1
                    continue
                other_year, other_stamp = dates[j]
                status = chronology(year, stamp, other_year, other_stamp)
                if status != "consistent":
                    stats[status] += 1
                row = (pid, target, year, other_year, stamp, other_stamp, status)
                edges.writerow(row)
                src.append(i)
                dst.append(j)
                yearly[year]["internal_outgoing_edges"] += 1
                yearly[other_year]["internal_incoming_edges"] += 1
                if (
                    status == "consistent"
                    and stamp
                    and other_stamp
                    and other_stamp <= CUTOFF
                ):
                    if stamp <= CUTOFF:
                        historical.writerow(row)
                        stats["historical_edges"] += 1
                    elif year in (2024, 2025):
                        heldout.writerow(row)
                        stats["heldout_edges"] += 1
    if stats["raw_reference_entries"] != sum(stats[k] for k in exclusions) + len(src):
        raise ValueError("Reference counts do not reconcile")
    return src, dst


def graph_statistics(out: Path, n: int, src: array, dst: array) -> dict:
    a, b = np.asarray(src, dtype=np.int32), np.asarray(dst, dtype=np.int32)
    indegree, outdegree = np.bincount(b, minlength=n), np.bincount(a, minlength=n)
    graph = csr_matrix((np.ones(len(a), dtype=bool), (a, b)), shape=(n, n))
    weak, labels = connected_components(graph, directed=True, connection="weak")
    strong, strong_labels = connected_components(
        graph, directed=True, connection="strong"
    )
    if graph.nnz != len(a):
        raise ValueError("Duplicate edge in sparse representation")
    with ExitStack() as stack:
        writer = csv_writer(
            stack, out / "degree_distribution.csv", ("direction", "degree", "n_nodes")
        )
        for label, degrees in (("in", indegree), ("out", outdegree)):
            values, counts = np.unique(degrees, return_counts=True)
            writer.writerows(
                (label, int(value), int(count)) for value, count in zip(values, counts)
            )
    isolated = int(np.count_nonzero((indegree + outdegree) == 0))
    dangling = int(np.count_nonzero(outdegree == 0))
    return {
        "nodes": n,
        "internal_edges": len(a),
        "in_degree": {
            "mean": float(indegree.mean()),
            "max": int(indegree.max()),
            "p50": float(np.median(indegree)),
            "p99": float(np.percentile(indegree, 99)),
        },
        "out_degree": {
            "mean": float(outdegree.mean()),
            "max": int(outdegree.max()),
            "p50": float(np.median(outdegree)),
            "p99": float(np.percentile(outdegree, 99)),
        },
        "isolated_nodes": isolated,
        "isolated_share": isolated / n,
        "dangling_nodes": dangling,
        "dangling_share": dangling / n,
        "weak_components": weak,
        "strong_components": strong,
        "largest_weak_component_nodes": int(np.bincount(labels).max()),
        "largest_weak_component_share": float(np.bincount(labels).max() / n),
        "largest_strong_component_share": float(np.bincount(strong_labels).max() / n),
        "sparse_csr_bytes": graph.indptr.nbytes
        + graph.indices.nbytes
        + graph.data.nbytes,
    }


def overlap(ids: set[str], eligible: set[str]) -> dict:
    sources = {
        "original_20k_and_apriori_transactions": "data/processed/papers.csv",
        "original_clustering_eligible": "data/processed/clustering_documents.csv",
        "frozen_cluster_assignments": "team/01_clustering/results/tables/paper_clusters.csv",
        "pagerank_development_graph": "data/processed/citation_feasibility/topic_census_T12262_nodes.csv",
    }
    sets = {}
    result = {
        "graph_n": len(ids),
        "text_eligible_under_original_preprocessing": len(eligible),
    }
    for name, path in sources.items():
        ref = ROOT / path
        if not ref.is_file():
            result[name] = None
            continue
        with ref.open(encoding="utf-8", newline="") as source:
            sets[name] = {row["paper_id"] for row in csv.DictReader(source)}
        n = len(sets[name])
        shared = len(ids & sets[name])
        result[name] = {
            "original_n": n,
            "shared_n": shared,
            "share_of_original": shared / n if n else None,
            "share_of_graph": shared / len(ids),
        }
    dev = sets.get("pagerank_development_graph")
    original = sets.get("original_20k_and_apriori_transactions")
    assigned = sets.get("frozen_cluster_assignments")
    if dev is not None and original is not None and assigned is not None:
        result["development_graph_original_overlap"] = {
            "nodes": len(dev),
            "original_20k": len(dev & original),
            "cluster_assignments": len(dev & assigned),
        }
    return result


def verify(directory: Path, *, require_complete: bool = False) -> dict:
    manifest = json.loads((directory / MANIFEST).read_text(encoding="utf-8"))
    legacy_pilot = manifest["schema_version"] == 1 and manifest["status"] == "pilot"
    expected_members = LEGACY_MEMBERS if legacy_pilot else MEMBERS
    if (
        manifest["version"] != VERSION
        or (manifest["schema_version"] != SCHEMA_VERSION and not legacy_pilot)
        or manifest["status"] not in {"pilot", "complete"}
        or (
            manifest["status"] == "complete"
            and manifest.get("terminal_cursor_seen") is not True
        )
        or (require_complete and manifest["status"] != "complete")
        or set(manifest["files"]) != expected_members
    ):
        raise ValueError("Incompatible, incomplete or malformed dataset manifest")
    for name, expected in manifest["files"].items():
        target = directory / name
        if (
            target.stat().st_size != expected["bytes"]
            or file_sha256(target) != expected["sha256"]
        ):
            raise ValueError(f"Dataset hash or size mismatch: {name}")
    if not legacy_pilot:
        report = json.loads(
            (directory / "validation_report.json").read_text(encoding="utf-8")
        )
        if (
            report["status"] != "verified"
            or report["distinct_work_ids_checked"] != manifest["records"]["nodes"]
            or report["terminal_cursor_seen"] != manifest["terminal_cursor_seen"]
        ):
            raise ValueError("Dataset validation report and manifest disagree")
    return manifest


def freeze(state: Path, target: Path, *, pilot: bool) -> dict:
    if target.exists():
        raise FileExistsError(f"Frozen output already exists: {target}")
    preflight = json.loads((state / "preflight.json").read_text(encoding="utf-8"))
    if preflight["query"] != QUERY:
        raise ValueError("Preflight query differs from active configuration")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=target.parent, prefix=".nlp-build-"
    ) as scratch:
        temporary = Path(scratch)
        out = temporary / "bundle"
        out.mkdir()
        with (
            closing(open_state(state)) as source,
            closing(sqlite3.connect(temporary / "works.sqlite")) as staged,
        ):
            collection = stage(source, staged, out, pilot=pilot)
            ids, dates, eligible, yearly, stats, topics = export_nodes(staged, out)
            src, dst = export_edges(staged, out, ids, dates, yearly, stats)
        graph = {
            **graph_statistics(out, len(ids), src, dst),
            **stats,
            "historical_cutoff": CUTOFF,
            "historical_nodes_with_known_dates": sum(
                bool(d) and d <= CUTOFF for _, d in dates
            ),
            "scope": "development pilot"
            if pilot
            else "exhausted live OpenAlex topic-union cursor",
            "internal_reference_share": len(src) / stats["raw_reference_entries"]
            if stats["raw_reference_entries"]
            else None,
        }
        year_cols = (
            "papers",
            "with_references",
            "with_abstracts",
            "clustering_eligible",
            "internal_outgoing_edges",
            "internal_incoming_edges",
        )
        with ExitStack() as stack:
            writer = csv_writer(
                stack, out / "coverage_by_year.csv", ("year", *year_cols)
            )
            writer.writerows(
                (year, *(yearly[year][key] for key in year_cols))
                for year in range(2019, 2026)
            )
        for resource, doc in PACKAGED_DOCS.items():
            (out / resource).write_bytes((DOCS / doc).read_bytes())
        json_file(out / "graph_statistics.json", graph)
        json_file(out / "overlap.json", overlap(set(ids), eligible))
        report = {**collection, **topics, "preflight": preflight}
        if not pilot:
            for name, key in (
                ("latest_run.json", "collection_run"),
                ("catalog_audit.json", "catalog_audit"),
            ):
                evidence = state / name
                if evidence.is_file():
                    report[key] = json.loads(evidence.read_text(encoding="utf-8"))
            audit = report.get("catalog_audit")
            if audit is not None and (
                audit["terminal_response_sha256"]
                != collection["terminal_response_sha256"]
                or audit["unique_works"] != graph["nodes"]
                or audit["boundary"]["population"] != graph["external_references"]
            ):
                raise ValueError(
                    "Catalog audit does not describe this frozen collection"
                )
        json_file(out / "collection_report.json", report)
        from .validation import validate_exports

        json_file(
            out / "validation_report.json", validate_exports(out, graph, collection)
        )
        manifest = {
            "version": VERSION,
            "schema_version": SCHEMA_VERSION,
            "status": "pilot" if pilot else "complete",
            "built_at_utc": now(),
            "source": "OpenAlex API",
            "query": QUERY,
            "topic_ids": list(TOPICS),
            "year_range": [2019, 2025],
            "source_collection_started_at": collection["first_page_fetched_at_utc"],
            "source_collection_finished_at": collection["last_page_fetched_at_utc"],
            "terminal_cursor_seen": collection["terminal_cursor_seen"],
            "source_git_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
            "source_code_sha256": {
                name: file_sha256(Path(__file__).with_name(name))
                for name in (
                    "collect.py",
                    "dataset.py",
                    "validation.py",
                    "catalog_audit.py",
                )
            },
            "environment": {
                "python": platform.python_version(),
                **{p: version(p) for p in ("numpy", "scipy", "pandas", "requests")},
            },
            "records": {
                "nodes": len(ids),
                "edges": len(src),
                "raw_references": stats["raw_reference_entries"],
                **{
                    key: stats[key]
                    for key in (
                        "selected_memberships",
                        "historical_edges",
                        "heldout_edges",
                    )
                },
            },
            "api_usage": collection["usage"],
            "files": {
                name: {
                    "sha256": file_sha256(out / name),
                    "bytes": (out / name).stat().st_size,
                }
                for name in sorted(MEMBERS)
            },
        }
        json_file(out / MANIFEST, manifest)
        verify(out, require_complete=not pilot)
        out.rename(target)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "verify"))
    parser.add_argument("--state", type=Path, default=STATE)
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    default = PROCESSED / (f"{VERSION}-pilot" if args.pilot else VERSION)
    directory = args.directory or default
    result = (
        freeze(args.state, directory, pilot=args.pilot)
        if args.mode == "freeze"
        else verify(directory, require_complete=not args.pilot)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
