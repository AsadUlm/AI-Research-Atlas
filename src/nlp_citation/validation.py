"""Independently stream and reconcile a citation bundle against its frozen work records."""

from __future__ import annotations

import csv
import gzip
import json
from collections import Counter
from collections.abc import Iterator
from contextlib import ExitStack
from itertools import groupby
from pathlib import Path

from src.shared.preprocessing import normalize_topic_id, normalize_work_id

from .collect import memberships
from .dataset import (
    CUTOFF,
    EDGE_FIELDS,
    NODE_FIELDS,
    NODE_KEYS,
    PAGE_FIELDS,
    TOPIC_FIELDS,
    chronology,
    publication,
)


def rows(
    stack: ExitStack, out: Path, name: str, header: tuple[str, ...]
) -> Iterator[list[str]]:
    reader = csv.reader(
        stack.enter_context((out / name).open(encoding="utf-8", newline=""))
    )
    if next(reader, []) != list(header):
        raise ValueError(f"Unexpected CSV columns: {name}")
    return reader


def check_row(
    stream: Iterator[list[str]], expected: list[str], description: str
) -> None:
    if next(stream, None) != expected:
        raise ValueError(f"Exported {description} disagrees with the frozen source")


def load_nodes(out: Path, graph: dict) -> dict[str, tuple[int, str]]:
    nodes = {}
    previous = ""
    with ExitStack() as stack:
        full = rows(stack, out, "nodes.csv", NODE_KEYS)
        historical = rows(stack, out, "historical_nodes.csv", NODE_KEYS)
        known_historical = 0
        for record in full:
            paper, year, stamp = record
            if paper <= previous or normalize_work_id(paper) != paper:
                raise ValueError("Unsorted, duplicate or malformed node ID")
            previous = paper
            nodes[paper] = int(year), stamp
            if stamp and stamp <= CUTOFF:
                check_row(historical, record, "historical node")
                known_historical += 1
        if (
            next(historical, None) is not None
            or known_historical != graph["historical_nodes_with_known_dates"]
        ):
            raise ValueError("Unexpected historical node count")
    if len(nodes) != graph["nodes"]:
        raise ValueError("Unexpected node count")
    return nodes


def check_cursor_report(out: Path, collection: dict) -> None:
    page_count = raw_rows = 0
    terminal = False
    api_counts = set()
    with ExitStack() as stack:
        for page_count, row in enumerate(
            rows(stack, out, "cursor_pages.csv", PAGE_FIELDS), 1
        ):
            page, records, api_count, timestamp, response_hash, is_terminal = row
            if (
                int(page) != page_count
                or len(response_hash) != 64
                or terminal
                or is_terminal not in {"True", "False"}
                or not timestamp
            ):
                raise ValueError("Invalid cursor ledger row or terminal marker")
            raw_rows += int(records)
            api_counts.add(int(api_count))
            terminal = is_terminal == "True"
    if (
        page_count != collection["pages"]
        or raw_rows != collection["raw_rows"]
        or api_counts != set(collection["api_counts"])
        or terminal != collection["terminal_cursor_seen"]
    ):
        raise ValueError("Cursor ledger does not reconcile with collection report")


def check_metadata(
    paper: dict[str, str], pid: str, year: int, stamp: str, work: dict
) -> None:
    expected = {
        "paper_id": pid,
        "openalex_id": f"https://openalex.org/{pid}",
        "year": str(year),
        "publication_date": stamp,
        "publication_type": work["type"],
        "language": work["language"],
        "doi": work.get("doi") or "",
        "is_retracted": "False",
        "reference_list_available": str(work.get("referenced_works") is not None),
        "has_abstract": str(bool(paper["abstract"])),
    }
    if any(paper[key] != value for key, value in expected.items()):
        raise ValueError(f"Derived paper metadata disagrees with source: {pid}")


def validate_exports(out: Path, graph: dict, collection: dict) -> dict:
    csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024**2))
    nodes = load_nodes(out, graph)
    check_cursor_report(out, collection)
    counts: Counter = Counter()
    audited_nodes = iter(nodes.items())
    with ExitStack() as stack:
        papers = rows(stack, out, "papers.csv", NODE_FIELDS)
        topics = rows(stack, out, "topic_memberships.csv", TOPIC_FIELDS)
        edges = rows(stack, out, "edges.csv", EDGE_FIELDS)
        historical = rows(stack, out, "historical_edges.csv", EDGE_FIELDS)
        heldout = rows(stack, out, "heldout_reference_edges.csv", EDGE_FIELDS)
        raw = stack.enter_context(
            gzip.open(out / "source_works.jsonl.gz", "rt", encoding="utf-8")
        )
        groups = groupby(
            map(json.loads, raw),
            key=lambda row: normalize_work_id(row["work"].get("id")),
        )
        for pid, observations in groups:
            first = next(observations)
            expected_id, expected_dates = next(audited_nodes, (None, None))
            if (
                pid is None
                or pid != expected_id
                or first["canonical_observation"] is not True
            ):
                raise ValueError(
                    "Canonical source records do not match the ordered node set"
                )
            work = first["work"]
            year, stamp = publication(work)
            if (year, stamp) != expected_dates:
                raise ValueError("Node publication date disagrees with frozen source")
            paper = next(papers, [])
            if len(paper) != len(NODE_FIELDS):
                raise ValueError("Missing or malformed paper row")
            check_metadata(dict(zip(NODE_FIELDS, paper)), pid, year, stamp, work)
            counts["nodes"] += 1
            counts["source_observations"] += 1
            topic_ids = memberships(work)
            primary = normalize_topic_id((work.get("primary_topic") or {}).get("id"))
            for item in observations:
                if (
                    item["canonical_observation"] is not False
                    or item["page"] < first["page"]
                ):
                    raise ValueError("Duplicate observation provenance is invalid")
                topic_ids |= memberships(item["work"])
                counts["source_observations"] += 1
            for topic in sorted(topic_ids):
                check_row(
                    topics, [pid, topic, str(topic == primary)], "topic membership"
                )
                counts["selected_memberships"] += 1

            references = work.get("referenced_works") or []
            targets = [tid for ref in references if (tid := normalize_work_id(ref))]
            unique = set(targets)
            counts["raw_reference_entries"] += len(references)
            counts["invalid_endpoints"] += len(references) - len(targets)
            counts["duplicate_edges"] += len(targets) - len(unique)
            counts["self_loops"] += int(pid in unique)
            for cited in sorted(unique - {pid}):
                if cited not in nodes:
                    counts["external_references"] += 1
                    continue
                cited_year, cited_date = nodes[cited]
                status = chronology(year, stamp, cited_year, cited_date)
                edge = [
                    pid,
                    cited,
                    str(year),
                    str(cited_year),
                    stamp,
                    cited_date,
                    status,
                ]
                check_row(edges, edge, "internal citation")
                counts["internal_edges"] += 1
                if status != "consistent":
                    counts[status] += 1
                if (
                    status == "consistent"
                    and stamp
                    and cited_date
                    and cited_date <= CUTOFF
                ):
                    if stamp <= CUTOFF:
                        check_row(historical, edge, "historical citation")
                        counts["historical_edges"] += 1
                    elif year in (2024, 2025):
                        check_row(heldout, edge, "held-out citation")
                        counts["heldout_edges"] += 1
        if any(
            next(stream, None) is not None
            for stream in (audited_nodes, papers, topics, edges, historical, heldout)
        ):
            raise ValueError("Trailing records in one or more exported tables")
    if counts.pop("source_observations") != collection["raw_rows"]:
        raise ValueError("Frozen observations do not reconcile with the cursor pages")
    for key in (
        "nodes",
        "selected_memberships",
        "raw_reference_entries",
        "invalid_endpoints",
        "duplicate_edges",
        "self_loops",
        "external_references",
        "internal_edges",
        "inverted_year",
        "inverted_same_year_date",
        "unknown_chronology",
        "historical_edges",
        "heldout_edges",
    ):
        if counts[key] != graph[key]:
            raise ValueError(
                f"Graph statistic disagrees with independently checked files: {key}"
            )
    return {
        "status": "verified",
        "terminal_cursor_seen": collection["terminal_cursor_seen"],
        "raw_source_observations_checked": collection["raw_rows"],
        "distinct_work_ids_checked": counts["nodes"],
        "duplicate_source_observations_retained": collection["duplicate_work_rows"],
        "api_count_varied": len(collection["api_counts"]) > 1,
        "validated_counts": {key: counts[key] for key in sorted(counts)},
        "checks": [
            "cursor ledger totals and terminal marker",
            "node uniqueness and canonical source ID equality",
            "canonical paper metadata and every selected topic membership",
            "internal, external, duplicate, invalid and self-reference accounting",
            "full edge orientation and dates derived directly from frozen references",
            "exact historical and held-out filters applied to separate output tables",
        ],
    }
