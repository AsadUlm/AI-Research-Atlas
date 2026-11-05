"""Bounded test of whether a citation graph could support PageRank later.

This measures graph structure and estimates scale. It computes no ranks.

Two small designs are measured:

* ``pilot_one_hop``: the 700 pilot papers plus every work they cite.
* ``topic_census``: every work in one allow-listed topic, a closed community.

The one-hop data also shows how many references land inside the AI definition,
which allows larger graphs to be estimated without collecting them. The whole
1.15-million-work population is deliberately not downloaded.

Edges keep their direction (``citing -> cited``) and both publication dates.
Reference lists are today's OpenAlex records, so a graph cut at a date is a
reconstruction. It is not what could have been observed on that date.

Run from the repository root::

    python -m src.shared.citation_feasibility
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.shared import ai_definition as ai
from src.shared.openalex_client import (
    MAX_PER_PAGE,
    PILOT_JSONL,
    RAW_DIR,
    TABLES_DIR,
    ClientSettings,
    OpenAlexClient,
    OpenAlexError,
)
from src.shared.preprocessing import (
    PROCESSED_DIR,
    load_raw,
    normalize_topic_id,
    normalize_work_id,
)

logger = logging.getLogger(__name__)

RAW_OUTPUT = RAW_DIR / "citation_feasibility"
PROCESSED_OUTPUT = PROCESSED_DIR / "citation_feasibility"

# Chosen for being one coherent, recent community small enough for the bound.
CENSUS_TOPIC = "T12262"
NODE_FIELDS = (
    "id",
    "publication_year",
    "publication_date",
    "type",
    "language",
    "is_retracted",
    "primary_topic",
    "cited_by_count",
    "referenced_works",
)
CENSUS_FIELDS = ("id", "publication_year", "publication_date", "referenced_works")
SNAPSHOT_DATE = "2023-12-31"
BOOTSTRAP_DRAWS = 1000
BOOTSTRAP_SEED = 331
# 4-byte column index per edge and 8-byte row pointer per node (compressed
# sparse row), with 4-byte values if weights are stored.
BYTES_PER_EDGE = 8
BYTES_PER_NODE = 8
CREDITS_PER_DAY_USABLE = 9000  # 10,000 less the client's safety floor


def batches(ids: Iterable[str], size: int = MAX_PER_PAGE) -> Iterable[list[str]]:
    ordered = sorted(ids)
    for start in range(0, len(ordered), size):
        yield ordered[start : start + size]


def fetch_works(client: OpenAlexClient, ids: Iterable[str]) -> list[dict[str, Any]]:
    """Fetch works by ID. Sorted batches keep the cached pages reusable."""
    records: list[dict[str, Any]] = []
    for batch in batches(ids):
        body = client.get(
            "/works",
            {
                "filter": f"openalex:{'|'.join(batch)}",
                "per_page": MAX_PER_PAGE,
                "select": ",".join(NODE_FIELDS),
            },
        )
        records.extend(body.get("results", []))
    return records


def references_of(record: dict[str, Any]) -> list[str]:
    """Distinct cited IDs, excluding self-citations and unusable IDs."""
    citing = normalize_work_id(record.get("id"))
    cited: dict[str, None] = {}
    for reference in record.get("referenced_works") or []:
        paper_id = normalize_work_id(reference)
        if paper_id and paper_id != citing:
            cited[paper_id] = None
    return list(cited)


def in_definition(record: dict[str, Any]) -> bool:
    """Would this work meet the collection filter?"""
    primary = normalize_topic_id((record.get("primary_topic") or {}).get("id"))
    return (
        primary in ai.INCLUDED_TOPICS
        and record.get("publication_year") in ai.YEARS
        and record.get("type") in ai.PUBLICATION_TYPES
        and record.get("language") == "en"
        and not record.get("is_retracted")
    )


def build_graph(records: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Nodes, directed edges inside the node set, and references leaving it."""
    nodes = pd.DataFrame(
        {
            "paper_id": [normalize_work_id(r["id"]) for r in records],
            "year": [r.get("publication_year") for r in records],
            "publication_date": [r.get("publication_date") or "" for r in records],
        }
    ).drop_duplicates("paper_id")
    known = set(nodes["paper_id"])
    dates = dict(zip(nodes["paper_id"], nodes["publication_date"]))
    years = dict(zip(nodes["paper_id"], nodes["year"]))
    rows = []
    outside = 0
    seen: set[str] = set()
    for record in records:
        citing = normalize_work_id(record["id"])
        if citing in seen:
            continue
        seen.add(citing)
        for cited in references_of(record):
            if cited in known:
                rows.append(
                    (citing, cited, dates[citing], dates[cited], years[citing], years[cited])
                )
            else:
                outside += 1
    edges = pd.DataFrame(
        rows,
        columns=[
            "citing_paper_id",
            "cited_paper_id",
            "citing_date",
            "cited_date",
            "citing_year",
            "cited_year",
        ],
    )
    return nodes, edges, outside


def component_sizes(nodes: Iterable[str], edges: pd.DataFrame) -> list[int]:
    """Weakly connected component sizes, largest first (union-find)."""
    parent = {node: node for node in nodes}

    def find(node: str) -> str:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for citing, cited in zip(edges["citing_paper_id"], edges["cited_paper_id"]):
        parent[find(citing)] = find(cited)
    return sorted(Counter(find(node) for node in parent).values(), reverse=True)


def graph_metrics(nodes: pd.DataFrame, edges: pd.DataFrame, references_outside: int) -> dict[str, Any]:
    """Structure of a directed graph. Computes no PageRank scores."""
    node_count = len(nodes)
    edge_count = len(edges)
    out_degree = edges["citing_paper_id"].value_counts()
    in_degree = edges["cited_paper_id"].value_counts()
    linked = set(out_degree.index) | set(in_degree.index)
    sizes = component_sizes(nodes["paper_id"], edges)
    pairs = set(zip(edges["citing_paper_id"], edges["cited_paper_id"]))
    reciprocal = sum((b, a) in pairs for a, b in pairs) // 2
    backward = int((edges["citing_year"] < edges["cited_year"]).sum())
    references_total = edge_count + references_outside
    return {
        "nodes": node_count,
        "directed_edges": edge_count,
        "isolated_nodes": node_count - len(linked),
        "isolated_nodes_pct": round(100 * (node_count - len(linked)) / node_count, 2),
        "density": edge_count / (node_count * (node_count - 1)) if node_count > 1 else 0.0,
        "mean_out_degree": round(edge_count / node_count, 2),
        "weak_components": len(sizes),
        "largest_component_nodes": sizes[0],
        "largest_component_pct": round(100 * sizes[0] / node_count, 2),
        "dangling_nodes_no_outgoing": node_count - len(out_degree),
        "dangling_nodes_pct": round(100 * (node_count - len(out_degree)) / node_count, 2),
        "max_in_degree": int(in_degree.max()) if len(in_degree) else 0,
        "references_inside_graph": edge_count,
        "references_outside_graph": references_outside,
        "share_of_references_inside_pct": round(100 * edge_count / references_total, 2)
        if references_total
        else 0.0,
        "reciprocal_pairs": reciprocal,
        "edges_citing_year_before_cited_year": backward,
        "edges_as_of_2023_12_31": int(
            ((edges["citing_date"] != "") & (edges["citing_date"] <= SNAPSHOT_DATE)).sum()
        ),
    }


def expansion_bias(
    seeds: list[dict[str, Any]], neighbours: list[dict[str, Any]], sample: pd.DataFrame
) -> dict[str, Any]:
    """How the one-hop set differs from a random sample of the definition."""
    years = pd.Series([r.get("publication_year") for r in neighbours], dtype="float")
    cited = pd.Series([r.get("cited_by_count") or 0 for r in neighbours], dtype="float")
    inside = sum(in_definition(r) for r in neighbours)
    topics = Counter(
        ((r.get("primary_topic") or {}).get("display_name") or "(no topic)") for r in neighbours
    )
    return {
        "seed_papers": len(seeds),
        "seed_papers_with_references": sum(bool(references_of(r)) for r in seeds),
        "neighbours_fetched": len(neighbours),
        "neighbours_inside_definition": inside,
        "neighbours_inside_definition_pct": round(100 * inside / len(neighbours), 2),
        "neighbours_published_before_2019_pct": round(100 * float((years < 2019).mean()), 2),
        "neighbours_median_cited_by_count": float(cited.median()),
        "random_sample_median_cited_by_count": float(sample["cited_by_count"].median()),
        "neighbours_mean_cited_by_count": round(float(cited.mean()), 1),
        "random_sample_mean_cited_by_count": round(float(sample["cited_by_count"].mean()), 1),
        "top_neighbour_topics": dict(topics.most_common(8)),
    }


def _reference_rows(
    seeds: list[dict[str, Any]], resolved: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    """Per citing paper, how many references land in the definition or area."""
    rows = []
    for record in seeds:
        primary = normalize_topic_id((record.get("primary_topic") or {}).get("id"))
        area = ai.INCLUDED_TOPICS.get(primary or "", "")
        references = references_of(record)
        targets = [resolved[r] for r in references if r in resolved]
        inside = [t for t in targets if in_definition(t)]
        same_area = sum(
            ai.INCLUDED_TOPICS.get(normalize_topic_id((t.get("primary_topic") or {}).get("id")) or "")
            == area
            for t in inside
        )
        rows.append(
            {
                "year": record.get("publication_year"),
                "area": area,
                "references": len(references),
                "inside_definition": len(inside),
                "inside_same_area": same_area,
            }
        )
    return pd.DataFrame(rows)


def estimate_scale(
    rows: pd.DataFrame, sample: pd.DataFrame, population: pd.DataFrame, area_population: pd.Series
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Estimate larger graphs from reference rates. These are not measurements.

    Expected internal edges = works x references per work x share of references
    landing inside the node set. The interval resamples the pilot's citing
    papers within each year, and covers that source of error only.
    """
    references_per_work = sample.groupby("year")["referenced_works_count"].mean()
    works = population.set_index("year")["population_definition"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros(BOOTSTRAP_DRAWS)
    point = 0.0
    for year, group in rows.groupby("year"):
        inside = group["inside_definition"].to_numpy(dtype=float)
        total = group["references"].to_numpy(dtype=float)
        scale = float(works[year] * references_per_work[year])
        point += scale * inside.sum() / total.sum()
        picks = rng.integers(0, len(group), (BOOTSTRAP_DRAWS, len(group)))
        draws += scale * inside[picks].sum(axis=1) / total[picks].sum(axis=1)
    node_count = int(works.sum())
    low, high = np.percentile(draws, [2.5, 97.5])
    definition_row = {
        "graph": "Whole definition (not collected)",
        "works": node_count,
        "credits": int(np.ceil(node_count / MAX_PER_PAGE)),
        "free_plan_days": round(node_count / MAX_PER_PAGE / CREDITS_PER_DAY_USABLE, 1),
        "expected_internal_edges": int(point),
        "edges_low": int(low),
        "edges_high": int(high),
    }
    table = [definition_row]
    for area, group in rows[rows["area"] != ""].groupby("area"):
        count = int(area_population[area])
        mean_references = sample.loc[sample["area"] == area, "referenced_works_count"].mean()
        inside = group["inside_same_area"].to_numpy(dtype=float)
        total = group["references"].to_numpy(dtype=float)
        picks = rng.integers(0, len(group), (BOOTSTRAP_DRAWS, len(group)))
        shares = inside[picks].sum(axis=1) / total[picks].sum(axis=1)
        share = inside.sum() / total.sum()
        table.append(
            {
                "graph": f"{area} only (not collected)",
                "works": count,
                "credits": int(np.ceil(count / MAX_PER_PAGE)),
                "free_plan_days": round(count / MAX_PER_PAGE / CREDITS_PER_DAY_USABLE, 1),
                "expected_internal_edges": int(count * mean_references * share),
                "edges_low": int(count * mean_references * np.percentile(shares, 2.5)),
                "edges_high": int(count * mean_references * np.percentile(shares, 97.5)),
            }
        )
    frame = pd.DataFrame(table)
    frame["mean_out_degree"] = (frame["expected_internal_edges"] / frame["works"]).round(2)
    frame["density"] = frame["expected_internal_edges"] / (frame["works"] * (frame["works"] - 1))
    frame["memory_mb_sparse"] = (
        (frame["expected_internal_edges"] * BYTES_PER_EDGE + frame["works"] * BYTES_PER_NODE)
        / 1_000_000
    ).round(0)
    references_all = sum(float(works[y] * references_per_work[y]) for y in works.index)
    summary = {
        "references_per_work_by_year": {
            int(k): round(float(v), 1) for k, v in references_per_work.items()
        },
        "estimated_references_from_definition": int(references_all),
        "share_of_references_inside_definition_pct": round(100 * point / references_all, 2),
        "note": "Estimates from 700 citing papers. The intervals cover their sampling error only.",
    }
    return summary, frame


def predicted_sample_edges(
    seeds: list[dict[str, Any]],
    resolved: dict[str, dict[str, Any]],
    sample: pd.DataFrame,
    fractions: dict[int, float],
) -> float:
    """Internal edges the random sample should hold, given reference rates.

    An independent check on ``estimate_scale``: this uses only the pilot's
    reference lists, and can be compared with the edges actually measured in
    the 20,000-paper sample.
    """
    references_by_year = sample.groupby("year")["referenced_works_count"].sum()
    predicted = 0.0
    for year, total in references_by_year.items():
        count = landing = 0.0
        for record in seeds:
            if record.get("publication_year") != year:
                continue
            for reference in references_of(record):
                count += 1
                target = resolved.get(reference)
                if target is not None and in_definition(target):
                    landing += fractions[target["publication_year"]]
        predicted += float(total) * landing / count
    return predicted


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _write_graph(name: str, nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    PROCESSED_OUTPUT.mkdir(parents=True, exist_ok=True)
    nodes.to_csv(PROCESSED_OUTPUT / f"{name}_nodes.csv", index=False, lineterminator="\n")
    edges.to_csv(PROCESSED_OUTPUT / f"{name}_edges.csv", index=False, lineterminator="\n")


def run_feasibility(client: OpenAlexClient) -> dict[str, Any]:
    """Run both designs and write every result."""
    before = client.rate_limit_status()
    sample = pd.read_csv(PROCESSED_DIR / "papers.csv", keep_default_na=False)
    sample["area"] = sample["primary_topic_id"].map(ai.INCLUDED_TOPICS).fillna("")
    population = pd.read_csv(TABLES_DIR / "population_by_year.csv")
    area_population = (
        pd.read_csv(TABLES_DIR / "population_by_area_year.csv").groupby("area")["population"].sum()
    )

    # Design A: the pilot and everything it cites.
    seeds = load_raw(PILOT_JSONL)
    seed_ids = {normalize_work_id(r["id"]) for r in seeds}
    wanted = {ref for record in seeds for ref in references_of(record)} - seed_ids
    fetched = fetch_works(client, wanted)
    resolved = {normalize_work_id(r["id"]): r for r in [*seeds, *fetched]}
    neighbours = [r for r in fetched if normalize_work_id(r["id"]) not in seed_ids]
    _write_jsonl(RAW_OUTPUT / "pilot_one_hop.jsonl", fetched)
    started = time.perf_counter()
    one_hop_nodes, one_hop_edges, one_hop_outside = build_graph([*seeds, *neighbours])
    one_hop = graph_metrics(one_hop_nodes, one_hop_edges, one_hop_outside)
    one_hop["processing_seconds"] = round(time.perf_counter() - started, 2)
    one_hop["references_requested"] = len(wanted)
    one_hop["references_not_returned_by_api"] = len(wanted - set(resolved))
    _write_graph("pilot_one_hop", one_hop_nodes, one_hop_edges)

    # Design B: one closed topic.
    span = f"{ai.YEARS[0]}-{ai.YEARS[-1]}"
    census_filter = f"{ai.base_filter(span)},primary_topic.id:{CENSUS_TOPIC}"
    census = list(
        client.iter_cursor(
            "/works", {"filter": census_filter, "select": ",".join(CENSUS_FIELDS)}
        )
    )
    census_path = RAW_OUTPUT / f"topic_census_{CENSUS_TOPIC}.jsonl"
    _write_jsonl(census_path, census)
    started = time.perf_counter()
    census_nodes, census_edges, census_outside = build_graph(census)
    closed = graph_metrics(census_nodes, census_edges, census_outside)
    closed["processing_seconds"] = round(time.perf_counter() - started, 2)
    closed["raw_bytes_per_work"] = round(census_path.stat().st_size / len(census))
    _write_graph(f"topic_census_{CENSUS_TOPIC}", census_nodes, census_edges)

    # The 20,000-paper random sample, as a baseline. No API calls.
    sample_edges = pd.read_csv(PROCESSED_DIR / "citation_edges.csv", keep_default_na=False)
    internal = sample_edges[sample_edges["cited_paper_in_sample"].astype(bool)]
    internal = internal[internal["citing_paper_id"] != internal["cited_paper_id"]]
    dates = sample.set_index("paper_id")
    random_edges = pd.DataFrame(
        {
            "citing_paper_id": internal["citing_paper_id"].to_numpy(),
            "cited_paper_id": internal["cited_paper_id"].to_numpy(),
            "citing_date": dates.loc[internal["citing_paper_id"], "publication_date"].to_numpy(),
            "citing_year": dates.loc[internal["citing_paper_id"], "year"].to_numpy(),
            "cited_year": dates.loc[internal["cited_paper_id"], "year"].to_numpy(),
        }
    )
    random_nodes = sample[["paper_id"]]
    random_graph = graph_metrics(
        random_nodes, random_edges, len(sample_edges) - len(internal)
    )

    rows = _reference_rows(seeds, resolved)
    scale, scaling = estimate_scale(rows, sample, population, area_population)
    bias = expansion_bias(seeds, neighbours, sample)
    metadata = json.loads((RAW_DIR / "openalex_main_metadata.json").read_text(encoding="utf-8"))
    fractions = {row["year"]: row["sampling_fraction"] for row in metadata["per_year"]}
    predicted = predicted_sample_edges(seeds, resolved, sample, fractions)
    scale["cross_check"] = {
        "predicted_internal_edges_in_20k_sample": round(predicted),
        "measured_internal_edges_in_20k_sample": random_graph["directed_edges"],
        "measured_over_predicted": round(random_graph["directed_edges"] / predicted, 3),
    }
    after = client.rate_limit_status()

    summary = pd.DataFrame(
        {
            "random_sample_20k": random_graph,
            "pilot_one_hop": one_hop,
            f"topic_census_{CENSUS_TOPIC}": closed,
        }
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(TABLES_DIR / "citation_feasibility_graphs.csv", lineterminator="\n")
    scaling.to_csv(TABLES_DIR / "citation_feasibility_scaling.csv", index=False, lineterminator="\n")
    report = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "queries": {
            "pilot_one_hop": {
                "endpoint": "/works",
                "filter": "openalex:<up to 100 sorted IDs>",
                "per_page": MAX_PER_PAGE,
                "select": ",".join(NODE_FIELDS),
            },
            "topic_census": {
                "endpoint": "/works",
                "filter": census_filter,
                "paging": "cursor",
                "per_page": MAX_PER_PAGE,
                "select": ",".join(CENSUS_FIELDS),
            },
        },
        "graphs": {
            "random_sample_20k": random_graph,
            "pilot_one_hop": one_hop,
            f"topic_census_{CENSUS_TOPIC}": closed,
        },
        "one_hop_bias": bias,
        "scale_estimates": scale,
        "api_usage": {
            **client.usage_summary(),
            "credits_used_today_before": before.get("credits_used"),
            "credits_used_today_after": after.get("credits_used"),
        },
        "limitations": [
            "No PageRank was computed.",
            "Reference lists are present-day records. A graph cut at a date is a "
            "reconstruction, not a view available at that date.",
            "Scale figures are estimates from 700 citing papers.",
        ],
    }
    (TABLES_DIR / "citation_feasibility.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bounded citation graph feasibility test")
    parser.add_argument("--max-requests", type=int, default=500)
    parser.add_argument("--max-credits", type=int, default=400)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = ClientSettings(
        max_requests=args.max_requests, max_credits=args.max_credits, min_interval=0.25
    )
    try:
        client = OpenAlexClient.from_env(settings=settings)
        report = run_feasibility(client)
    except OpenAlexError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
