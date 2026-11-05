"""Staged, reproducible expansion of the pilot to the main research dataset.

Design
    The datasets are nested: pilot (700) is inside the 5,000-paper dataset, which
    is inside the 20,000-paper dataset. Each stage adds new papers to every year
    until that year reaches its quota.

    A stage draws one OpenAlex seeded sample per year for the papers it still
    needs. Papers already held are dropped, and any shortfall is drawn with the
    next seed. Nothing is truncated or ranked, so the yearly sets stay random
    samples of their year, assuming OpenAlex sampling is uniform. That assumption
    is tested against population counts in ``data_validation``.

    Quotas are equal across years, so sample counts say nothing about growth. Use
    ``sampling_weight`` in ``papers.csv`` or the population tables for that.

Resuming
    Every page is cached before the next is requested, so an interrupted run
    repeats nothing and costs nothing to restart. A stage's raw file is written
    only once the stage is complete, and is never replaced without ``--force``.

Run from the repository root::

    python -m src.shared.dataset_collection 5k
    python -m src.shared.dataset_collection 20k
    python -m src.shared.dataset_collection diagnose
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.shared import ai_definition as ai
from src.shared.openalex_client import (
    API_BASE,
    MAX_PER_PAGE,
    PILOT_JSONL,
    PILOT_METADATA,
    PILOT_SEED,
    PILOT_TARGET_PER_YEAR,
    RAW_DIR,
    TABLES_DIR,
    WORK_FIELDS,
    ClientSettings,
    OpenAlexClient,
    OpenAlexError,
)
from src.shared.preprocessing import load_raw, normalize_work_id

logger = logging.getLogger(__name__)

MAX_DRAWS_PER_YEAR = 6

# Fresh draws for testing the sampler. They enter no dataset. The seeds are used
# nowhere else, and only the fields under test are requested.
DIAGNOSTIC_YEARS = (2019, 2020, 2021)
DIAGNOSTIC_SEEDS = (90001, 90002)
DIAGNOSTIC_SIZE = 1500
DIAGNOSTIC_FIELDS = ("id", "type", "referenced_works_count")


@dataclass(frozen=True)
class Stage:
    """One expansion step. Seeds are fixed here, before any draw is made."""

    name: str
    per_year: int
    base_seed: int
    raw_path: Path
    metadata_path: Path


STAGES = {
    "5k": Stage(
        "expansion_5k",
        715,
        5331,
        RAW_DIR / "openalex_expansion_5k.jsonl",
        RAW_DIR / "openalex_sample_5k_metadata.json",
    ),
    "20k": Stage(
        "expansion_20k",
        2858,
        20331,
        RAW_DIR / "openalex_expansion_20k.jsonl",
        RAW_DIR / "openalex_main_metadata.json",
    ),
}
STAGE_ORDER = ("5k", "20k")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def definition_fingerprint() -> str:
    """Hash of the definition, so a change to it cannot go unnoticed."""
    payload = json.dumps(
        {
            "topics": sorted(ai.INCLUDED_TOPICS),
            "base_filters": list(ai.BASE_FILTERS),
            "years": list(ai.YEARS),
        }
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def earlier_raw_files(stage_key: str) -> list[Path]:
    """Raw files whose papers the stage must not collect again."""
    paths = [PILOT_JSONL]
    for key in STAGE_ORDER[: STAGE_ORDER.index(stage_key)]:
        paths.append(STAGES[key].raw_path)
    return paths


def held_ids_by_year(paths: list[Path]) -> dict[int, set[str]]:
    held: dict[int, set[str]] = {year: set() for year in ai.YEARS}
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Earlier stage is missing: {path.name}")
        for record in load_raw(path):
            held[record["publication_year"]].add(normalize_work_id(record["id"]))
    return held


def draw_year(
    client: OpenAlexClient,
    year: int,
    held: set[str],
    quota: int,
    base_seed: int,
    max_draws: int = MAX_DRAWS_PER_YEAR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Draw new papers for one year until it reaches ``quota``.

    Returns the new records, unchanged, and a log of every draw. ``held`` is
    updated in place.
    """
    expr = ai.atlas_filter(str(year))
    new_records: list[dict[str, Any]] = []
    draws: list[dict[str, Any]] = []
    for draw in range(max_draws):
        need = quota - len(held)
        if need <= 0:
            break
        seed = base_seed + draw
        works = client.sample_works(expr, need, seed)
        added = 0
        for work in works:
            paper_id = normalize_work_id(work.get("id"))
            if paper_id is None or paper_id in held:
                continue
            if work.get("publication_year") != year:
                logger.warning("%s returned for %s; dropped", paper_id, year)
                continue
            held.add(paper_id)
            new_records.append(work)
            added += 1
        draws.append(
            {
                "year": year,
                "draw": draw,
                "seed": seed,
                "sample_size_requested": need,
                "records_returned": len(works),
                "new_papers_kept": added,
                "already_held_or_dropped": len(works) - added,
            }
        )
    if len(held) < quota:
        raise OpenAlexError(f"{year}: quota not reached after {max_draws} draws.")
    return new_records, draws


def query_template(seed_note: str) -> dict[str, Any]:
    """The exact request sent per draw. The key is in a header, so never here."""
    return {
        "url": f"{API_BASE}/works",
        "params": {
            "filter": "see per_year[].filter",
            "sample": "see draws[].sample_size_requested",
            "seed": seed_note,
            "per_page": MAX_PER_PAGE,
            "page": "1, 2, ... until the sample is exhausted",
            "select": ",".join(WORK_FIELDS),
        },
    }


def check_pilot_reproduction(client: OpenAlexClient) -> list[dict[str, Any]]:
    """Redraw the pilot uncached, to see how far a stored seed still reaches."""
    pilot = load_raw(PILOT_JSONL)
    results = []
    for year in ai.YEARS:
        stored = [r["id"] for r in pilot if r["publication_year"] == year]
        redraw = client.sample_works(
            ai.atlas_filter(str(year)), PILOT_TARGET_PER_YEAR, PILOT_SEED, use_cache=False
        )
        ids = [r["id"] for r in redraw]
        results.append(
            {
                "year": year,
                "stored_ids": len(stored),
                "ids_also_redrawn": len(set(stored) & set(ids)),
                "same_ids_same_order": stored == ids,
            }
        )
    return results


def collect_stage(
    client: OpenAlexClient,
    key: str,
    force: bool = False,
    check_reproduction: bool = True,
) -> dict[str, Any]:
    """Collect one stage and write its raw file and cumulative metadata."""
    stage = STAGES[key]
    if stage.raw_path.exists() and not force:
        logger.info("%s exists; keeping it. Use --force to recollect.", stage.raw_path.name)
        return json.loads(stage.metadata_path.read_text(encoding="utf-8"))

    before = client.rate_limit_status()
    held = held_ids_by_year(earlier_raw_files(key))
    earlier = {year: len(ids) for year, ids in held.items()}
    records: list[dict[str, Any]] = []
    draws: list[dict[str, Any]] = []
    per_year = []
    for year in ai.YEARS:
        expr = ai.atlas_filter(str(year))
        population = client.count_works(expr, use_cache=False)
        new_records, year_draws = draw_year(client, year, held[year], stage.per_year, stage.base_seed)
        records.extend(new_records)
        draws.extend(year_draws)
        per_year.append(
            {
                "year": year,
                "target": stage.per_year,
                "collected": len(held[year]),
                "held_before_stage": earlier[year],
                "added_by_stage": len(new_records),
                "population_matching_filter": population,
                "sampling_fraction": len(held[year]) / population,
                "sampling_weight": population / len(held[year]),
                "filter": expr,
            }
        )
        logger.info("%s: %s of %s works", year, len(held[year]), population)

    reproduction = check_pilot_reproduction(client) if check_reproduction else None

    stage.raw_path.parent.mkdir(parents=True, exist_ok=True)
    partial = stage.raw_path.with_suffix(".jsonl.partial")
    with partial.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    partial.replace(stage.raw_path)

    after = client.rate_limit_status()
    sources = [*earlier_raw_files(key), stage.raw_path]
    metadata = {
        "dataset": stage.name,
        "collection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "api_base": API_BASE,
        "endpoint": "/works",
        "selected_fields": list(WORK_FIELDS),
        "sampling": {
            "method": (
                "Nested stages. Each stage draws OpenAlex seeded samples per year, "
                "drops papers already held, and tops up with the next seed."
            ),
            "stage_seed": stage.base_seed,
            "seed_rule": "base seed + draw number",
            "target_per_year": stage.per_year,
            "paging": f"basic paging, per_page={MAX_PER_PAGE}",
            "pilot_seed": PILOT_SEED,
        },
        "query_template": query_template("see draws[].seed"),
        "definition": {
            "matched_on": "primary_topic.id",
            "fingerprint": definition_fingerprint(),
            "included_topic_ids": list(ai.INCLUDED_TOPICS),
            "publication_types": list(ai.PUBLICATION_TYPES),
            "language": "en",
            "retracted_works": "excluded",
            "abstract_required": False,
        },
        "per_year": per_year,
        "draws": draws,
        "records_added_by_stage": len(records),
        "records_cumulative": sum(len(ids) for ids in held.values()),
        "raw_files": {path.name: file_sha256(path) for path in sources},
        "pilot_reproduction_check": reproduction,
        "api_usage": {
            **client.usage_summary(),
            "credits_used_today_before": before.get("credits_used"),
            "credits_used_today_after": after.get("credits_used"),
            "credits_limit": after.get("credits_limit"),
        },
        "limitations": [
            "Equal yearly quotas cannot show growth in AI research.",
            "OpenAlex's index changes daily, so a seed cannot reproduce a sample "
            "exactly later on. The stored raw files are the reference.",
            "cited_by_count and topic labels reflect the collection date.",
        ],
    }
    stage.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def sampler_diagnostic(client: OpenAlexClient) -> pd.DataFrame:
    """Test OpenAlex sampling on fresh draws, against population counts.

    Written after the 2019 sample of the 5,000-paper dataset narrowly failed a
    fit gate. If a gap were sampler bias, it would return with new seeds.
    """
    types = pd.read_csv(TABLES_DIR / "population_by_type_year.csv")
    by_year = pd.read_csv(TABLES_DIR / "population_by_year.csv").set_index("year")
    rng = np.random.default_rng(1)
    rows = []
    for year in DIAGNOSTIC_YEARS:
        shares = types[types["year"] == year].set_index("type")["population"]
        shares = shares / shares.sum()
        reference_share = float(by_year.loc[year, "references_share"])
        for seed in DIAGNOSTIC_SEEDS:
            works = client.sample_works(
                ai.atlas_filter(str(year)), DIAGNOSTIC_SIZE, seed, fields=DIAGNOSTIC_FIELDS
            )
            size = len(works)
            observed = pd.Series([w["type"] for w in works]).value_counts()
            observed = observed.reindex(shares.index).fillna(0) / size
            distance = 0.5 * float((observed - shares).abs().sum())
            null = 0.5 * np.abs(
                rng.multinomial(size, shares.to_numpy(), 4000) / size - shares.to_numpy()
            ).sum(axis=1)
            references = float(
                np.mean([(w.get("referenced_works_count") or 0) > 0 for w in works])
            )
            spread = (reference_share * (1 - reference_share) / size) ** 0.5
            rows.append(
                {
                    "year": year,
                    "seed": seed,
                    "records": size,
                    "unique_ids": len({w["id"] for w in works}),
                    "type_tvd": round(distance, 4),
                    "type_fit_p": round(float((1 + (null >= distance).sum()) / 4001), 4),
                    "references_share_sample": round(references, 4),
                    "references_share_population": reference_share,
                    "references_z": round((references - reference_share) / spread, 2),
                }
            )
    table = pd.DataFrame(rows)
    table.to_csv(TABLES_DIR / "sampler_diagnostic.csv", index=False, lineterminator="\n")
    return table


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect one expansion stage")
    parser.add_argument("stage", choices=(*STAGE_ORDER, "diagnose"))
    parser.add_argument("--max-requests", type=int, default=800)
    parser.add_argument("--max-credits", type=int, default=600)
    parser.add_argument("--force", action="store_true", help="replace an existing stage")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = ClientSettings(
        max_requests=args.max_requests, max_credits=args.max_credits, min_interval=0.25
    )
    try:
        client = OpenAlexClient.from_env(settings=settings)
        if args.stage == "diagnose":
            print(sampler_diagnostic(client).to_string(index=False))
            print(json.dumps(client.usage_summary()))
            return 0
        metadata = collect_stage(client, args.stage, force=args.force)
    except OpenAlexError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    keys = (
        "dataset",
        "records_added_by_stage",
        "records_cumulative",
        "collection_timestamp_utc",
        "pilot_reproduction_check",
        "api_usage",
    )
    print(json.dumps({k: metadata[k] for k in keys}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
