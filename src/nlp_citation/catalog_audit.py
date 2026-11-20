"""Cross-check an exhausted cursor with current year counts and external citation ages."""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import requests

from src.shared.preprocessing import normalize_work_id

from .collect import (
    FILTER,
    PAGE_SIZE,
    STATE,
    Api,
    now,
    open_state,
    page_params,
    pages,
    request_key,
    usage,
    write_json,
)

SEED = 20261120
SAMPLE_SIZE = 1000
REPORT = "catalog_audit.json"


def sample_external(
    db: sqlite3.Connection,
) -> tuple[int, str, int, list[tuple[str, str]], dict]:
    ids = set()
    terminal_hash = None
    for cursor, works, meta in pages(db):
        ids.update(normalize_work_id(work["id"]) for work in works)
        if meta["next_cursor"] is None:
            terminal_hash = db.execute(
                "SELECT sha256 FROM responses WHERE key=?",
                (request_key("/works", page_params(cursor)),),
            ).fetchone()[0]
    if not ids or terminal_hash is None:
        raise ValueError("Catalog audit requires an exhausted nonempty cursor")
    year_counts = Counter()
    visited = set()
    report_sample = []
    rng = random.Random(SEED)
    eligible = 0
    for _, works, _ in pages(db):
        for work in works:
            pid = normalize_work_id(work["id"])
            if pid in visited:
                continue
            visited.add(pid)
            year_counts[work["publication_year"]] += 1
            targets = {
                target
                for ref in (work.get("referenced_works") or [])
                if (target := normalize_work_id(ref))
            }
            for external in sorted(targets - ids):
                eligible += 1
                pair = (pid, external)
                if len(report_sample) < SAMPLE_SIZE:
                    report_sample.append(pair)
                else:
                    index = rng.randrange(eligible)
                    if index < SAMPLE_SIZE:
                        report_sample[index] = pair
    return (
        len(ids),
        terminal_hash,
        eligible,
        sorted(report_sample),
        dict(sorted(year_counts.items())),
    )


def resolve_sample(api: Api, sample: list[tuple[str, str]]) -> tuple[dict, dict]:
    ids = sorted({target for _, target in sample})
    resolved = {}
    for offset in range(0, len(ids), PAGE_SIZE):
        response = api.get(
            "/works",
            {
                "filter": f"openalex:{'|'.join(ids[offset : offset + PAGE_SIZE])}",
                "per_page": PAGE_SIZE,
                "select": "id,publication_year",
            },
        )
        for record in response["results"]:
            pid, year = normalize_work_id(record["id"]), record["publication_year"]
            if pid and type(year) is int:
                resolved[pid] = year
    bins = {
        "before_2019": sum(
            target in resolved and resolved[target] < 2019 for _, target in sample
        ),
        "2019_or_later": sum(
            target in resolved and resolved[target] >= 2019 for _, target in sample
        ),
        "unresolved": sum(target not in resolved for _, target in sample),
    }
    return bins, {target: resolved.get(target) for target in ids}


def audit(directory: Path) -> dict:
    with sqlite3.connect(directory / "collector-lock.sqlite3", timeout=0) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        with closing(open_state(directory)) as db, requests.Session() as session:
            unique, terminal_hash, population, sample, years = sample_external(db)
            path = directory / REPORT
            if path.is_file():
                previous = json.loads(path.read_text(encoding="utf-8"))
                if previous["terminal_response_sha256"] != terminal_hash:
                    raise ValueError("Catalog audit refers to a different cursor chain")
                return previous
            before = usage(db)
            api = Api(db, session, free_reserve=0)
            initial = api.rate_limit()
            params = {
                "filter": FILTER,
                "group_by": "publication_year",
                "per_page": PAGE_SIZE,
            }
            response = api.get("/works", params)
            catalog = {
                int(row["key"]): int(row["count"]) for row in response["group_by"]
            }
            if set(catalog) != set(range(2019, 2026)) or any(
                count < 0 for count in catalog.values()
            ):
                raise ValueError("Unexpected publication-year buckets from OpenAlex")
            bins, resolved = resolve_sample(api, sample)
            final = api.rate_limit()
            report = {
                "checked_at_utc": now(),
                "terminal_response_sha256": terminal_hash,
                "unique_works": unique,
                "collected_unique_by_year": years,
                "catalog_count_at_verification": response["meta"]["count"],
                "catalog_count_by_year": dict(sorted(catalog.items())),
                "collected_minus_catalog_by_year": {
                    year: years.get(year, 0) - count
                    for year, count in sorted(catalog.items())
                },
                "boundary": {
                    "sampling_unit": "unique citing/cited incidence from canonical observations to an external ID",
                    "population": population,
                    "seed": SEED,
                    "sample_size": len(sample),
                    "counts_by_target_publication_year": bins,
                    "sample": [
                        [source, target, resolved[target]] for source, target in sample
                    ],
                },
                "initial_allowance": initial,
                "final_allowance": final,
                "reported_audit_credits": usage(db)["reported_credits"]
                - before["reported_credits"],
                "audit_attempts": usage(db)["attempts"] - before["attempts"],
            }
            write_json(path, report)
            return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=STATE)
    args = parser.parse_args()
    report = audit(args.state)
    print(
        json.dumps(
            {
                **report,
                "boundary": {
                    k: v for k, v in report["boundary"].items() if k != "sample"
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
