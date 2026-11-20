"""Budgeted OpenAlex topic-union census with a durable request and page ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
import shutil
import sqlite3
import time
from collections.abc import Iterator
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import requests

from src.shared.ai_definition import INCLUDED_TOPICS, PUBLICATION_TYPES, base_filter
from src.shared.openalex_client import load_api_key, parse_retry_after
from src.shared.preprocessing import normalize_topic_id, normalize_work_id

VERSION = "atlas-nlp-citation-v1.0"
ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "data" / "raw" / VERSION
YEARS = "2019-2025"
FREE_RESERVE = 25
CREDITS_PER_USD = 10_000
MIN_FREE_BYTES = 2 * 1024**3
REQUEST_INTERVAL = 1.05
PAGE_SIZE = 100
TOPICS = tuple(
    sorted(
        t for t, area in INCLUDED_TOPICS.items() if area == "NLP and Language Models"
    )
)
FIELDS = (
    "id",
    "title",
    "publication_date",
    "publication_year",
    "type",
    "language",
    "doi",
    "primary_topic",
    "topics",
    "referenced_works",
    "referenced_works_count",
    "abstract_inverted_index",
    "cited_by_count",
    "is_retracted",
    "updated_date",
)
FILTER = f"{base_filter(YEARS)},topics.id:{'|'.join(TOPICS)}"
QUERY = {
    "filter": FILTER,
    "per_page": PAGE_SIZE,
    "select": ",".join(FIELDS),
    "sort": "publication_date:asc",
}
LOG = logging.getLogger(__name__)


def now() -> str:
    return datetime.now(UTC).isoformat()


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def memberships(work: dict) -> set[str]:
    topics = [*(work.get("topics") or []), work.get("primary_topic") or {}]
    return {
        tid
        for topic in topics
        if (tid := normalize_topic_id(topic.get("id"))) in TOPICS
    }


def open_state(directory: Path) -> sqlite3.Connection:
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "checkpoint.sqlite3")
    db.executescript("""
        CREATE TABLE IF NOT EXISTS settings (fingerprint TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY, timestamp TEXT, route TEXT, reserved INTEGER,
            charged REAL, status TEXT
        );
        CREATE TABLE IF NOT EXISTS responses (
            key TEXT PRIMARY KEY, timestamp TEXT, payload TEXT, sha256 TEXT
        );
    """)
    fingerprint = digest(canonical({"version": VERSION, "query": QUERY, "schema": 1}))
    stored = db.execute("SELECT fingerprint FROM settings").fetchone()
    if stored is None:
        with db:
            db.execute("INSERT INTO settings VALUES (?)", (fingerprint,))
    elif stored[0] != fingerprint:
        db.close()
        raise ValueError(
            "Checkpoint query or schema differs from the active configuration"
        )
    if db.execute("PRAGMA quick_check").fetchone() != ("ok",):
        db.close()
        raise ValueError("SQLite checkpoint integrity check failed")
    return db


def usage(db: sqlite3.Connection) -> dict:
    rows = list(
        db.execute("SELECT status, reserved, charged FROM requests ORDER BY id")
    )
    return {
        "attempts": len(rows),
        "http_statuses": {
            s: sum(row[0] == s for row in rows) for s in sorted({r[0] for r in rows})
        },
        "reported_credits": sum(r[2] for r in rows if r[2] is not None),
        "unconfirmed_reserved_credits": sum(r[1] for r in rows if r[2] is None),
        "budgeted_credits": sum(r[1] if r[2] is None else r[2] for r in rows),
    }


def request_key(path: str, params: dict) -> str:
    return digest(canonical([path, params]))


def cached(db: sqlite3.Connection, path: str, params: dict) -> dict | None:
    row = db.execute(
        "SELECT payload, sha256 FROM responses WHERE key = ?",
        (request_key(path, params),),
    ).fetchone()
    if row is None:
        return None
    if digest(row[0]) != row[1]:
        raise ValueError(f"Checkpoint response checksum failed for {path}")
    return json.loads(row[0])


class CollectionPaused(RuntimeError):
    """The checkpoint is resumable once a provider or disk constraint clears."""


def credits(value: Any) -> int:
    try:
        amount = Decimal(str(value)) * CREDITS_PER_USD
        if not amount.is_finite() or amount < 0:
            raise ValueError("Invalid USD amount")
        return int(amount)
    except (InvalidOperation, ValueError) as exc:
        raise ValueError("Invalid provider USD amount") from exc


def validate_page(result: dict, cursor: str) -> tuple[list[dict], dict]:
    meta, works = result["meta"], result["results"]
    next_cursor = meta["next_cursor"]
    if (
        not isinstance(works, list)
        or len(works) > PAGE_SIZE
        or type(meta["count"]) is not int
        or meta["count"] < 0
        or (
            next_cursor is not None
            and (not isinstance(next_cursor, str) or not next_cursor)
        )
        or (not works and next_cursor is not None)
        or next_cursor == cursor
    ):
        raise ValueError("Invalid cursor response")
    for work in works:
        year = work.get("publication_year")
        if (
            not normalize_work_id(work.get("id"))
            or not memberships(work)
            or type(year) is not int
            or not 2019 <= year <= 2025
            or work.get("type") not in PUBLICATION_TYPES
            or work.get("language") != "en"
            or work.get("is_retracted") is not False
        ):
            raise ValueError(
                "Cursor response includes a malformed or out-of-scope work"
            )
    return works, meta


class Api:
    """Reserve the full expected debit before every HTTP attempt, including retries."""

    def __init__(
        self,
        db: sqlite3.Connection,
        session: requests.Session,
        *,
        free_reserve: int = FREE_RESERVE,
    ) -> None:
        self.db = db
        self.session = session
        self.session.headers.update(
            {
                "Authorization": f"Bearer {load_api_key()}",
                "User-Agent": "AI-Research-Atlas/phase-3",
            }
        )
        self.remaining: int | None = None
        self.list_cost: int | None = None
        self.last_request = 0.0
        self.free_reserve = free_reserve

    def get(
        self, path: str, params: dict | None = None, *, persist: bool = True
    ) -> dict:
        params = {} if params is None else params
        if persist and (hit := cached(self.db, path, params)) is not None:
            return hit
        cost = self.list_cost if path == "/works" else 0
        if cost is None:
            raise CollectionPaused(
                "List tariff and free quota must be verified before collection"
            )
        for retry in range(4):
            if cost and (
                self.remaining is None or self.remaining - self.free_reserve < cost
            ):
                raise CollectionPaused(
                    "Remaining free credits reached the verification reserve"
                )
            wait = REQUEST_INTERVAL - (time.monotonic() - self.last_request)
            if wait > 0:
                time.sleep(wait)
            with self.db:
                attempt = self.db.execute(
                    "INSERT INTO requests(timestamp, route, reserved, status) VALUES (?, ?, ?, ?)",
                    (now(), path, cost, "unconfirmed"),
                ).lastrowid
            if cost:
                assert self.remaining is not None
                self.remaining -= cost
            self.last_request = time.monotonic()
            delay = float(2**retry)
            try:
                response = self.session.get(
                    "https://api.openalex.org" + path,
                    params=params,
                    timeout=(10, 60),
                    allow_redirects=False,
                )
            except (requests.Timeout, requests.ConnectionError):
                LOG.warning("route=%s attempt=%s result=transport_error", path, attempt)
                with self.db:
                    self.db.execute(
                        "UPDATE requests SET status='transport_error' WHERE id=?",
                        (attempt,),
                    )
            else:
                status = response.status_code
                charged_header = response.headers.get("X-RateLimit-Credits-Used")
                charged = (
                    float(charged_header)
                    if charged_header is not None
                    else (0 if cost == 0 else None)
                )
                remaining = response.headers.get("X-RateLimit-Remaining")
                if remaining is not None and self.remaining is not None:
                    number = float(remaining)
                    if not math.isfinite(number) or number < 0:
                        raise ValueError("Invalid quota response header")
                    self.remaining = min(self.remaining, int(number))
                value = None
                if status == 200:
                    try:
                        value = response.json()
                        if not isinstance(value, dict):
                            raise TypeError("Expected an OpenAlex JSON object")
                        if "cursor" in params and path == "/works":
                            validate_page(value, params["cursor"])
                    except (KeyError, TypeError, ValueError):
                        with self.db:
                            self.db.execute(
                                "UPDATE requests SET status=?, charged=? WHERE id=?",
                                ("invalid_response", charged, attempt),
                            )
                        raise
                with self.db:
                    self.db.execute(
                        "UPDATE requests SET status=?, charged=? WHERE id=?",
                        (str(status), charged, attempt),
                    )
                    if (
                        value is not None
                        and persist
                        and (charged is None or 0 <= charged <= cost)
                    ):
                        payload = canonical(value)
                        self.db.execute(
                            "INSERT INTO responses VALUES (?, ?, ?, ?)",
                            (
                                request_key(path, params),
                                now(),
                                payload,
                                digest(payload),
                            ),
                        )
                if charged is not None and not 0 <= charged <= cost:
                    raise RuntimeError(
                        "Provider charged outside the verified tariff; collection stopped"
                    )
                if value is not None:
                    return value
                if status in {400, 410, 422} and "cursor" in params:
                    raise CollectionPaused(
                        f"OpenAlex rejected the saved cursor (HTTP {status}); checkpoint preserved"
                    )
                if status != 429 and status not in {500, 502, 503, 504}:
                    raise RuntimeError(f"OpenAlex {path} returned HTTP {status}")
                if status == 429:
                    try:
                        reason = response.json().get("reason")
                    except (ValueError, AttributeError):
                        reason = None
                    if reason == "daily_budget":
                        raise CollectionPaused(
                            "OpenAlex reported depleted daily budget"
                        )
                retry_after = parse_retry_after(response.headers.get("Retry-After"))
                delay = max(delay, retry_after or 0)
                LOG.warning(
                    "route=%s attempt=%s status=%s retry_after=%.1f",
                    path,
                    attempt,
                    status,
                    delay,
                )
            if retry < 3:
                if delay > 60:
                    raise RuntimeError(
                        f"OpenAlex requested a {delay:.0f}s delay; resume later"
                    )
                time.sleep(delay)
        raise RuntimeError(f"OpenAlex {path} retry limit reached")

    def rate_limit(self) -> dict:
        limits = self.get("/rate-limit", persist=False)["rate_limit"]
        daily_budget = credits(limits["daily_budget_usd"])
        remaining = credits(limits["daily_remaining_usd"])
        prepaid = credits(limits["prepaid_balance_usd"])
        list_cost = credits(limits["endpoint_costs_usd"]["list"])
        if daily_budget != CREDITS_PER_USD or remaining > daily_budget or prepaid:
            raise CollectionPaused(
                "Unable to verify a free-only OpenAlex account balance"
            )
        if list_cost != 1 or credits(limits["endpoint_costs_usd"]["singleton"]) != 0:
            raise CollectionPaused(
                "OpenAlex tariff changed; verify cost before continuing"
            )
        self.list_cost = list_cost
        self.remaining = remaining
        return {
            "daily_remaining_credits": remaining,
            "daily_limit_credits": daily_budget,
            "list_cost_credits": list_cost,
            "prepaid_credits": prepaid,
            "verification_reserve_credits": self.free_reserve,
            "resets_at": limits.get("resets_at"),
        }


def page_params(cursor: str) -> dict:
    return {**QUERY, "cursor": cursor}


def pages(
    db: sqlite3.Connection, api: Api | None = None, max_pages: int | None = None
) -> Iterator[tuple[str, list[dict], dict]]:
    """Replay the checked cursor chain, fetching only missing pages when enabled."""
    cursor: str | None = "*"
    seen = set()
    while cursor is not None and (max_pages is None or len(seen) < max_pages):
        if cursor in seen:
            raise ValueError("Cursor repeated")
        seen.add(cursor)
        params = page_params(cursor)
        result = (
            cached(db, "/works", params) if api is None else api.get("/works", params)
        )
        if result is None:
            return
        works, meta = validate_page(result, cursor)
        next_cursor = meta["next_cursor"]
        yield cursor, works, meta
        cursor = next_cursor


def reference_boundary(api: Api, pilot_rows: list[dict]) -> dict:
    """Sample citation incidences leaving the two pilot pages; report unresolved IDs."""
    pilot_ids = {normalize_work_id(work["id"]) for work in pilot_rows}
    external = []
    for work in pilot_rows:
        refs = {normalize_work_id(ref) for ref in work.get("referenced_works") or []}
        external.extend(sorted(ref for ref in refs if ref and ref not in pilot_ids))
    sample = random.Random(42).sample(external, min(300, len(external)))
    unique = sorted(set(sample))
    resolved: dict[str, int] = {}
    for offset in range(0, len(unique), PAGE_SIZE):
        batch = unique[offset : offset + PAGE_SIZE]
        result = api.get(
            "/works",
            {
                "filter": f"openalex:{'|'.join(batch)}",
                "per_page": PAGE_SIZE,
                "select": "id,publication_year",
            },
        )
        for work in result["results"]:
            key, year = normalize_work_id(work["id"]), work["publication_year"]
            if key in batch and isinstance(year, int):
                resolved[key] = year
    return {
        "population": "citation incidences leaving the chronologically ordered pilot pages",
        "incidences_available": len(external),
        "seed": 42,
        "incidences_sampled": len(sample),
        "unique_ids_sampled": len(unique),
        "unresolved_incidences": sum(key not in resolved for key in sample),
        "pre_2019_incidences": sum(
            key in resolved and resolved[key] < 2019 for key in sample
        ),
        "resolved_2019_or_later_incidences": sum(
            key in resolved and resolved[key] >= 2019 for key in sample
        ),
        "list_requests": math.ceil(len(unique) / PAGE_SIZE),
    }


def preflight(api: Api, initial: dict) -> dict:
    topic_counts = {}
    for tid in TOPICS:
        topic = api.get(f"/topics/{tid}", {"select": "id,display_name,subfield,field"})
        if normalize_topic_id(topic.get("id")) != tid:
            raise ValueError(f"Topic identity mismatch for {tid}")
        count = api.get(
            "/works",
            {
                "filter": f"{base_filter(YEARS)},topics.id:{tid}",
                "per_page": 1,
                "select": "id",
            },
        )
        topic_counts[tid] = {
            "name": topic["display_name"],
            "subfield": topic["subfield"]["display_name"],
            "field": topic["field"]["display_name"],
            "count": count["meta"]["count"],
        }
    pilot = list(pages(api.db, api, max_pages=2))
    if not pilot:
        raise ValueError("Pilot returned no pages")
    count = pilot[0][2]["count"]
    page_budget = math.ceil(count / PAGE_SIZE) + 1
    pilot_bytes = sum(len(canonical(works).encode("utf-8")) for _, works, _ in pilot)
    pilot_rows = [work for _, works, _ in pilot for work in works]
    pilot_refs = sum(len(work.get("referenced_works") or []) for work in pilot_rows)
    if len({normalize_work_id(work["id"]) for work in pilot_rows}) != len(pilot_rows):
        raise ValueError("Pilot encountered duplicate IDs")
    primary = api.get(
        "/works",
        {
            "filter": f"{base_filter(YEARS)},primary_topic.id:{'|'.join(TOPICS)}",
            "per_page": 1,
            "select": "id",
        },
    )["meta"]["count"]
    boundary = reference_boundary(api, pilot_rows)
    pilot_payload_bytes_by_page = [
        len(canonical(works).encode("utf-8")) for _, works, _ in pilot
    ]
    return {
        "measured_at_utc": api.db.execute(
            "SELECT timestamp FROM responses WHERE key=?",
            (request_key("/works", page_params("*")),),
        ).fetchone()[0],
        "primary_topic_alternative_count": primary,
        "primary_topic_alternative_cursor_pages_including_terminal": math.ceil(
            primary / PAGE_SIZE
        )
        + 1,
        "pilot_reference_boundary": boundary,
        "pilot_payload_bytes_by_page": pilot_payload_bytes_by_page,
        "initial_allowance": initial,
        "query": QUERY,
        "topic_counts": topic_counts,
        "topic_membership_count_sum": sum(t["count"] for t in topic_counts.values()),
        "union_api_count": count,
        "expected_cursor_pages_including_terminal": page_budget,
        "estimated_collection_credits_with_discovery": page_budget
        + len(TOPICS)
        + 1
        + boundary["list_requests"],
        "pilot_pages": len(pilot),
        "pilot_rows": len(pilot_rows),
        "pilot_references": pilot_refs,
        "projected_page_payload_bytes_from_pilot": round(
            pilot_bytes * count / max(1, len(pilot_rows))
        ),
        "usage": usage(api.db),
    }


def inspect_chain(db: sqlite3.Connection) -> dict:
    ids = set()
    counts = set()
    rows = 0
    count = None
    n = 0
    next_cursor = "*"
    for n, (_, works, meta) in enumerate(pages(db), 1):
        ids.update(normalize_work_id(work["id"]) for work in works)
        rows += len(works)
        count = meta["count"]
        counts.add(count)
        next_cursor = meta["next_cursor"]
    return {
        "pages": n,
        "rows": rows,
        "unique_works": len(ids),
        "duplicate_work_rows": rows - len(ids),
        "observed_api_counts": sorted(counts),
        "last_api_count": count,
        "terminal_cursor_seen": next_cursor is None,
        "estimated_remaining_pages": (
            0
            if next_cursor is None
            else math.ceil(max(0, (count or 0) - rows) / PAGE_SIZE) + 1
        ),
        "usage": usage(db),
    }


def write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def collect(api: Api, directory: Path) -> None:
    initial = inspect_chain(api.db)
    LOG.info("resume=%s", json.dumps(initial))
    if initial["terminal_cursor_seen"]:
        return
    rows = 0
    fetched = 0
    for number, (_, works, meta) in enumerate(pages(api.db, api), start=1):
        rows += len(works)
        if number <= initial["pages"]:
            continue
        fetched += 1
        if fetched == 1 or number % 100 == 0 or meta["next_cursor"] is None:
            LOG.info(
                "pages=%s rows=%s api_count=%s free_remaining=%s spent=%s",
                number,
                rows,
                meta["count"],
                api.remaining,
                usage(api.db)["reported_credits"],
            )
            if (
                shutil.disk_usage(directory).free < MIN_FREE_BYTES
                and meta["next_cursor"] is not None
            ):
                raise CollectionPaused(
                    "Disk space fell below the two GiB checkpoint reserve"
                )
            if meta["next_cursor"] is not None and number % 100 == 0:
                api.rate_limit()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("dry-run", "pilot", "full", "status"))
    parser.add_argument("--state", type=Path, default=STATE)
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    if args.mode == "dry-run":
        print(
            json.dumps(
                {"query": QUERY, "free_verification_reserve": FREE_RESERVE}, indent=2
            )
        )
        return
    if args.mode == "status":
        checkpoint = (args.state / "checkpoint.sqlite3").resolve().as_uri()
        with closing(sqlite3.connect(checkpoint + "?mode=ro", uri=True)) as db:
            fingerprint = digest(
                canonical({"version": VERSION, "query": QUERY, "schema": 1})
            )
            if db.execute("SELECT fingerprint FROM settings").fetchone() != (
                fingerprint,
            ):
                raise ValueError(
                    "Checkpoint query or schema differs from the active configuration"
                )
            print(json.dumps(inspect_chain(db), indent=2))
        return
    args.state.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.state / "collector-lock.sqlite3", timeout=0) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        with closing(open_state(args.state)) as db, requests.Session() as session:
            api = Api(db, session)
            before = usage(db)
            start = now()
            initial = api.rate_limit()
            report_path = args.state / "preflight.json"
            if args.mode == "pilot" or not report_path.exists():
                report = preflight(api, initial)
                if report_path.exists():
                    report["initial_allowance"] = json.loads(
                        report_path.read_text(encoding="utf-8")
                    )["initial_allowance"]
                write_json(report_path, report)
            elif json.loads(report_path.read_text(encoding="utf-8"))["query"] != QUERY:
                raise ValueError("Preflight query differs from active configuration")
            if args.mode == "pilot":
                print(json.dumps(report, indent=2))
                return
            progress_path = args.state / "latest_run.json"
            run = {
                "started_at_utc": start,
                "initial_allowance": initial,
                "ledger_before": before,
            }
            write_json(progress_path, {**run, "status": "running"})
            try:
                if shutil.disk_usage(args.state).free < MIN_FREE_BYTES:
                    raise CollectionPaused(
                        "Disk space is below the two GiB checkpoint reserve"
                    )
                collect(api, args.state)
                final_allowance = api.rate_limit()
            except (RuntimeError, ValueError, requests.RequestException) as err:
                LOG.error("Collection paused: %s", err)
                write_json(
                    progress_path,
                    {
                        **run,
                        "status": "paused",
                        "reason": str(err),
                        "checkpoint": inspect_chain(db),
                    },
                )
                raise SystemExit(2) from None
            write_json(
                progress_path,
                {
                    **run,
                    "status": "cursor_exhausted",
                    "ended_at_utc": now(),
                    "final_allowance": final_allowance,
                    "checkpoint": inspect_chain(db),
                },
            )


if __name__ == "__main__":
    main()
