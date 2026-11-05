"""OpenAlex API client and pilot collection for the AI Research Atlas.

Security
    The API key is loaded from ``.env`` or the process environment and is sent
    only in the ``Authorization`` header. It is therefore absent from request
    URLs, cache keys, cached files, metadata and exception messages.

Budget
    The free plan allows $1 per day (10,000 credits). Every network request is
    checked against per-run limits, and the real cost reported by the API is
    recorded. Costs are never assumed to be uniform.

Run from the repository root::

    python -m src.shared.openalex_client verify
    python -m src.shared.openalex_client probe-coverage
    python -m src.shared.openalex_client collect-pilot
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Iterator

import pandas as pd
import requests
from dotenv import load_dotenv

from src.shared import ai_definition as ai

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
TABLES_DIR = REPO_ROOT / "results" / "tables"
CACHE_DIR = RAW_DIR / "cache"
PILOT_JSONL = RAW_DIR / "openalex_pilot.jsonl"
PILOT_METADATA = RAW_DIR / "openalex_pilot_metadata.json"

PILOT_SEED = 331  # the course number, fixed before any data was seen
PILOT_TARGET_PER_YEAR = 100

API_BASE = "https://api.openalex.org"
USER_AGENT = "AI-Research-Atlas/0.1 (SCE331 course project)"
API_KEY_ENV = "OPENALEX_API_KEY"
MAX_PER_PAGE = 100

# Fields requested for every work. Referenced works are needed by PageRank;
# language supports the English-only inclusion criterion.
WORK_FIELDS = (
    "id",
    "doi",
    "title",
    "publication_year",
    "publication_date",
    "type",
    "language",
    "abstract_inverted_index",
    "keywords",
    "topics",
    "primary_topic",
    "referenced_works",
    "referenced_works_count",
    "cited_by_count",
)

# Whitelist for /rate-limit: that response also echoes a masked key fragment,
# which must never reach logs, notebooks or metadata.
RATE_LIMIT_FIELDS = (
    "daily_budget_usd",
    "daily_used_usd",
    "daily_remaining_usd",
    "credits_limit",
    "credits_used",
    "credits_remaining",
    "resets_in_seconds",
)


class OpenAlexError(RuntimeError):
    """A request failed after retries, or the API returned an unusable reply."""


class OpenAlexAuthError(OpenAlexError):
    """The API key is missing, invalid or not activated."""


class BudgetLimitReached(OpenAlexError):
    """A safety limit stopped the run before any further credits were spent."""


def load_api_key(env_path: Path | None = None) -> str:
    """Return the API key from ``.env`` or the environment.

    An existing environment variable wins, so cloud secrets work unchanged.
    """
    load_dotenv(env_path or REPO_ROOT / ".env", override=False)
    key = os.environ.get(API_KEY_ENV, "").strip()
    if not key:
        raise OpenAlexAuthError(
            f"{API_KEY_ENV} is not set. Add it to .env or the environment."
        )
    return key


def cache_key(path: str, params: dict[str, Any]) -> str:
    """Stable hash of a request. Takes no credentials by construction."""
    canonical = json.dumps({"path": path, "params": params}, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def parse_retry_after(value: str | None) -> float | None:
    """Parse ``Retry-After`` given in seconds or as an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


def _to_number(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None


@dataclass
class ClientSettings:
    """Safety limits for one run. All are conservative and configurable."""

    timeout: tuple[float, float] = (10.0, 60.0)
    max_retries: int = 5
    backoff_base: float = 1.0
    backoff_max: float = 60.0
    # The longest Retry-After we will sit through. Longer means the daily
    # budget is gone, so we stop instead of hanging.
    max_retry_wait: float = 330.0
    min_interval: float = 0.1
    max_requests: int = 100
    max_credits: int = 1000
    min_remaining_credits: int = 1000


@dataclass(repr=False)
class OpenAlexClient:
    """Thin, budget-aware wrapper around the OpenAlex REST API."""

    api_key: str
    settings: ClientSettings = field(default_factory=ClientSettings)
    cache_dir: Path | None = CACHE_DIR
    session: Any = None
    sleep: Any = time.sleep
    request_log: list[dict[str, Any]] = field(default_factory=list)
    network_requests: int = 0
    cache_hits: int = 0
    credits_spent: float = 0.0
    last_remaining_credits: float | None = None
    _last_request_at: float = 0.0

    def __post_init__(self) -> None:
        if self.session is None:
            self.session = requests.Session()
        self.session.headers.update(
            {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}
        )

    def __repr__(self) -> str:  # never expose the key through repr
        return f"OpenAlexClient(network_requests={self.network_requests})"

    @classmethod
    def from_env(cls, **kwargs: Any) -> "OpenAlexClient":
        return cls(api_key=load_api_key(), **kwargs)

    def _redact(self, text: object) -> str:
        return str(text).replace(self.api_key, "[REDACTED]")

    def _check_budget(self) -> None:
        s = self.settings
        if self.network_requests >= s.max_requests:
            raise BudgetLimitReached(f"Run limit of {s.max_requests} requests reached.")
        if self.credits_spent >= s.max_credits:
            raise BudgetLimitReached(f"Run limit of {s.max_credits} credits reached.")
        if (
            self.last_remaining_credits is not None
            and self.last_remaining_credits <= s.min_remaining_credits
        ):
            raise BudgetLimitReached(
                f"Daily credits remaining ({self.last_remaining_credits:.0f}) are at "
                f"or below the safety floor of {s.min_remaining_credits}."
            )

    def _record(self, path: str, params: dict[str, Any], response: Any) -> None:
        headers = response.headers
        credits = _to_number(headers.get("X-RateLimit-Credits-Used"))
        remaining = _to_number(headers.get("X-RateLimit-Remaining"))
        if credits is not None:
            self.credits_spent += credits
        if remaining is not None:
            self.last_remaining_credits = remaining
        self.request_log.append(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "endpoint": path,
                "params": params,
                "status": response.status_code,
                "credits_used": credits,
                "cost_usd": _to_number(headers.get("X-RateLimit-Cost-USD")),
                "credits_remaining": remaining,
            }
        )

    def _throttle(self) -> None:
        wait = self.settings.min_interval - (time.monotonic() - self._last_request_at)
        if wait > 0:
            self.sleep(wait)
        self._last_request_at = time.monotonic()

    def _backoff(self, attempt: int) -> float:
        delay = self.settings.backoff_base * 2**attempt
        return min(delay, self.settings.backoff_max)

    def _fetch(self, path: str, params: dict[str, Any]) -> dict[str, Any]:
        url = f"{API_BASE}{path}"
        last_problem = "no attempt made"
        for attempt in range(self.settings.max_retries + 1):
            self._check_budget()
            self._throttle()
            self.network_requests += 1
            try:
                response = self.session.get(url, params=params, timeout=self.settings.timeout)
            except requests.RequestException as exc:
                last_problem = type(exc).__name__
                logger.warning("Network error on %s: %s", path, last_problem)
                self.sleep(self._backoff(attempt))
                continue

            self._record(path, params, response)
            status = response.status_code
            if status == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise OpenAlexError(f"Invalid JSON from {path}") from exc
            if status in (401, 403):
                raise OpenAlexAuthError(
                    f"OpenAlex rejected the API key (HTTP {status}). "
                    "Check that it is correct and activated."
                )
            if status == 429:
                wait = parse_retry_after(response.headers.get("Retry-After"))
                wait = self._backoff(attempt) if wait is None else wait
                if wait > self.settings.max_retry_wait:
                    raise BudgetLimitReached(
                        f"HTTP 429 with a {wait:.0f}s wait; stopping instead of waiting."
                    )
                last_problem = "HTTP 429"
                logger.warning("Rate limited; waiting %.1fs", wait)
                self.sleep(wait)
                continue
            if status >= 500:
                last_problem = f"HTTP {status}"
                self.sleep(self._backoff(attempt))
                continue
            raise OpenAlexError(
                f"HTTP {status} from {path}: {self._redact(response.text)[:300]}"
            )
        raise OpenAlexError(f"Giving up on {path} after retries: {last_problem}")

    def get(
        self, path: str, params: dict[str, Any] | None = None, use_cache: bool = True
    ) -> dict[str, Any]:
        """GET ``path``, using the on-disk cache unless ``use_cache`` is False."""
        params = dict(params or {})
        cache_file = None
        if self.cache_dir is not None:
            cache_file = Path(self.cache_dir) / f"{cache_key(path, params)}.json"
            if use_cache and cache_file.exists():
                self.cache_hits += 1
                return json.loads(cache_file.read_text(encoding="utf-8"))["body"]

        body = self._fetch(path, params)

        if cache_file is not None and use_cache:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(
                    {
                        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
                        "path": path,
                        "params": params,
                        "body": body,
                    }
                ),
                encoding="utf-8",
            )
        return body

    def rate_limit_status(self) -> dict[str, Any]:
        """Verify authentication and return whitelisted budget fields only.

        ``/rate-limit`` is free and never cached, so a success proves the key
        works right now.
        """
        body = self.get("/rate-limit", use_cache=False)
        limits = body.get("rate_limit")
        if not isinstance(limits, dict):
            raise OpenAlexError("Unexpected /rate-limit response shape.")
        status = {name: limits.get(name) for name in RATE_LIMIT_FIELDS}
        remaining = status.get("credits_remaining")
        if isinstance(remaining, (int, float)):
            self.last_remaining_credits = float(remaining)
        return status

    def count_works(self, filter_expr: str, use_cache: bool = True) -> int:
        """Population size for a filter. Sampled queries report only the sample.

        Pass ``use_cache=False`` for a count that must be from today.
        """
        body = self.get(
            "/works",
            {"filter": filter_expr, "per_page": 1, "select": "id"},
            use_cache=use_cache,
        )
        return int(body["meta"]["count"])

    def group_counts(self, filter_expr: str, group_by: str) -> list[dict[str, Any]]:
        """Return ``{key, key_display_name, count}`` groups for a filter."""
        body = self.get("/works", {"filter": filter_expr, "group_by": group_by})
        return body.get("group_by", [])

    def iter_cursor(self, path: str, params: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Yield every result using cursor paging (not valid for samples)."""
        cursor: str | None = "*"
        while cursor:
            body = self.get(path, {**params, "per_page": MAX_PER_PAGE, "cursor": cursor})
            yield from body.get("results", [])
            cursor = body.get("meta", {}).get("next_cursor")

    def sample_works(
        self,
        filter_expr: str,
        size: int,
        seed: int,
        fields: tuple[str, ...] = WORK_FIELDS,
        use_cache: bool = True,
    ) -> list[dict[str, Any]]:
        """Return a seeded random sample of works matching ``filter_expr``.

        Sampling requires basic paging, and the seed must be sent on every
        page or results can repeat across pages.
        """
        results: list[dict[str, Any]] = []
        page = 1
        while len(results) < size:
            body = self.get(
                "/works",
                {
                    "filter": filter_expr,
                    "sample": size,
                    "seed": seed,
                    "per_page": MAX_PER_PAGE,
                    "page": page,
                    "select": ",".join(fields),
                },
                use_cache=use_cache,
            )
            batch = body.get("results", [])
            if not batch:
                break
            results.extend(batch)
            page += 1
        return results[:size]

    def usage_summary(self) -> dict[str, Any]:
        return {
            "network_requests": self.network_requests,
            "cache_hits": self.cache_hits,
            "credits_spent": self.credits_spent,
            "credits_remaining_last_seen": self.last_remaining_credits,
        }


def write_topic_decisions(client: OpenAlexClient) -> pd.DataFrame:
    """Write every in-scope decision, naming topics as the API names them."""
    topics: dict[str, dict[str, Any]] = {}
    fields = "id,display_name,subfield,works_count"
    for subfield in (ai.SUBFIELD_AI, ai.SUBFIELD_CV):
        params = {"filter": f"subfield.id:{subfield}", "select": fields}
        for topic in client.iter_cursor("/topics", params):
            topics[topic["id"].rsplit("/", 1)[-1]] = topic
    for topic_id in sorted(set(ai.INCLUDED_TOPICS) - set(topics)):
        topics[topic_id] = client.get(f"/topics/{topic_id}", {"select": fields})

    rows = []
    for topic_id, topic in topics.items():
        if topic_id in ai.INCLUDED_TOPICS:
            decision, detail = "include", ai.INCLUDED_TOPICS[topic_id]
        elif topic_id in ai.EXCLUDED_TOPICS:
            decision = "exclude"
            detail = ai.EXCLUSION_REASONS[ai.EXCLUDED_TOPICS[topic_id]]
        else:
            decision, detail = "unreviewed", "New topic: review before collecting"
        rows.append(
            {
                "topic_id": topic_id,
                "topic": topic["display_name"],
                "subfield": topic["subfield"]["display_name"],
                "works_count_all_years": topic["works_count"],
                "decision": decision,
                "area_or_reason": detail,
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["decision", "area_or_reason", "works_count_all_years"],
        ascending=[True, True, False],
    )
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(TABLES_DIR / "ai_topic_decisions.csv", index=False)
    return table


def probe_coverage(client: OpenAlexClient) -> dict[str, pd.DataFrame]:
    """Compare candidate AI definitions on one base population.

    Coverage is measured with phrase probes, which also match applied work, so
    it is a relative comparison between definitions rather than true recall.
    """
    span = f"{ai.YEARS[0]}-{ai.YEARS[-1]}"
    definitions = {
        "subfield_1702": ai.subfield_filter(span, ai.SUBFIELD_AI),
        "subfield_1702_1707": ai.subfield_filter(span, ai.SUBFIELD_AI, ai.SUBFIELD_CV),
        "atlas_topics": ai.atlas_filter(span),
    }

    summary = []
    for name, expr in definitions.items():
        with_abstract = f"{expr},has_abstract:true"
        mentions_ai = f"{with_abstract},title_and_abstract.search:{ai.AI_TERMS_PROBE}"
        population = client.count_works(expr)
        abstracts = client.count_works(with_abstract)
        mentions = client.count_works(mentions_ai)
        summary.append(
            {
                "definition": name,
                "population_works": population,
                "works_with_abstract": abstracts,
                "abstract_share": round(abstracts / population, 4),
                "works_mentioning_ai_terms": mentions,
                "ai_terms_share_of_abstracts": round(mentions / abstracts, 4),
            }
        )

    coverage = []
    for area, query in ai.AREA_PROBES.items():
        probe = f"title_and_abstract.search:{query}"
        total = client.count_works(f"{ai.base_filter(span)},{probe}")
        row: dict[str, Any] = {"area": area, "query": query, "matching_works": total}
        for name, expr in definitions.items():
            reached = client.count_works(f"{expr},{probe}")
            row[f"{name}_works"] = reached
            row[f"{name}_share"] = round(reached / total, 4) if total else None
        coverage.append(row)

    tables = {
        "ai_definition_summary": pd.DataFrame(summary),
        "ai_definition_coverage": pd.DataFrame(coverage),
    }
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    return tables


def collect_pilot(
    client: OpenAlexClient,
    seed: int = PILOT_SEED,
    per_year: int = PILOT_TARGET_PER_YEAR,
    force: bool = False,
    output: Path = PILOT_JSONL,
    metadata_path: Path = PILOT_METADATA,
) -> dict[str, Any]:
    """Collect the stratified pilot sample and record how it was collected.

    Records are stored exactly as returned by the API. An existing dataset is
    never replaced unless ``force`` is True, because a later run can return a
    different sample once OpenAlex updates its index.
    """
    if output.exists() and not force:
        logger.info("%s exists; keeping it. Use --force to recollect.", output.name)
        return json.loads(metadata_path.read_text(encoding="utf-8"))

    before = client.rate_limit_status()
    per_year_stats = []
    records: list[dict[str, Any]] = []
    for year in ai.YEARS:
        expr = ai.atlas_filter(str(year))
        population = client.count_works(expr)
        works = client.sample_works(expr, per_year, seed)
        records.extend(works)
        per_year_stats.append(
            {
                "year": year,
                "target": per_year,
                "collected": len(works),
                "population_matching_filter": population,
                "sampling_fraction": len(works) / population if population else None,
                "filter": expr,
            }
        )
        logger.info("%s: %s of %s works", year, len(works), population)

    # A real rerun of one stratum, bypassing the cache, tests the seed claim.
    check_year = ai.YEARS[0]
    rerun = client.sample_works(
        ai.atlas_filter(str(check_year)), per_year, seed, use_cache=False
    )
    first = [w["id"] for w in records if w.get("publication_year") == check_year]
    rerun_ids = [w["id"] for w in rerun]

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    after = client.rate_limit_status()
    metadata = {
        "dataset": output.name,
        "collection_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "api_base": API_BASE,
        "endpoint": "/works",
        "selected_fields": list(WORK_FIELDS),
        "sampling": {
            "method": "OpenAlex sample parameter, one independent sample per year",
            "seed": seed,
            "target_per_year": per_year,
            "paging": f"basic paging, per_page={MAX_PER_PAGE}",
        },
        "definition": {
            "matched_on": "primary_topic.id",
            "included_topic_ids": list(ai.INCLUDED_TOPICS),
            "publication_types": list(ai.PUBLICATION_TYPES),
            "language": "en",
            "retracted_works": "excluded",
            "abstract_required": False,
        },
        "per_year": per_year_stats,
        "records_collected": len(records),
        "reproducibility_check": {
            "year": check_year,
            "same_ids_same_order": first == rerun_ids,
            "ids_compared": len(first),
        },
        "api_usage": {
            **client.usage_summary(),
            "credits_used_today_before": before.get("credits_used"),
            "credits_used_today_after": after.get("credits_used"),
            "credits_limit": after.get("credits_limit"),
        },
        "limitations": [
            "Equal samples per year cannot show growth in AI research.",
            "A seed reproduces a sample only while the OpenAlex index is unchanged.",
            "cited_by_count and topic labels reflect the collection date, not the "
            "publication year.",
            "Works without a primary topic cannot match the definition.",
        ],
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OpenAlex access for AI Research Atlas")
    parser.add_argument("command", choices=("verify", "probe-coverage", "collect-pilot"))
    parser.add_argument("--seed", type=int, default=PILOT_SEED)
    parser.add_argument("--per-year", type=int, default=PILOT_TARGET_PER_YEAR)
    parser.add_argument("--max-requests", type=int, default=ClientSettings.max_requests)
    parser.add_argument("--max-credits", type=int, default=ClientSettings.max_credits)
    parser.add_argument("--force", action="store_true", help="replace an existing dataset")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    settings = ClientSettings(max_requests=args.max_requests, max_credits=args.max_credits)
    try:
        client = OpenAlexClient.from_env(settings=settings)
        if args.command == "verify":
            print(json.dumps(client.rate_limit_status(), indent=2))
        elif args.command == "probe-coverage":
            client.rate_limit_status()
            decisions = write_topic_decisions(client)
            print(decisions["decision"].value_counts().to_string())
            for name, table in probe_coverage(client).items():
                print(f"\n{name}\n{table.to_string(index=False)}")
        else:
            metadata = collect_pilot(client, args.seed, args.per_year, force=args.force)
            keys = (
                "records_collected",
                "collection_timestamp_utc",
                "reproducibility_check",
                "api_usage",
            )
            print(json.dumps({k: metadata[k] for k in keys}, indent=2))
        print(json.dumps(client.usage_summary()), file=sys.stderr)
    except OpenAlexError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
