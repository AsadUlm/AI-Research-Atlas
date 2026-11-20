from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import pytest
import requests

from src.nlp_citation.catalog_audit import sample_external
from src.nlp_citation.collect import (
    FREE_RESERVE,
    QUERY,
    TOPICS,
    Api,
    CollectionPaused,
    cached,
    canonical,
    collect,
    digest,
    inspect_chain,
    open_state,
    page_params,
    pages,
    request_key,
    usage,
)
from src.nlp_citation.dataset import freeze, verify
from src.nlp_citation.release import build, unpack
from src.shared.preprocessing import file_sha256


def work(number: int, stamp: str, refs: list[str]) -> dict:
    topic = {"id": f"https://openalex.org/{TOPICS[0]}", "display_name": "Example"}
    return {
        "id": f"https://openalex.org/W{number}",
        "title": f"Work {number}",
        "publication_date": stamp,
        "publication_year": int(stamp[:4]),
        "type": "article",
        "language": "en",
        "is_retracted": False,
        "primary_topic": topic,
        "topics": [topic],
        "referenced_works": refs,
        "cited_by_count": 0,
    }


def save_page(
    db, cursor: str, rows: list[dict], after: str | None, count: int = 3
) -> None:
    payload = canonical(
        {"meta": {"count": count, "next_cursor": after}, "results": rows}
    )
    with db:
        db.execute(
            "INSERT INTO responses VALUES (?, ?, ?, ?)",
            (
                request_key("/works", page_params(cursor)),
                "2026-11-20T00:00:00Z",
                payload,
                digest(payload),
            ),
        )


def fixture_checkpoint(state: Path, *, terminal: bool = True) -> None:
    with open_state(state) as db:
        save_page(
            db,
            "*",
            [
                work(1, "2020-01-01", ["W2", "W3", "W1", "W90", "invalid"]),
                work(2, "2020-01-02", ["W1", "https://openalex.org/W1"]),
            ],
            "next",
        )
        if terminal:
            save_page(db, "next", [work(3, "2024-01-01", ["W2"])], None)
    (state / "preflight.json").write_text(
        json.dumps({"query": QUERY, "measured_at_utc": "2026-11-20"}), encoding="utf-8"
    )


def test_graph_roundtrip_and_temporal_filters(tmp_path):
    state, final = tmp_path / "raw", tmp_path / "complete"
    fixture_checkpoint(state)
    manifest = freeze(state, final, pilot=False)
    stats = json.loads((final / "graph_statistics.json").read_text(encoding="utf-8"))
    assert manifest["records"] == {
        "nodes": 3,
        "edges": 4,
        "raw_references": 8,
        "selected_memberships": 3,
        "historical_edges": 1,
        "heldout_edges": 1,
    }
    assert (
        stats["duplicate_edges"],
        stats["self_loops"],
        stats["invalid_endpoints"],
        stats["external_references"],
    ) == (1, 1, 1, 1)
    assert (stats["inverted_year"], stats["inverted_same_year_date"]) == (1, 1)
    assert (stats["weak_components"], stats["strong_components"]) == (1, 1)
    with (final / "historical_nodes.csv").open(newline="", encoding="utf-8") as source:
        assert [r["paper_id"] for r in csv.DictReader(source)] == ["W1", "W2"]
    with (final / "historical_edges.csv").open(newline="", encoding="utf-8") as source:
        assert [
            (r["citing_paper_id"], r["cited_paper_id"]) for r in csv.DictReader(source)
        ] == [("W2", "W1")]
    with (final / "heldout_reference_edges.csv").open(
        newline="", encoding="utf-8"
    ) as source:
        assert [
            (r["citing_paper_id"], r["cited_paper_id"]) for r in csv.DictReader(source)
        ] == [("W3", "W2")]

    first, _ = build(final, tmp_path / "dist")
    second, _ = build(final, tmp_path / "repeat")
    assert file_sha256(first) == file_sha256(second)
    with pytest.raises(ValueError, match="SHA-256"):
        unpack(first, tmp_path / "bad", "0" * 64)
    dest = tmp_path / "restored"
    assert unpack(first, dest, file_sha256(first)) == manifest
    (dest / "edges.csv").write_text("damaged", encoding="utf-8")
    with pytest.raises(ValueError, match="edges.csv"):
        verify(dest)


def test_interrupted_checkpoint_and_release_gate(tmp_path):
    state = tmp_path / "raw"
    fixture_checkpoint(state, terminal=False)
    with pytest.raises(ValueError, match="incomplete"):
        freeze(state, tmp_path / "final", pilot=False)
    assert not (tmp_path / "final").exists()
    pilot = tmp_path / "pilot"
    assert freeze(state, pilot, pilot=True)["status"] == "pilot"
    with pytest.raises(ValueError, match="incomplete"):
        build(pilot, tmp_path / "dist")
    with open_state(state) as db:
        assert [cursor for cursor, _, _ in pages(db)] == ["*"]
        db.execute("UPDATE responses SET sha256='bad'")
        with pytest.raises(ValueError, match="checksum"):
            list(pages(db))


def test_live_count_drift_and_duplicate_observations_are_preserved(tmp_path):
    state = tmp_path / "raw"
    fixture_checkpoint(state, terminal=False)
    duplicate = work(1, "2020-01-01", ["W99"])
    duplicate["topics"].append({"id": f"https://openalex.org/{TOPICS[1]}"})
    with open_state(state) as db:
        save_page(db, "next", [duplicate], None, count=4)
    out = tmp_path / "final"
    manifest = freeze(state, out, pilot=False)
    assert manifest["records"]["nodes"] == 2
    report = json.loads((out / "collection_report.json").read_text(encoding="utf-8"))
    assert report["api_counts"] == [3, 4]
    assert report["duplicate_work_rows"] == 1
    assert report["duplicate_work_metadata_conflicts"] == 1
    assert report["unique_minus_terminal_api_count"] == -2
    with gzip.open(out / "source_works.jsonl.gz", "rt", encoding="utf-8") as source:
        observations = list(map(json.loads, source))
    assert [r["canonical_observation"] for r in observations] == [True, False, True]
    assert observations[1]["work"]["referenced_works"] == ["W99"]
    assert f"W1,{TOPICS[1]},False" in (out / "topic_memberships.csv").read_text(
        encoding="utf-8"
    )


def test_replayed_cursor_page_is_rejected(tmp_path):
    state = tmp_path / "raw"
    fixture_checkpoint(state, terminal=False)
    with open_state(state) as db:
        original = cached(db, "/works", page_params("*"))
        save_page(db, "next", list(reversed(original["results"])), None, count=4)
    with pytest.raises(ValueError, match="replayed cursor page"):
        freeze(state, tmp_path / "final", pilot=False)


def make_response(
    code: int, payload: dict, remaining: str = "9000"
) -> requests.Response:
    response = requests.Response()
    response.status_code = code
    response.headers.update(
        {
            "X-RateLimit-Credits-Used": "1" if code == 200 else "0",
            "X-RateLimit-Remaining": remaining,
        }
    )
    response._content = json.dumps(payload).encode()
    return response


def test_credit_reserve_does_not_reset_from_combined_header(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.nlp_citation.collect.load_api_key", lambda: "synthetic-token"
    )
    with open_state(tmp_path) as db, requests.Session() as session:
        save_page(db, "*", [work(1, "2020-01-01", [])], "resume", count=2)
        attempts = []

        def fetch(_url, *, params, **_kwargs):
            attempts.append(params["cursor"])
            return make_response(
                200,
                {
                    "meta": {"count": 2, "next_cursor": "other"},
                    "results": [work(2, "2024-01-01", [])],
                },
            )

        monkeypatch.setattr(session, "get", fetch)
        api = Api(db, session)
        api.remaining, api.list_cost = FREE_RESERVE + 1, 1
        with pytest.raises(CollectionPaused, match="reserve"):
            collect(api, tmp_path)
        assert attempts == ["resume"]
        assert usage(db)["reported_credits"] == 1
        assert api.remaining == FREE_RESERVE
        assert inspect_chain(db)["unique_works"] == 2


def test_quota_uses_only_daily_free_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.nlp_citation.collect.load_api_key", lambda: "synthetic-token"
    )
    with open_state(tmp_path) as db, requests.Session() as session:
        api = Api(db, session)
        provider = {
            "daily_budget_usd": 1,
            "daily_remaining_usd": 0.9983,
            "credits_remaining": 4,
            "prepaid_balance_usd": 0,
            "endpoint_costs_usd": {"list": 0.0001, "singleton": 0},
        }
        monkeypatch.setattr(api, "get", lambda *_a, **_kw: {"rate_limit": provider})
        assert api.rate_limit()["daily_remaining_credits"] == 9983
        provider["prepaid_balance_usd"] = 1
        with pytest.raises(CollectionPaused, match="free-only"):
            api.rate_limit()


def test_daily_quota_429_stops_once(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.nlp_citation.collect.load_api_key", lambda: "synthetic-token"
    )
    with open_state(tmp_path) as db, requests.Session() as session:
        api = Api(db, session)
        api.remaining, api.list_cost = 8000, 1
        monkeypatch.setattr(
            session,
            "get",
            lambda *_a, **_kw: make_response(429, {"reason": "daily_budget"}),
        )
        with pytest.raises(CollectionPaused, match="depleted daily budget"):
            api.get("/works", page_params("*"))
        assert usage(db)["http_statuses"] == {"429": 1}
        assert inspect_chain(db)["pages"] == 0


def test_rejected_page_cannot_advance_the_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "src.nlp_citation.collect.load_api_key", lambda: "synthetic-token"
    )
    with open_state(tmp_path) as db, requests.Session() as session:
        api = Api(db, session)
        api.remaining, api.list_cost = 8000, 1
        bad = {
            "meta": {"count": 1, "next_cursor": None},
            "results": [dict(work(1, "2020-01-01", []), language="fr")],
        }
        monkeypatch.setattr(session, "get", lambda *_a, **_kw: make_response(200, bad))
        with pytest.raises(ValueError, match="out-of-scope"):
            api.get("/works", page_params("*"))
        assert cached(db, "/works", page_params("*")) is None
        assert usage(db)["http_statuses"] == {"invalid_response": 1}


def test_external_boundary_samples_only_unique_external_incidences(tmp_path):
    state = tmp_path / "raw"
    fixture_checkpoint(state)
    with open_state(state) as db:
        unique, terminal_hash, population, sample, years = sample_external(db)
    assert unique == 3 and len(terminal_hash) == 64
    assert population == 1 and sample == [("W1", "W90")]
    assert years == {2020: 2, 2024: 1}
