"""Offline tests for the OpenAlex client. All responses here are SYNTHETIC."""

from __future__ import annotations

import json

import pytest
import requests

from src.shared import ai_definition as ai
from src.shared import openalex_client as oa

FAKE_KEY = "synthetic-key-not-a-real-credential"


class FakeResponse:
    def __init__(self, status=200, body=None, headers=None, text=""):
        self.status_code = status
        self._body = body if body is not None else {}
        self.headers = headers or {}
        self.text = text

    def json(self):
        return self._body


class FakeSession:
    """Plays back queued responses and records every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append({"url": url, "params": params})
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def make_client(responses, tmp_path, **settings):
    sleeps = []
    client = oa.OpenAlexClient(
        api_key=FAKE_KEY,
        settings=oa.ClientSettings(min_interval=0, **settings),
        cache_dir=tmp_path / "cache",
        session=FakeSession(responses),
        sleep=sleeps.append,
    )
    return client, sleeps


class TestSecrets:
    def test_key_sent_only_in_header(self, tmp_path):
        client, _ = make_client([FakeResponse(body={"results": []})], tmp_path)
        client.get("/works", {"filter": "x"})
        call = client.session.calls[0]
        assert FAKE_KEY in client.session.headers["Authorization"]
        assert FAKE_KEY not in call["url"]
        assert FAKE_KEY not in json.dumps(call["params"])

    def test_repr_hides_key(self, tmp_path):
        client, _ = make_client([], tmp_path)
        assert FAKE_KEY not in repr(client)

    def test_cache_files_hold_no_key(self, tmp_path):
        client, _ = make_client([FakeResponse(body={"results": []})], tmp_path)
        client.get("/works", {"filter": "x"})
        for path in (tmp_path / "cache").iterdir():
            assert FAKE_KEY not in path.read_text(encoding="utf-8")
            assert FAKE_KEY not in path.name

    def test_error_text_is_redacted(self, tmp_path):
        bad = FakeResponse(status=400, text=f"bad request for {FAKE_KEY}")
        client, _ = make_client([bad], tmp_path)
        with pytest.raises(oa.OpenAlexError) as error:
            client.get("/works")
        assert FAKE_KEY not in str(error.value)

    def test_rate_limit_status_drops_key_fragment(self, tmp_path):
        body = {"api_key": "abc...xyz", "rate_limit": {"credits_remaining": 9000}}
        client, _ = make_client([FakeResponse(body=body)], tmp_path)
        status = client.rate_limit_status()
        assert "api_key" not in status
        assert "abc...xyz" not in json.dumps(status)
        assert status["credits_remaining"] == 9000

    def test_missing_key_raises(self, monkeypatch, tmp_path):
        monkeypatch.delenv(oa.API_KEY_ENV, raising=False)
        with pytest.raises(oa.OpenAlexAuthError):
            oa.load_api_key(tmp_path / "absent.env")

    @pytest.mark.parametrize("status", [401, 403])
    def test_auth_failure(self, tmp_path, status):
        client, _ = make_client([FakeResponse(status=status)], tmp_path)
        with pytest.raises(oa.OpenAlexAuthError):
            client.get("/works")


class TestCache:
    def test_second_call_uses_cache(self, tmp_path):
        client, _ = make_client([FakeResponse(body={"results": [1]})], tmp_path)
        assert client.get("/works", {"a": 1}) == client.get("/works", {"a": 1})
        assert client.network_requests == 1
        assert client.cache_hits == 1

    def test_different_params_are_separate(self):
        assert oa.cache_key("/works", {"seed": 1}) != oa.cache_key("/works", {"seed": 2})

    def test_param_order_does_not_matter(self):
        assert oa.cache_key("/w", {"a": 1, "b": 2}) == oa.cache_key("/w", {"b": 2, "a": 1})

    def test_bypass_refetches(self, tmp_path):
        responses = [FakeResponse(body={"n": 1}), FakeResponse(body={"n": 2})]
        client, _ = make_client(responses, tmp_path)
        client.get("/works")
        assert client.get("/works", use_cache=False) == {"n": 2}


class TestRetries:
    def test_429_honors_retry_after(self, tmp_path):
        responses = [
            FakeResponse(status=429, headers={"Retry-After": "7"}),
            FakeResponse(body={"ok": True}),
        ]
        client, sleeps = make_client(responses, tmp_path)
        assert client.get("/works") == {"ok": True}
        assert 7.0 in sleeps

    def test_long_retry_after_stops_safely(self, tmp_path):
        response = FakeResponse(status=429, headers={"Retry-After": "40000"})
        client, _ = make_client([response], tmp_path)
        with pytest.raises(oa.BudgetLimitReached):
            client.get("/works")

    def test_server_error_backs_off_exponentially(self, tmp_path):
        responses = [FakeResponse(status=503), FakeResponse(status=503), FakeResponse(body={})]
        client, sleeps = make_client(responses, tmp_path)
        client.get("/works")
        assert sleeps == [1.0, 2.0]

    def test_network_error_is_retried(self, tmp_path):
        responses = [requests.ConnectionError("down"), FakeResponse(body={"ok": True})]
        client, _ = make_client(responses, tmp_path)
        assert client.get("/works") == {"ok": True}

    def test_gives_up_after_max_retries(self, tmp_path):
        client, _ = make_client([FakeResponse(status=500)] * 3, tmp_path, max_retries=2)
        with pytest.raises(oa.OpenAlexError):
            client.get("/works")

    def test_retry_after_parsing(self):
        assert oa.parse_retry_after("12") == 12.0
        assert oa.parse_retry_after(None) is None
        assert oa.parse_retry_after("nonsense") is None


class TestBudget:
    def test_request_limit(self, tmp_path):
        client, _ = make_client([FakeResponse(body={})] * 3, tmp_path, max_requests=1)
        client.get("/a")
        with pytest.raises(oa.BudgetLimitReached):
            client.get("/b")
        assert client.network_requests == 1

    def test_credit_limit_uses_reported_cost(self, tmp_path):
        expensive = FakeResponse(body={}, headers={"X-RateLimit-Credits-Used": "10"})
        client, _ = make_client([expensive, FakeResponse(body={})], tmp_path, max_credits=10)
        client.get("/a")
        with pytest.raises(oa.BudgetLimitReached):
            client.get("/b")
        assert client.credits_spent == 10

    def test_daily_floor(self, tmp_path):
        low = FakeResponse(body={}, headers={"X-RateLimit-Remaining": "500"})
        client, _ = make_client([low, FakeResponse(body={})], tmp_path, min_remaining_credits=1000)
        client.get("/a")
        with pytest.raises(oa.BudgetLimitReached):
            client.get("/b")

    def test_cache_hits_spend_nothing(self, tmp_path):
        client, _ = make_client([FakeResponse(body={})], tmp_path, max_requests=1)
        client.get("/a")
        client.get("/a")
        assert client.cache_hits == 1


class TestSampling:
    def test_seed_sent_on_every_page(self, tmp_path):
        pages = [
            FakeResponse(body={"results": [{"id": i} for i in range(100)]}),
            FakeResponse(body={"results": [{"id": i} for i in range(100, 150)]}),
        ]
        client, _ = make_client(pages, tmp_path)
        works = client.sample_works("publication_year:2020", 150, seed=7)
        assert len(works) == 150
        assert [c["params"]["page"] for c in client.session.calls] == [1, 2]
        assert {c["params"]["seed"] for c in client.session.calls} == {7}
        assert {c["params"]["sample"] for c in client.session.calls} == {150}

    def test_short_result_is_not_padded(self, tmp_path):
        pages = [FakeResponse(body={"results": [{"id": 1}]}), FakeResponse(body={"results": []})]
        client, _ = make_client(pages, tmp_path)
        assert len(client.sample_works("x", 100, seed=7)) == 1

    def test_cursor_follows_until_exhausted(self, tmp_path):
        pages = [
            FakeResponse(body={"results": [1], "meta": {"next_cursor": "abc"}}),
            FakeResponse(body={"results": [2], "meta": {"next_cursor": None}}),
        ]
        client, _ = make_client(pages, tmp_path)
        assert list(client.iter_cursor("/topics", {})) == [1, 2]

    def test_existing_dataset_is_kept(self, tmp_path):
        output = tmp_path / "pilot.jsonl"
        output.write_text("original\n", encoding="utf-8")
        meta = tmp_path / "meta.json"
        meta.write_text('{"records_collected": 1}', encoding="utf-8")
        client, _ = make_client([], tmp_path)
        result = oa.collect_pilot(client, output=output, metadata_path=meta)
        assert result == {"records_collected": 1}
        assert output.read_text(encoding="utf-8") == "original\n"
        assert client.network_requests == 0


class TestDefinition:
    def test_included_and_excluded_do_not_overlap(self):
        assert not set(ai.INCLUDED_TOPICS) & set(ai.EXCLUDED_TOPICS)

    def test_exclusions_have_known_reasons(self):
        assert set(ai.EXCLUDED_TOPICS.values()) <= set(ai.EXCLUSION_REASONS)

    def test_filter_fits_the_or_limit(self):
        assert len(ai.INCLUDED_TOPICS) <= 100

    def test_filter_contains_every_criterion(self):
        expression = ai.atlas_filter("2021")
        assert "publication_year:2021" in expression
        assert "language:en" in expression
        assert "is_retracted:false" in expression
        assert "conference-paper" in expression
        assert "primary_topic.id:" in expression
