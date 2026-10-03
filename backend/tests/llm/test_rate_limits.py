"""Per-client AI rate limit and daily spend cap (app/core/ratelimit.py).

Most requests here target an unknown driver or session, so the service bails
out with a 404 (or an SSE error event) before any OpenAI call — the guards run
first regardless, which is exactly what's under test.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from starlette.requests import Request

from app.core import ratelimit
from app.core.config import settings

_UNKNOWN_DRIVER = {"driver_id": 999_999, "season": 2026}


def _dna(client: TestClient, headers: dict[str, str] | None = None):
    return client.post("/api/v1/ai/dna-match", json=_UNKNOWN_DRIVER, headers=headers or {})


@pytest.fixture()
def limit_two(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN", 2)


def test_third_request_in_a_minute_is_429(client: TestClient, limit_two: None) -> None:
    assert _dna(client).status_code == 404
    assert _dna(client).status_code == 404
    r = _dna(client, headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 429
    body = r.json()
    assert body["type"].endswith("/rate_limited")
    assert "2 per minute" in body["detail"]
    assert 1 <= int(r.headers["retry-after"]) <= 60
    # Browser code can only read Retry-After on a cross-origin response if exposed.
    assert "retry-after" in r.headers["access-control-expose-headers"].lower()


def test_limit_covers_the_streaming_route(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Checked before the SSE response starts, so the 429 is a plain JSON error."""
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN", 1)
    chat = {"session_id": 999_999, "message": "Who won?"}
    assert client.post("/api/v1/ai/race-chat/stream", json=chat).status_code == 200
    r = client.post("/api/v1/ai/race-chat/stream", json=chat)
    assert r.status_code == 429
    assert r.headers["content-type"].startswith("application/problem+json")


def test_limit_is_shared_across_ai_routes(client: TestClient, limit_two: None) -> None:
    assert _dna(client).status_code == 404
    assert client.post("/api/v1/ai/style-analyst", json=_UNKNOWN_DRIVER).status_code == 404
    assert client.post("/api/v1/ai/report-card", json=_UNKNOWN_DRIVER).status_code == 429


def test_trusted_proxy_header_separates_clients(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN", 1)
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IP_HEADER", "X-Real-IP")
    a, b = {"X-Real-IP": "203.0.113.1"}, {"X-Real-IP": "203.0.113.2"}
    assert _dna(client, a).status_code == 404
    assert _dna(client, a).status_code == 429
    assert _dna(client, b).status_code == 404  # a different client has its own budget


def test_comma_separated_header_is_not_trusted(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A list has client-controlled hops; rotating them must not dodge the limit."""
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN", 1)
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IP_HEADER", "X-Real-IP")
    assert _dna(client, {"X-Real-IP": "198.51.100.1, 10.0.0.1"}).status_code == 404
    assert _dna(client, {"X-Real-IP": "198.51.100.2, 10.0.0.1"}).status_code == 429


def test_zero_disables_the_guards(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "RATE_LIMIT_PER_MIN", 0)
    monkeypatch.setattr(settings, "AI_DAILY_BUDGET_USD", 0)
    assert all(_dna(client).status_code == 404 for _ in range(15))


@pytest.fixture()
def spent_one_cent() -> Iterator[None]:
    """One llm_audit row costing $0.01 in the last 24h, removed afterwards —
    llm_audit is never truncated, so a leftover would trip later runs."""
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with eng.begin() as conn:
        conn.execute(sa.text(
            "INSERT INTO llm_audit (feature, model, cost_usd, status) "
            "VALUES ('test.spend_cap', 'gpt-4o-mini', 0.01, 'success')"
        ))
    try:
        yield
    finally:
        with eng.begin() as conn:
            conn.execute(sa.text("DELETE FROM llm_audit WHERE feature = 'test.spend_cap'"))
        eng.dispose()


def test_daily_budget_exhausted_is_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, spent_one_cent: None
) -> None:
    monkeypatch.setattr(settings, "AI_DAILY_BUDGET_USD", 0.005)
    r = _dna(client)
    assert r.status_code == 503
    assert r.json()["type"].endswith("/ai_budget_exhausted")
    assert r.headers["retry-after"] == "3600"


def test_budget_not_yet_reached_passes(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, spent_one_cent: None
) -> None:
    monkeypatch.setattr(settings, "AI_DAILY_BUDGET_USD", 1_000_000.0)
    assert _dna(client).status_code == 404


# --- unit level --------------------------------------------------------------


def _request(peer: str | None, headers: dict[str, str] | None = None) -> Request:
    scope = {
        "type": "http",
        "headers": [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()],
        "client": (peer, 1234) if peer else None,
    }
    return Request(scope)


def test_client_ip_uses_peer_when_no_header_is_configured(monkeypatch) -> None:
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IP_HEADER", "")
    req = _request("192.0.2.7", {"X-Real-IP": "203.0.113.1"})  # untrusted header ignored
    assert ratelimit.client_ip(req) == "192.0.2.7"


def test_client_ip_buckets_ipv6_by_64(monkeypatch) -> None:
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IP_HEADER", "X-Real-IP")
    a = ratelimit.client_ip(_request("10.0.0.1", {"X-Real-IP": "2001:db8:1:2::1"}))
    b = ratelimit.client_ip(_request("10.0.0.1", {"X-Real-IP": "2001:db8:1:2:ffff::9"}))
    assert a == b == "2001:db8:1:2::/64"


def test_client_ip_without_peer(monkeypatch) -> None:
    monkeypatch.setattr(settings, "TRUSTED_PROXY_IP_HEADER", "")
    assert ratelimit.client_ip(_request(None)) == "unknown"


def test_sliding_window_frees_slots_as_hits_age_out(monkeypatch) -> None:
    now = [1000.0]
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: now[0])
    limiter = ratelimit.SlidingWindowLimiter(window_s=60)
    assert limiter.hit("k", 2) is None
    now[0] += 30
    assert limiter.hit("k", 2) is None
    assert limiter.hit("k", 2) == pytest.approx(30)  # first hit ages out in 30s
    now[0] += 30.5
    assert limiter.hit("k", 2) is None  # first hit has left the window
