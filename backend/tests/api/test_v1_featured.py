"""GET /api/v1/featured — landing-page payload.

The endpoint's contract is that it never fails: on a database with nothing
hydrated it returns 200 with a null session rather than a 404 or 503. These
tests pin that contract plus the ranking tiers.

Rows inserted here must be COMMITTED through a separate sync engine — the
TestClient request runs on its own connection and cannot see uncommitted work.
Every mutation is restored in a ``finally`` because the seeded database is
shared across the whole test package.
"""

from __future__ import annotations

import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.config import settings

SESSION_TYPES = {"FP1", "FP2", "FP3", "Q", "SQ", "S", "R"}


def test_featured_happy(client: TestClient) -> None:
    r = client.get("/api/v1/featured")
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"session", "stats"}

    session = body["session"]
    assert session is not None
    assert session["type"] in SESSION_TYPES
    assert session["lap_count"] > 0
    assert session["driver_count"] > 0
    assert isinstance(session["has_telemetry"], bool)
    assert session["event_name"]
    assert session["circuit_name"]

    stats = body["stats"]
    assert stats["sessions_with_lap_data"] > 0
    assert stats["total_laps"] >= 1_000
    assert stats["drivers"] > 0
    assert stats["latest_season_year"] == 2026


def test_featured_prefers_race_session(client: TestClient) -> None:
    """No seeded session has telemetry, so tier 2 (type='R') decides."""
    r = client.get("/api/v1/featured")
    assert r.status_code == 200
    assert r.json()["session"]["type"] == "R"


def test_featured_prefers_telemetry_cached_session(client: TestClient) -> None:
    """Tier 1 outranks tiers 2 and 3 together.

    Warm a deliberately *worse* candidate — a qualifying session with the
    earliest date — and assert it still wins on cached telemetry alone.
    """
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with eng.begin() as conn:
        worst_id = conn.scalar(sa.text(
            "SELECT s.id FROM sessions s "
            "WHERE s.type = 'Q' "
            "  AND EXISTS (SELECT 1 FROM lap_times lt WHERE lt.session_id = s.id) "
            "ORDER BY s.date_start ASC NULLS LAST, s.id ASC LIMIT 1"
        ))
        assert worst_id is not None, "seed should contain a qualifying session"
        conn.execute(
            sa.text("UPDATE sessions SET telemetry_fetched_at = NOW() WHERE id = :i"),
            {"i": worst_id},
        )
    try:
        body = client.get("/api/v1/featured").json()
        assert body["session"]["session_id"] == worst_id
        assert body["session"]["has_telemetry"] is True
        assert body["session"]["type"] == "Q"
        assert body["stats"]["sessions_with_telemetry"] >= 1
    finally:
        with eng.begin() as conn:
            conn.execute(
                sa.text("UPDATE sessions SET telemetry_fetched_at = NULL WHERE id = :i"),
                {"i": worst_id},
            )


def test_featured_ignores_session_without_lap_data(client: TestClient) -> None:
    """A session with no laps must never be featured, however well it ranks.

    The row planted here wins every tier — cached telemetry, type='R', and a
    date far in the future — so only the EXISTS gate can exclude it. Featuring
    it would deep-link visitors into a dashboard that 503s on every chart.
    """
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with eng.begin() as conn:
        circuit_id = conn.scalar(sa.text("SELECT id FROM circuits LIMIT 1"))
        season_id = conn.scalar(sa.text(
            "INSERT INTO seasons (year) VALUES (2099) "
            "ON CONFLICT (year) DO UPDATE SET year=EXCLUDED.year RETURNING id"
        ))
        event_id = conn.scalar(sa.text(
            "INSERT INTO events (season_id, circuit_id, round, name, start_date) "
            "VALUES (:s, :c, 99, 'Lapless Event', '2099-01-01') "
            "ON CONFLICT (season_id, round) DO UPDATE SET name=EXCLUDED.name RETURNING id"
        ), {"s": season_id, "c": circuit_id})
        lapless_id = conn.scalar(sa.text(
            "INSERT INTO sessions (event_id, type, date_start, telemetry_fetched_at) "
            "VALUES (:e, 'R', '2099-01-01 12:00:00+00', NOW()) RETURNING id"
        ), {"e": event_id})
    try:
        body = client.get("/api/v1/featured").json()
        assert body["session"]["session_id"] != lapless_id
        assert body["stats"]["latest_season_year"] == 2026
    finally:
        with eng.begin() as conn:
            conn.execute(sa.text("DELETE FROM sessions WHERE id = :i"), {"i": lapless_id})
            conn.execute(sa.text("DELETE FROM events WHERE id = :i"), {"i": event_id})
            conn.execute(sa.text("DELETE FROM seasons WHERE year = 2099"))


def test_featured_empty_db_returns_200_with_null_session(
    client: TestClient, monkeypatch
) -> None:
    """A database with nothing hydrated is an empty state, not an error."""
    from app.api.v1.routers import featured as featured_router
    from app.db.repositories.featured import DatasetStats

    async def _no_session(db: object) -> None:
        return None

    async def _zero_stats(db: object) -> DatasetStats:
        return DatasetStats(
            sessions_with_lap_data=0,
            total_laps=0,
            drivers=0,
            sessions_with_telemetry=0,
            latest_season_year=None,
        )

    monkeypatch.setattr(featured_router.featured_repo, "get_featured_session", _no_session)
    monkeypatch.setattr(featured_router.featured_repo, "get_dataset_stats", _zero_stats)

    r = client.get("/api/v1/featured")
    assert r.status_code == 200
    body = r.json()
    assert body["session"] is None
    assert body["stats"]["total_laps"] == 0
    assert body["stats"]["latest_season_year"] is None


def test_featured_registered_in_openapi(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    assert "/api/v1/featured" in spec["paths"]
