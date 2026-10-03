"""Shared API-test fixtures.

The API tests run against a Postgres seeded with real 2026 Australian Grand
Prix data. If lap_times is empty here — e.g. because the ETL tests just
truncated everything, or this is a fresh CI Postgres — we hydrate it via a
live OpenF1 call, the same one `backend/scripts/seed_australian_gp_2026.sh`
uses for local dev.

That hydrate lands in the dedicated test database, not the development one:
the root conftest repoints ``settings`` before this module is imported, so the
engines built here already target it.

The async engine in ``app.db.session`` caches connections across the
process; ``TestClient`` runs each request on a fresh event-loop portal,
which breaks pooled asyncpg connections. We work around this by
overriding the ``get_db`` dependency per-test with a fresh ``NullPool``
engine that opens-and-closes one connection per request.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import NullPool

from app.core.config import settings
from app.db.session import get_db
from app.etl import hydrate_session, refresh_driver_stats
from app.main import app


@pytest.fixture(scope="package", autouse=True)
def _ensure_seeded() -> None:
    # Checked independently, not as one combined condition: each test
    # subpackage (api, etl, graphql, llm, ...) gets its own instance of this
    # package-scoped fixture, all sharing the same live Postgres. One
    # package's fresh hydrate can leave lap_times populated while
    # driver_stats — last touched by a *different* package's instance, or
    # wiped by tests/etl's clean_db fixture in between — is still empty.
    engine = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with engine.connect() as conn:
        laps = conn.scalar(sa.text("SELECT COUNT(*) FROM lap_times")) or 0
        stats = conn.scalar(sa.text("SELECT COUNT(*) FROM driver_stats")) or 0
    if laps == 0:
        hydrate_session.run(year=2026, grand_prix="Australian Grand Prix")
        stats = 0  # hydrate never writes driver_stats; force the refresh below
    if stats == 0:
        refresh_driver_stats.run(season_year=2026)


@pytest.fixture()
def client() -> Iterator[TestClient]:
    """Per-test fresh NullPool engine, used by BOTH the get_db dependency
    AND the UserSessionMiddleware (which holds its own session). Without
    the middleware swap, the cross-event-loop guard in asyncpg blows up
    when TestClient creates a new portal per request.
    """
    test_engine = create_async_engine(settings.DATABASE_URL, poolclass=NullPool)
    TestSessionLocal = async_sessionmaker(
        bind=test_engine, expire_on_commit=False, autoflush=False
    )

    async def _override_get_db() -> AsyncIterator:
        async with TestSessionLocal() as session:
            try:
                yield session
            except Exception:
                await session.rollback()
                raise

    import app.core.sessions as _ms_mod
    import app.db.session as _sess_mod
    _orig_engine = _sess_mod.engine
    _orig_factory = _sess_mod.AsyncSessionLocal
    _sess_mod.engine = test_engine
    _sess_mod.AsyncSessionLocal = TestSessionLocal
    _ms_mod.AsyncSessionLocal = TestSessionLocal

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as c:
            yield c
    finally:
        app.dependency_overrides.pop(get_db, None)
        _sess_mod.engine = _orig_engine
        _sess_mod.AsyncSessionLocal = _orig_factory
        _ms_mod.AsyncSessionLocal = _orig_factory
