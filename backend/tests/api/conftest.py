"""Shared API-test fixtures.

The suite runs against Postgres seeded with the real 2026 Australian Grand
Prix, replayed from a recorded OpenF1 snapshot through the real hydrate and
refresh-stats code (see ``tests/openf1_snapshot.py``). No network: OpenF1 locks
out all unauthenticated access while an F1 session is live, which used to make
the whole suite error on race weekends.

The seed lands in the dedicated test database, not the development one: the
root conftest repoints ``settings`` before this module is imported, so the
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
from tests.db_setup import truncate_domain_tables
from tests.openf1_replay import replay_openf1
from tests.openf1_snapshot import (
    SNAPSHOT_GRAND_PRIX,
    SNAPSHOT_PATH,
    SNAPSHOT_YEAR,
    load_snapshot,
    snapshot_digest,
)

# Records which snapshot the data came from, so a stale seed (a re-recorded
# snapshot, or a DB seeded by the old live hydrate) is detected and replaced.
_MARKER_SQL = "SELECT obj_description('seasons'::regclass, 'pg_class')"


@pytest.fixture(scope="package", autouse=True)
def _ensure_seeded() -> None:
    """Make sure the test DB holds exactly the snapshot's weekend.

    Package-scoped, so each test subpackage re-checks: tests/etl's clean_db
    truncates everything in between. A no-op when the marker matches and the
    data is there; otherwise the domain tables are emptied (ids restart, so
    session 1 / driver 1 are stable) and the weekend is replayed.
    """
    if not SNAPSHOT_PATH.exists():
        pytest.exit(
            f"Recorded OpenF1 snapshot missing: {SNAPSHOT_PATH}\n"
            "Record it with: cd backend && .venv/bin/python scripts/record_openf1_snapshot.py",
            returncode=pytest.ExitCode.USAGE_ERROR,
        )
    marker = f"seed:{snapshot_digest()}"
    engine = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    try:
        with engine.connect() as conn:
            current = conn.scalar(sa.text(_MARKER_SQL))
            seeded = conn.scalar(sa.text(
                "SELECT EXISTS (SELECT 1 FROM lap_times) AND EXISTS (SELECT 1 FROM driver_stats)"
            ))
        if current == marker and seeded:
            return
        truncate_domain_tables(engine)
        with replay_openf1(load_snapshot()):
            hydrate_session.run(year=SNAPSHOT_YEAR, grand_prix=SNAPSHOT_GRAND_PRIX)
        refresh_driver_stats.run(season_year=SNAPSHOT_YEAR)
        with engine.begin() as conn:
            # A hex digest — safe to inline; COMMENT takes no bind parameters.
            conn.execute(sa.text(f"COMMENT ON TABLE seasons IS '{marker}'"))
    finally:
        engine.dispose()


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
