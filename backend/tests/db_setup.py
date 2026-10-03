"""Test-database isolation.

The suite is destructive: ``tests/etl``'s ``clean_db`` fixture TRUNCATEs all ten
domain tables before and after every ETL test, and ``tests/api``'s
``_ensure_seeded`` re-hydrates from a live OpenF1 call when it finds them empty.
Pointed at the development database that combination silently destroys whatever
was hydrated there, and the recovery path depends on a rate-limited third-party
API being reachable.

So tests get their own database. Everything routes through
``redirect_settings_to_test_database()``, called once at the top of the root
conftest before any module builds an engine — ``app.db.session`` constructs its
engine at import time from ``settings.DATABASE_URL``, so the redirect has to
happen first.

The name defaults to the development database plus a ``_test`` suffix
(``driver_dna`` -> ``driver_dna_test``) and can be overridden with the
``TEST_DATABASE_URL`` / ``TEST_DATABASE_URL_SYNC`` environment variables, which
is the hook for pointing CI or a colleague's machine somewhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

import sqlalchemy as sa
from sqlalchemy.engine import URL, make_url

# Database used to issue CREATE DATABASE — you cannot create a database from
# inside the one you are creating.
_MAINTENANCE_DB = "postgres"

_TEST_SUFFIX = "_test"


def _with_test_name(url_str: str) -> URL:
    """Same server and credentials, database name suffixed with ``_test``."""
    url = make_url(url_str)
    name = url.database or ""
    if name.endswith(_TEST_SUFFIX):
        return url
    return url.set(database=f"{name}{_TEST_SUFFIX}")


def test_database_urls(async_url: str, sync_url: str) -> tuple[str, str]:
    """Resolve the (async, sync) URLs the suite should use.

    Environment overrides win; otherwise derive from the development URLs.
    """
    async_test = os.environ.get("TEST_DATABASE_URL") or _with_test_name(
        async_url
    ).render_as_string(hide_password=False)
    sync_test = os.environ.get("TEST_DATABASE_URL_SYNC") or _with_test_name(
        sync_url
    ).render_as_string(hide_password=False)
    return async_test, sync_test


def redirect_settings_to_test_database() -> tuple[str, str]:
    """Repoint the global settings object at the test database.

    Mutating the singleton rather than editing each call site is deliberate:
    seventeen places across eleven test modules read ``settings.DATABASE_URL``
    or ``settings.DATABASE_URL_SYNC`` directly, and any new test would silently
    inherit the development database if this were opt-in.

    Pure string assignment — no connection is opened, so this cannot fail on an
    unreachable Postgres and is safe to run at import time.
    """
    from app.core.config import settings

    dev_sync = settings.DATABASE_URL_SYNC
    async_test, sync_test = test_database_urls(settings.DATABASE_URL, dev_sync)

    # The guard that makes the whole arrangement trustworthy. If a bad override
    # ever resolves back to the development database, fail loudly here rather
    # than let clean_db TRUNCATE it.
    if make_url(sync_test).database == make_url(dev_sync).database:
        raise RuntimeError(
            "Test database resolved to the development database "
            f"({make_url(dev_sync).database!r}). The suite truncates tables, so "
            "refusing to run. Unset or fix TEST_DATABASE_URL_SYNC."
        )

    settings.DATABASE_URL = async_test
    settings.DATABASE_URL_SYNC = sync_test
    return async_test, sync_test


# Every domain table, children first. TRUNCATE ... CASCADE also empties
# car_telemetry and saved_analyses, which reference sessions.
DOMAIN_TABLES = [
    "driver_stats",
    "lap_times",
    "race_results",
    "session_drivers",
    "sessions",
    "events",
    "drivers",
    "teams",
    "circuits",
    "seasons",
]


def truncate_domain_tables(engine: sa.Engine) -> None:
    """Empty every domain table and restart ids — refusing anything that is not
    a ``_test`` database. The redirect above should make that impossible, but
    this is the call that would destroy a developer's hydrated race data if it
    ever regressed, so it checks again."""
    db_name = engine.url.database or ""
    if not db_name.endswith(_TEST_SUFFIX):
        raise RuntimeError(
            f"refusing to TRUNCATE {db_name!r} — it is not a test database. "
            "The root conftest should have redirected settings.DATABASE_URL_SYNC."
        )
    with engine.begin() as conn:
        conn.execute(
            sa.text("TRUNCATE " + ", ".join(DOMAIN_TABLES) + " RESTART IDENTITY CASCADE")
        )


def unreachable_message(
    url_str: str, exc: BaseException, *, via_maintenance_db: bool = False
) -> str:
    """Explain why the suite cannot run, without leaking the password.

    Used by every fixture that opens the first connection. They used to call
    ``pytest.skip``, which skipped all 205 tests and still exited 0 — so a CI
    job whose Postgres never came up reported green.
    """
    target = make_url(url_str).render_as_string(hide_password=True)
    orig = getattr(exc, "orig", None) or exc
    text = str(orig).strip()
    first_line = text.splitlines()[0] if text else type(orig).__name__
    via = (
        f" (connecting through the {_MAINTENANCE_DB!r} maintenance database "
        "to create it if needed)"
        if via_maintenance_db
        else ""
    )
    return (
        f"Postgres is not reachable for the backend test suite: {target}{via}\n"
        f"  {first_line}\n"
        "Start it with `make db`, or point TEST_DATABASE_URL / "
        "TEST_DATABASE_URL_SYNC at a reachable server."
    )


def ensure_database_exists(sync_url: str) -> None:
    """CREATE DATABASE if it is not there yet. No-op when it already exists."""
    url = make_url(sync_url)
    target = url.database
    admin = url.set(database=_MAINTENANCE_DB)
    engine = sa.create_engine(admin, isolation_level="AUTOCOMMIT", future=True)
    try:
        with engine.connect() as conn:
            exists = conn.scalar(
                sa.text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": target}
            )
            if not exists:
                # Identifiers cannot be bound as parameters; the name is derived
                # from our own config, not user input.
                conn.execute(sa.text(f'CREATE DATABASE "{target}"'))
    finally:
        engine.dispose()


def migrate_to_head() -> None:
    """Run ``alembic upgrade head`` against the currently-configured database.

    ``alembic/env.py`` reads ``settings.DATABASE_URL_SYNC`` itself, so this
    picks up the test database automatically once the redirect above has run.
    """
    from alembic.config import Config

    from alembic import command

    backend_root = Path(__file__).resolve().parents[1]
    cfg = Config(str(backend_root / "alembic.ini"))
    cfg.set_main_option("script_location", str(backend_root / "alembic"))
    command.upgrade(cfg, "head")
