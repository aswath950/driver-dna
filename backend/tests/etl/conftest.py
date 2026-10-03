"""Shared ETL fixtures.

Each test gets a fully-truncated database so row counts are deterministic.
Runs against the dedicated test database the root conftest redirects
``settings.DATABASE_URL_SYNC`` to — never the development one. ``clean_db``
re-checks that before issuing its TRUNCATE.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.core.config import settings
from tests.db_setup import truncate_domain_tables, unreachable_message


@pytest.fixture(scope="package", autouse=True)
def _ensure_seeded() -> None:
    """Override the suite-wide seed: every ETL test starts from ``clean_db``'s
    TRUNCATE, so seeding a full race weekend first would be thrown away."""


@pytest.fixture(scope="session")
def engine() -> sa.Engine:
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    try:
        with eng.connect():
            pass
    except sa.exc.OperationalError as e:
        pytest.fail(unreachable_message(settings.DATABASE_URL_SYNC, e), pytrace=False)
    return eng


@pytest.fixture()
def clean_db(engine: sa.Engine) -> Iterator[sa.Engine]:
    """TRUNCATE all 10 tables before AND after each ETL test so they're
    isolated from each other and from any data a previous package hydrated.

    The name check is deliberate belt-and-braces. The root conftest already
    repoints settings at the test database, but this is the fixture that would
    destroy a developer's hydrated race data if that ever regressed, so it
    refuses to run anywhere that isn't a ``_test`` database.
    """
    truncate_domain_tables(engine)
    yield engine
    truncate_domain_tables(engine)


@pytest.fixture()
def db(clean_db: sa.Engine) -> Iterator[Session]:
    with Session(clean_db) as session:
        yield session
