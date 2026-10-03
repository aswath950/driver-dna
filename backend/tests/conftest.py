"""Top-level test conftest.

Two jobs, and the order of the statements below is load-bearing.

1. Redirect the global settings object at a dedicated test database *before*
   anything imports ``app.db.session``, which builds its engine at import time.
   The suite truncates tables and re-hydrates from OpenF1, so it must never be
   pointed at the development database. See ``tests/db_setup.py``.

2. Re-export the ``client`` fixture from ``tests/api/conftest.py`` so any test
   in the suite can request it without import gymnastics. The fixture swaps the
   global async engine + session factory for a per-test NullPool engine so
   middleware writes (Phase 10's UserSessionMiddleware) don't trip the
   cross-event-loop guard in asyncpg.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from sqlalchemy.engine import make_url

from tests.db_setup import (
    ensure_database_exists,
    migrate_to_head,
    redirect_settings_to_test_database,
    unreachable_message,
)

# MUST run before the `tests.api.conftest` import below, which pulls in
# app.db.session (engine built at import) and app.main (whole app constructed).
TEST_DATABASE_URL, TEST_DATABASE_URL_SYNC = redirect_settings_to_test_database()

from tests.api.conftest import _ensure_seeded, client  # noqa: E402,F401


def _database_ips() -> set[str]:
    """Addresses of the test Postgres — the only non-loopback peer allowed."""
    ips: set[str] = set()
    for url in (TEST_DATABASE_URL, TEST_DATABASE_URL_SYNC):
        host = make_url(url).host
        if not host:
            continue
        try:
            ips.update(str(info[4][0]) for info in socket.getaddrinfo(host, None))
        except socket.gaierror:
            pass
    return ips


@pytest.fixture(scope="session", autouse=True)
def _block_network() -> Iterator[None]:
    """Fail any test that opens a connection beyond loopback / the test DB.

    The suite once silently seeded itself from the live OpenF1 API; this keeps
    it hermetic. Code that swallows the refused connection (e.g. a client with
    retries) still fails the run, via the violation list checked at the end.
    """
    allowed = _database_ips()
    violations: list[str] = []
    real_connect = socket.socket.connect

    def guarded_connect(sock: socket.socket, address) -> None:  # noqa: ANN001
        if sock.family in (socket.AF_INET, socket.AF_INET6) and isinstance(address, tuple):
            host = str(address[0])
            try:
                local = ipaddress.ip_address(host).is_loopback
            except ValueError:  # a hostname rather than an address
                local = host == "localhost"
            if not local and host not in allowed:
                violations.append(f"{host}:{address[1]}")
                raise ConnectionRefusedError(
                    f"network access is blocked in tests ({host}:{address[1]}); "
                    "mock the call or use the recorded OpenF1 snapshot"
                )
        return real_connect(sock, address)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    try:
        yield
    finally:
        socket.socket.connect = real_connect  # type: ignore[method-assign]
    if violations:
        pytest.fail(
            "tests tried to reach the network: " + ", ".join(sorted(set(violations))),
            pytrace=False,
        )


@pytest.fixture()
def race_winner_driver_id() -> int:
    """Id of the seeded Grand Prix winner — a driver certain to have standings.

    Don't hardcode driver 1: ids follow hydrate order (FP1 first), so id 1 can
    be a practice-only reserve, who has no driver_stats row.
    """
    engine = sa.create_engine(TEST_DATABASE_URL_SYNC, future=True)
    try:
        with engine.connect() as conn:
            driver_id = conn.scalar(sa.text(
                "SELECT rr.driver_id FROM race_results rr "
                "JOIN sessions s ON s.id = rr.session_id "
                "WHERE s.type = 'R' AND rr.position = 1 ORDER BY s.id LIMIT 1"
            ))
    finally:
        engine.dispose()
    assert driver_id is not None, "seed has no Grand Prix winner"
    return int(driver_id)


@pytest.fixture(scope="session", autouse=True)
def _test_database() -> Iterator[None]:
    """Create the test database if needed and bring it to head.

    Session-scoped and autouse so it lands before the package-scoped
    ``_ensure_seeded`` fixtures that hydrate data into it.
    """
    try:
        ensure_database_exists(TEST_DATABASE_URL_SYNC)
    except sa.exc.OperationalError as e:
        # Exit, never skip: a skipped session-scoped fixture skips every test
        # in the suite and pytest still exits 0.
        pytest.exit(
            unreachable_message(TEST_DATABASE_URL_SYNC, e, via_maintenance_db=True),
            returncode=pytest.ExitCode.USAGE_ERROR,
        )
    migrate_to_head()
    yield
