"""Serve recorded OpenF1 responses (see ``tests/openf1_snapshot.py``) to the
real ETL code, so the test database is seeded without any network access."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import requests
import responses

from tests.openf1_snapshot import BASE_URL, canonical_key

_RECORD_HINT = "re-record with: .venv/bin/python scripts/record_openf1_snapshot.py"


class SnapshotMiss(AssertionError):
    """The code under test asked OpenF1 for something the snapshot doesn't
    have. An AssertionError on purpose: ``OpenF1Client._get`` retries
    ``requests`` errors, and a miss must fail at once, not after backoff."""


@contextmanager
def replay_openf1(recorded: dict[str, Any]) -> Iterator[list[str]]:
    """Intercept every request to the OpenF1 base URL and answer it from
    ``recorded``. Yields the list of canonical keys served, in order.

    FastF1 corner seeding, which ``hydrate_session.run`` triggers after its
    commit, is switched off: it is a separate (live, slow) source, and no test
    depends on corner data.
    """
    served: list[str] = []

    def answer(request: requests.PreparedRequest) -> tuple[int, dict[str, str], str]:
        key = canonical_key(request.url or "")
        if key not in recorded:
            raise SnapshotMiss(f"OpenF1 request not in the recorded snapshot: {key!r} — {_RECORD_HINT}")
        served.append(key)
        return 200, {"Content-Type": "application/json"}, json.dumps(recorded[key])

    with (
        responses.RequestsMock(assert_all_requests_are_fired=False) as mock,
        patch("app.etl.seed_circuit_corners.seed_for_event", return_value=None),
    ):
        mock.add_callback(responses.GET, re.compile(re.escape(BASE_URL) + r"/.*"), callback=answer)
        yield served
