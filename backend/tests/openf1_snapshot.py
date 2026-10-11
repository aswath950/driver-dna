"""Recorded OpenF1 responses that seed the test database — shared by the
recorder script and the replay used in tests.

The suite used to seed itself by calling the live OpenF1 API. That made every
run depend on a rate-limited third party, and OpenF1 refuses *all*
unauthenticated requests (historical ones included) while any F1 session is
live, so the whole suite errored on race weekends. Instead, the real responses
for one weekend are recorded once with ``backend/scripts/record_openf1_snapshot.py``
and replayed through the real ETL code.

File format (gzip, deterministic bytes so re-recording identical data is a
no-op diff)::

    {"format": 1, "year": 2026, "grand_prix": "...",
     "responses": {"<canonical key>": <JSON body>, ...}}
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit

import app  # noqa: F401  — puts the shared src/ library on sys.path
from src.openf1 import BASE_URL

SNAPSHOT_PATH = Path(__file__).resolve().parent / "fixtures" / "openf1" / "australian_gp_2026.json.gz"
SNAPSHOT_YEAR = 2026
SNAPSHOT_GRAND_PRIX = "Australian Grand Prix"
# Laps whose car_data is recorded as well, exactly as the compare service
# fetches it, for the Lap Time Delta regression test
# (tests/services/test_time_delta_alignment.py): (session_key, driver_number,
# lap_number). Qualifying fastest laps, RUS (63) vs NOR (1).
SNAPSHOT_CAR_DATA_LAPS = ((11230, 63, 21), (11230, 1, 25))
_FORMAT = 1
_BASE_PATH = urlsplit(BASE_URL).path.rstrip("/") + "/"


def canonical_key(url: str) -> str:
    """``endpoint?sorted-query`` for an OpenF1 URL, independent of parameter
    order and percent-encoding, e.g. ``meetings?meeting_name=Australian+Grand+Prix&year=2026``."""
    parts = urlsplit(url)
    path = parts.path
    endpoint = path[len(_BASE_PATH):] if path.startswith(_BASE_PATH) else path.lstrip("/")
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return f"{endpoint}?{query}" if query else endpoint


def save_snapshot(responses: dict[str, Any], *, year: int, grand_prix: str, path: Path) -> None:
    doc = {"format": _FORMAT, "year": year, "grand_prix": grand_prix, "responses": responses}
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))


def load_snapshot(path: Path = SNAPSHOT_PATH) -> dict[str, Any]:
    """The ``responses`` mapping. Raises FileNotFoundError when not recorded."""
    doc = json.loads(gzip.decompress(path.read_bytes()))
    if doc.get("format") != _FORMAT:
        raise ValueError(f"unsupported snapshot format {doc.get('format')!r} in {path}")
    return doc["responses"]


def snapshot_digest(path: Path = SNAPSHOT_PATH) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
