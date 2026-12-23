"""Write the golden fixtures for the Rust openf1 crate.

The cloud sessions this port was built in can't reach api.openf1.org, so these
fixtures are *made-up* OpenF1-shaped responses, not recordings. Each scenario
queues HTTP responses (or network failures), runs a sequence of client calls
through the Python ``src/openf1.py`` with ``requests`` and ``time.sleep``
patched out, and records:

* every request the client made (endpoint and query parameters, in order),
* every backoff sleep it asked for,
* what each call returned: rows (as JSON records), a session status, or the
  error it raised,
* for live clients, the watermarks after each call.

``rust/crates/openf1/tests/golden.rs`` replays the same responses through the
Rust client and checks it makes the same requests, sleeps and returns the same.

Records are normalised so both sides compare like for like: null/NaN/NaT
cells are dropped, timestamps become integer microseconds since 1970, and a
lap's ``date_start`` text (kept as text by Python, parsed by Rust) is parsed
here as ISO 8601.

**One known difference.** ``pd.to_datetime`` without ``format=`` guesses the
format from the first date in a column and turns every date written another
way into NaT. OpenF1 leaves out the fraction of a second when it is zero
(``...T09:35:51+00:00``), so after a date with a fraction such a date is lost
in Python. The Rust client parses each date on its own and keeps it. The
generator finds these cells (by re-parsing with ``format="ISO8601"``) and lists
them under ``known_differences``; the Rust test checks Rust returns the
correctly parsed date there and matches Python exactly everywhere else.

Usage, from the repository root (needs numpy, pandas and requests):

    python rust/scripts/golden_openf1.py            # rewrite the fixtures
    python rust/scripts/golden_openf1.py --check    # fail if they are stale
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden_io import REPO, write_or_check  # noqa: E402

sys.path.insert(0, str(REPO))
from src.openf1 import BASE_URL, OpenF1AuthError, OpenF1Client, OpenF1UnavailableError  # noqa: E402

OUT = REPO / "rust" / "crates" / "openf1" / "tests" / "golden" / "openf1.json"


# ---------------------------------------------------------------------------
# Made-up OpenF1 data (shapes follow https://openf1.org)
# ---------------------------------------------------------------------------

def ok(rows) -> dict:
    return {"status": 200, "body": json.dumps(rows)}


def status(code: int, body: str = "") -> dict:
    return {"status": code, "body": body}


TIMEOUT = {"error": "timeout"}
CONN_ERROR = {"error": "connection"}

LAPS = [
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 1, "lap_number": 1,
     "date_start": None, "lap_duration": None, "is_pit_out_lap": False,
     "duration_sector_1": None, "duration_sector_2": 31.322, "duration_sector_3": 27.517,
     "i1_speed": 301, "i2_speed": 278, "st_speed": 287,
     "segments_sector_1": [None, 2049, 2049, 2051], "segments_sector_2": [2049, 2049], "segments_sector_3": [2048]},
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 1, "lap_number": 2,
     "date_start": "2023-09-03T13:05:31.887000+00:00", "lap_duration": 85.982, "is_pit_out_lap": False,
     "duration_sector_1": 27.101, "duration_sector_2": 31.402, "duration_sector_3": 27.479,
     "i1_speed": 318, "i2_speed": 283, "st_speed": 331,
     "segments_sector_1": [2049, 2049], "segments_sector_2": [2051, 2049], "segments_sector_3": [2049]},
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 44.0, "lap_number": 2,
     "date_start": "2023-09-03T13:05:33.002000+00:00", "lap_duration": 86.511, "is_pit_out_lap": True,
     "duration_sector_1": 27.4, "duration_sector_2": 31.6, "duration_sector_3": 27.511,
     "i1_speed": 315, "i2_speed": None},
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 44, "lap_number": 3,
     "date_start": "2023-09-03T13:06:59.513Z", "lap_duration": 85.7, "is_pit_out_lap": None,
     "duration_sector_1": 27.0, "duration_sector_2": 31.2, "duration_sector_3": 27.5, "st_speed": 329.5},
]

STINTS = [
    {"meeting_key": 1219, "session_key": 9161, "stint_number": 1, "driver_number": 1,
     "lap_start": 1, "lap_end": 20, "compound": "MEDIUM", "tyre_age_at_start": 0},
    {"meeting_key": 1219, "session_key": 9161, "stint_number": 2, "driver_number": 1,
     "lap_start": 21, "lap_end": 51, "compound": "HARD", "tyre_age_at_start": 3},
    {"meeting_key": 1219, "session_key": 9161, "stint_number": 1, "driver_number": 44,
     "lap_start": 1, "lap_end": None, "compound": None, "tyre_age_at_start": 2},
]

CAR_DATA = [
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 55, "date": "2023-09-16T13:08:19.923000+00:00",
     "rpm": 11141, "speed": 315, "n_gear": 8, "throttle": 99, "brake": 0, "drs": 12},
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 55, "date": "2023-09-16T13:08:20.203000+00:00",
     "rpm": 11023, "speed": 312, "n_gear": 8, "throttle": 99, "brake": 0, "drs": 12},
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 55, "date": "not a date",
     "rpm": 10950, "speed": 301, "n_gear": 7, "throttle": 0, "brake": 100, "drs": 8},
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 55, "date": "2023-09-16T13:08:20.763+02:00",
     "rpm": None, "speed": 280, "n_gear": 7, "throttle": 0, "brake": 100},
]

POSITION = [
    {"meeting_key": 1217, "session_key": 9144, "driver_number": 40, "date": "2023-08-26T09:30:47.199000+00:00", "position": 2},
    {"meeting_key": 1217, "session_key": 9144, "driver_number": 40, "date": "2023-08-26T09:35:51.477000+00:00", "position": 3},
    {"meeting_key": 1217, "session_key": 9144, "driver_number": 81, "date": "2023-08-26T09:35:51+00:00", "position": 2},
]

SESSION_RESULT = [
    {"meeting_key": 1229, "session_key": 9165, "driver_number": 1, "position": 1, "number_of_laps": 57,
     "dnf": False, "dns": False, "dsq": False, "duration": 5455.893, "gap_to_leader": 0},
    {"meeting_key": 1229, "session_key": 9165, "driver_number": 11, "position": 2, "number_of_laps": 57,
     "dnf": False, "dns": False, "dsq": False, "duration": 5467.88, "gap_to_leader": 11.987},
    {"meeting_key": 1229, "session_key": 9165, "driver_number": 2, "position": 19, "number_of_laps": 56,
     "dnf": False, "dns": False, "dsq": False, "duration": None, "gap_to_leader": "+1 LAP"},
    {"meeting_key": 1229, "session_key": 9165, "driver_number": 77, "position": None, "number_of_laps": 0,
     "dnf": False, "dns": True, "dsq": False, "duration": None, "gap_to_leader": None},
]

LOCATION = [
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 81, "date": "2023-09-16T13:03:35.292000+00:00",
     "x": 567, "y": 3195, "z": 187},
    {"meeting_key": 1219, "session_key": 9161, "driver_number": 81, "date": "2023-09-16T13:03:35.752000+00:00",
     "x": 489.5, "y": 3403, "z": 186},
]

DRIVERS = [
    {"meeting_key": 1219, "session_key": 9158, "driver_number": 1, "broadcast_name": "M VERSTAPPEN",
     "full_name": "Max VERSTAPPEN", "name_acronym": "VER", "team_name": "Red Bull Racing", "team_colour": "3671C6",
     "first_name": "Max", "last_name": "Verstappen", "headshot_url": "https://example.invalid/ver.png",
     "country_code": "NED"},
    {"meeting_key": 1219, "session_key": 9158, "driver_number": 63, "full_name": "George RUSSELL",
     "name_acronym": "RUS", "team_name": "Mercedes", "team_colour": None},
]

MEETINGS_RESCHEDULED = [
    {"meeting_key": 1300, "meeting_name": "Emilia Romagna Grand Prix", "year": 2023, "circuit_key": 6,
     "date_start": "2023-05-19T11:30:00+00:00", "is_cancelled": True},
    {"meeting_key": 1301, "meeting_name": "Emilia Romagna Grand Prix", "year": 2023, "circuit_key": 6,
     "date_start": "2023-10-20T11:30:00+00:00", "is_cancelled": False},
    {"meeting_key": 1299, "meeting_name": "Emilia Romagna Grand Prix", "year": 2023, "circuit_key": 6,
     "date_start": "2023-04-01T11:30:00+00:00", "is_cancelled": None},
]

MEETINGS_UNSORTED = [
    {"meeting_key": 1402.0, "meeting_name": "Italian Grand Prix", "date_start": "2024-08-30T11:30:00+00:00"},
    {"meeting_key": 1401, "meeting_name": "Italian Grand Prix", "date_start": "2024-09-30T11:30:00+00:00"},
    {"meeting_key": 1400, "meeting_name": "Italian Grand Prix", "date_start": "2024-01-30T11:30:00+00:00"},
]

MEETINGS_ONE_UNDATED = [
    {"meeting_key": 1500, "meeting_name": "Test", "date_start": "2024-08-30T11:30:00+00:00"},
    {"meeting_key": 1501, "meeting_name": "Test"},
    {"meeting_key": 1502, "meeting_name": "Test", "date_start": "2024-09-30T11:30:00+00:00"},
]

SESSIONS = [
    {"session_key": 9140, "session_name": "Practice 1", "session_type": "Practice", "meeting_key": 1301,
     "date_start": "2023-10-20T11:30:00+00:00", "date_end": "2023-10-20T12:30:00+00:00",
     "circuit_key": 6, "circuit_short_name": "Imola", "country_name": "Italy", "gmt_offset": "02:00:00", "year": 2023},
    {"session_key": 9141, "session_name": "Race", "session_type": "Race", "meeting_key": 1301,
     "date_start": "2023-10-22T13:00:00+00:00", "date_end": "garbage",
     "circuit_key": 6, "location": "Imola", "year": 2023},
]

LIVE_LAPS_1 = [
    {"session_key": 9999, "driver_number": 1, "lap_number": 5, "lap_duration": 90.1, "date": "2024-05-01T10:00:05.5+00:00"},
    {"session_key": 9999, "driver_number": 4, "lap_number": 5, "lap_duration": 90.4, "date": "2024-05-01T10:00:07+00:00"},
]
LIVE_LAPS_2 = [
    {"session_key": 9999, "driver_number": 1, "lap_number": 6, "lap_duration": 89.9, "date": "2024-05-01T10:01:35+00:00"},
]
LIVE_POS_1 = [
    {"session_key": 9999, "driver_number": 1, "position": 1, "date": "2024-05-01T10:00:05.500000+00:00"},
    {"session_key": 9999, "driver_number": 4, "position": 2, "date": "2024-05-01T10:00:03+00:00"},
]
LIVE_POS_2 = [
    {"session_key": 9999, "driver_number": 4, "position": 1, "date": "2024-05-01T10:02:00+00:00"},
]

LONG_TEXT = "Service temporarily unavailable. " * 12

SCENARIOS = [
    # --- every endpoint, happy path ----------------------------------------
    ("laps", "historical", False, [ok(LAPS)], [("get_laps", {"session_key": 9161})]),
    ("stints", "historical", False, [ok(STINTS)], [("get_stints", {"session_key": 9161})]),
    ("car_data_window", "historical", False, [ok(CAR_DATA)], [("get_car_data", {
        "session_key": 9161, "driver_number": 55,
        "date_gte": "2023-09-16T13:08:00", "date_lte": "2023-09-16T13:09:00"})]),
    ("car_data_latest_no_filters", "historical", False, [ok(CAR_DATA[:1])],
     [("get_car_data", {"session_key": "latest"})]),
    ("position", "historical", False, [ok(POSITION)], [("get_position", {"session_key": 9144})]),
    ("session_result", "historical", False, [ok(SESSION_RESULT)], [("get_session_result", {"session_key": 9165})]),
    ("location", "historical", False, [ok(LOCATION)], [("get_location", {
        "session_key": 9161, "driver_number": 81, "date_gte": "2023-09-16T13:03:35"})]),
    ("drivers", "historical", False, [ok(DRIVERS)], [("get_drivers", {"session_key": 9158})]),

    # --- get_sessions: meeting lookup ---------------------------------------
    ("sessions_skip_cancelled", "historical", False, [ok(MEETINGS_RESCHEDULED), ok(SESSIONS)],
     [("get_sessions", {"year": 2023, "grand_prix": "Emilia Romagna Grand Prix"})]),
    ("sessions_latest_meeting", "historical", False, [ok(MEETINGS_UNSORTED), ok(SESSIONS[:1])],
     [("get_sessions", {"year": 2024, "grand_prix": "Italian Grand Prix"})]),
    ("sessions_undated_meeting_sorts_last", "historical", False, [ok(MEETINGS_ONE_UNDATED), ok([])],
     [("get_sessions", {"year": 2024, "grand_prix": "Test"})]),
    ("sessions_no_meeting_key", "historical", False, [ok([{"meeting_name": "X"}])],
     [("get_sessions", {"year": 2024, "grand_prix": "X"})]),
    ("sessions_no_meeting", "historical", False, [status(404, '{"detail":"No results found."}')],
     [("get_sessions", {"year": 2024, "grand_prix": "Nowhere Grand Prix"})]),
    ("sessions_all_cancelled", "historical", False, [ok([MEETINGS_RESCHEDULED[0]])],
     [("get_sessions", {"year": 2023, "grand_prix": "Emilia Romagna Grand Prix"})]),

    # --- empty answers --------------------------------------------------------
    ("not_found_is_empty", "historical", True, [status(404)], [("get_laps", {"session_key": 1})]),
    ("empty_list", "historical", True, [ok([])], [("get_stints", {"session_key": 1})]),
    ("null_body", "historical", True, [status(200, "null")], [("get_stints", {"session_key": 1})]),

    # --- retries and backoff --------------------------------------------------
    ("retry_then_success", "historical", False, [status(500, "oops"), status(429), ok(STINTS[:1])],
     [("get_stints", {"session_key": 9161})]),
    ("lenient_exhausted_is_empty", "historical", False, [status(500), status(502), status(503)],
     [("get_laps", {"session_key": 9161})]),
    ("strict_exhausted_raises", "historical", True, [status(500), status(502), status(503)],
     [("get_laps", {"session_key": 9161})]),
    ("strict_timeouts_raise", "historical", True, [TIMEOUT, CONN_ERROR, TIMEOUT],
     [("get_position", {"session_key": 9161})]),
    ("bad_json_then_success", "historical", True, [status(200, "<html>busy</html>"), ok(LOCATION)],
     [("get_location", {"session_key": 9161})]),
    ("dict_body_is_retried", "historical", False, [status(200, '{"detail":"x"}')] * 3,
     [("get_laps", {"session_key": 9161})]),
    ("timeout_then_404", "historical", True, [TIMEOUT, status(404)], [("get_laps", {"session_key": 9161})]),

    # --- 401 -------------------------------------------------------------------
    ("auth_json_detail", "historical", False,
     [status(401, '{"detail": "  Live F1 session in progress: try again after it ends.  "}')],
     [("get_laps", {"session_key": 9161})]),
    ("auth_text_body_truncated", "historical", False, [status(401, "  " + LONG_TEXT)],
     [("get_laps", {"session_key": 9161})]),
    ("auth_empty_body", "historical", True, [status(401, "")], [("get_laps", {"session_key": 9161})]),
    ("auth_empty_detail_uses_text", "historical", False, [status(401, '{"detail": ""}')],
     [("get_laps", {"session_key": 9161})]),
    ("auth_after_retry", "historical", False, [status(503), status(401, '{"detail": "key required"}')],
     [("get_stints", {"session_key": 9161})]),

    # --- session_status ---------------------------------------------------------
    ("status_exists", "historical", False, [ok(SESSIONS[:1])], [("session_status", {"session_key": 9140})]),
    ("status_empty_is_not_found", "historical", False, [ok([])], [("session_status", {"session_key": 1})]),
    ("status_404", "historical", False, [status(404)], [("session_status", {"session_key": 1})]),
    ("status_unknown", "historical", False, [status(503), TIMEOUT, status(500, "x")],
     [("session_status", {"session_key": 1})]),
    ("status_retry_then_exists", "historical", False, [status(200, "not json"), ok(SESSIONS[:1])],
     [("session_status", {"session_key": 9140})]),
    ("status_auth", "historical", False, [status(401, '{"detail":"nope"}')], [("session_status", {"session_key": 1})]),
    ("session_exists_false_on_unknown", "historical", False, [TIMEOUT] * 3, [("session_exists", {"session_key": 1})]),
    ("session_exists_true", "historical", False, [ok(SESSIONS)], [("session_exists", {"session_key": 9140})]),

    # --- live polling and watermarks -----------------------------------------------
    ("live_laps_watermark", "live", False, [ok(LIVE_LAPS_1), ok(LIVE_LAPS_2), ok([])],
     [("get_live_laps", {}), ("get_live_laps", {}), ("get_live_laps", {})]),
    ("live_laps_without_date_keep_no_watermark", "live", False, [ok(LAPS[1:3]), ok(LAPS[3:])],
     [("get_live_laps", {}), ("get_live_laps", {})]),
    ("live_position_watermark", "live", False, [ok(LIVE_POS_1), ok(LIVE_POS_2), status(500), status(500), status(500)],
     [("get_live_position", {}), ("get_live_position", {}), ("get_live_position", {})]),
    ("live_stints_and_others", "live", False, [ok(STINTS), ok(CAR_DATA[:2]), ok(DRIVERS)],
     [("get_live_stints", {}), ("get_live_car_data", {}), ("get_live_drivers", {})]),
    ("live_client_historical_call", "live", False, [ok(STINTS)], [("get_stints", {"session_key": 9161})]),
]


# ---------------------------------------------------------------------------
# Running the Python client against queued responses
# ---------------------------------------------------------------------------

class FakeSession:
    """Stands in for requests.Session: hands out queued responses in order."""

    def __init__(self, responses: list[dict]):
        self.queue = list(responses)
        self.log: list[dict] = []
        self.last_items: list = []  # JSON rows of the newest 200 answer

    def get(self, url, params=None, timeout=None):
        assert url.startswith(BASE_URL + "/"), url
        self.log.append({
            "endpoint": url[len(BASE_URL) + 1:],
            "params": [[k, str(v)] for k, v in (params or {}).items()],
        })
        spec = self.queue.pop(0)
        if spec.get("error") == "timeout":
            raise requests.Timeout("read timed out")
        if spec.get("error") == "connection":
            raise requests.ConnectionError("connection refused")
        if spec["status"] == 200:
            try:
                self.last_items = json.loads(spec["body"]) or []
            except ValueError:
                pass
        resp = requests.Response()
        resp.status_code = spec["status"]
        resp._content = spec["body"].encode()
        resp.encoding = "utf-8"
        resp.url = url
        resp.reason = "Fake"
        return resp


def norm_value(v):
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, pd.Timestamp):
        return int(v.value // 1000)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(float(v)) else float(v)
    return v


# Date columns the Python client parses with pd.to_datetime, per method.
PARSED_DATES = {
    "get_sessions": ["date_start", "date_end"],
    "get_car_data": ["date"], "get_live_car_data": ["date"],
    "get_position": ["date"], "get_live_position": ["date"],
    "get_location": ["date"],
}


def iso8601_micros(raw_items: list, field: str) -> list:
    """Each item's ``field`` parsed on its own as ISO 8601 (NaT -> None)."""
    texts = [item.get(field) if isinstance(item, dict) else None for item in raw_items]
    parsed = pd.to_datetime(pd.Series(texts, dtype=object), utc=True, errors="coerce", format="ISO8601")
    return [norm_value(v) for v in parsed]


def norm_frame(df: pd.DataFrame, method: str, raw_items: list) -> tuple[list[dict], list[dict]]:
    records = []
    for row in df.to_dict(orient="records"):
        rec = {k: norm_value(v) for k, v in row.items()}
        records.append({k: v for k, v in rec.items() if v is not None})
    known = []
    if records:
        assert len(raw_items) == len(records), method
        if "laps" in method:
            for rec, value in zip(records, iso8601_micros(raw_items, "date_start")):
                rec.pop("date_start", None)
                if value is not None:
                    rec["date_start"] = value
        for field in PARSED_DATES.get(method, []):
            for i, (rec, value) in enumerate(zip(records, iso8601_micros(raw_items, field))):
                if field not in rec and value is not None:
                    known.append({"row": i, "field": field, "rust": value})
    return records, known


def run(method: str, client: OpenF1Client, args: dict, fake: FakeSession) -> tuple[dict, list[dict]]:
    try:
        out = getattr(client, method)(**args)
    except OpenF1AuthError as exc:
        return {"error": "auth", "message": str(exc), "detail": exc.detail}, []
    except OpenF1UnavailableError:
        return {"error": "unavailable"}, []
    if isinstance(out, pd.DataFrame):
        rows, known = norm_frame(out, method, fake.last_items)
        return {"rows": rows}, known
    if isinstance(out, bool):
        return {"exists": out}, []
    return {"status": out}, []


def build() -> dict:
    scenarios = []
    for name, mode, strict, responses, calls in SCENARIOS:
        client = OpenF1Client(mode=mode, strict=strict)
        fake = FakeSession(responses)
        client._session = fake
        sleeps: list[float] = []
        recorded = []
        with patch("src.openf1.time.sleep", side_effect=lambda s: sleeps.append(float(s))):
            for method, args in calls:
                fake.log.clear()
                fake.last_items = []
                sleeps.clear()
                result, known = run(method, client, args, fake)
                recorded.append({
                    "method": method,
                    "args": args,
                    "requests": list(fake.log),
                    "sleeps": list(sleeps),
                    "result": result,
                    "known_differences": known,
                    "watermarks": {
                        "laps": client._last_lap_ts,
                        "stints": client._last_stint_ts,
                        "positions": client._last_position_ts,
                    } if mode == "live" else None,
                })
        assert not fake.queue, f"{name}: {len(fake.queue)} responses left unused"
        scenarios.append({"name": name, "mode": mode, "strict": strict, "responses": responses, "calls": recorded})
    return {"scenarios": scenarios}


if __name__ == "__main__":
    raise SystemExit(write_or_check(OUT, build(), "golden_openf1.py", __doc__.splitlines()[0]))
