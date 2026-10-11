"""End-to-end ETL test with mocked OpenF1 HTTP.

We patch the OpenF1Client's underlying ``requests`` calls with the
``responses`` lib, then run ``run()`` against the real Postgres DB,
asserting row counts and — critically — that a second run is a no-op.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import pandas as pd
import pytest
import responses
import sqlalchemy as sa

from app.db.models import CompoundType, SessionType
from app.etl import hydrate_session, refresh_driver_stats
from app.etl.hydrate_session import (
    SessionHydrator,
    _points_for,
    _to_compound,
    _to_session_type,
)

OPENF1_BASE = "https://api.openf1.org/v1"

# Two drivers, 5 laps each, both in 1 stint of compound MEDIUM.
_MEETING_KEY = 999
_SESSION_KEY_RACE = 12345

_MOCK_MEETINGS = [
    {
        "meeting_key": _MEETING_KEY,
        "meeting_name": "Synthetic Grand Prix",
        "year": 2099,
    }
]
_MOCK_SESSIONS = [
    {
        "session_key": _SESSION_KEY_RACE,
        "meeting_key": _MEETING_KEY,
        "meeting_name": "Synthetic Grand Prix",
        "session_name": "Race",
        "session_type": "Race",
        "date_start": "2099-04-01T15:00:00+00:00",
        "date_end": "2099-04-01T17:00:00+00:00",
    }
]
_MOCK_DRIVERS = [
    {
        "driver_number": 1, "name_acronym": "VER", "full_name": "Max Verstappen",
        "team_name": "Red Bull", "team_colour": "1E40AF",
    },
    {
        "driver_number": 44, "name_acronym": "HAM", "full_name": "Lewis Hamilton",
        "team_name": "Mercedes", "team_colour": "06B6D4",
    },
]
_MOCK_LAPS = [
    {"driver_number": 1,  "lap_number": n, "lap_duration": 78.5 + n * 0.05,
     "is_pit_out_lap": False, "session_key": _SESSION_KEY_RACE,
     "st_speed": 290, "date_start": f"2099-04-01T15:0{n}:00+00:00"}
    for n in range(1, 6)
] + [
    {"driver_number": 44, "lap_number": n, "lap_duration": 79.1 + n * 0.04,
     "is_pit_out_lap": False, "session_key": _SESSION_KEY_RACE,
     "st_speed": 288, "date_start": f"2099-04-01T15:0{n}:00+00:00"}
    for n in range(1, 6)
]
_MOCK_STINTS = [
    {"driver_number": 1,  "stint_number": 1, "compound": "MEDIUM",
     "tyre_age_at_start": 0, "lap_start": 1, "lap_end": 5,
     "session_key": _SESSION_KEY_RACE},
    {"driver_number": 44, "stint_number": 1, "compound": "soft",  # lowercase, tests normalisation
     "tyre_age_at_start": 2, "lap_start": 1, "lap_end": 5,
     "session_key": _SESSION_KEY_RACE},
]
# Two position rows per driver; the LAST one is the final classification.
_MOCK_POSITION = [
    {"driver_number": 1,  "position": 3, "date": "2099-04-01T15:01:00+00:00",
     "session_key": _SESSION_KEY_RACE},
    {"driver_number": 1,  "position": 1, "date": "2099-04-01T17:00:00+00:00",
     "session_key": _SESSION_KEY_RACE},
    {"driver_number": 44, "position": 1, "date": "2099-04-01T15:01:00+00:00",
     "session_key": _SESSION_KEY_RACE},
    {"driver_number": 44, "position": 2, "date": "2099-04-01T17:00:00+00:00",
     "session_key": _SESSION_KEY_RACE},
]
# Official classification (/session_result) — agrees with the last position rows.
_MOCK_SESSION_RESULT = [
    {"driver_number": 1,  "position": 1, "dnf": False, "dns": False, "dsq": False,
     "number_of_laps": 5, "session_key": _SESSION_KEY_RACE},
    {"driver_number": 44, "position": 2, "dnf": False, "dns": False, "dsq": False,
     "number_of_laps": 5, "session_key": _SESSION_KEY_RACE},
]


_ROUTES = {
    "meetings": _MOCK_MEETINGS,
    "sessions": _MOCK_SESSIONS,
    "drivers":  _MOCK_DRIVERS,
    "laps":     _MOCK_LAPS,
    "stints":   _MOCK_STINTS,
    "position": _MOCK_POSITION,
    "session_result": _MOCK_SESSION_RESULT,
}


@pytest.fixture()
def mocked_openf1() -> Iterator[responses.RequestsMock]:
    """Register each endpoint enough times to cover multiple hydrate runs.

    The ``responses`` lib consumes registrations in FIFO order. Tests that
    call hydrate twice (idempotency check) issue 6 requests per run, so we
    register each endpoint many times — but always with the SAME real payload
    so order can't matter.
    """
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        for _ in range(20):  # covers >3 hydrate calls comfortably
            for path, payload in _ROUTES.items():
                rsps.add(responses.GET, f"{OPENF1_BASE}/{path}", json=payload)
        yield rsps


# ---------------------------------------------------------------------------
# Unit-level helpers
# ---------------------------------------------------------------------------


def test_points_grand_prix_table() -> None:
    assert _points_for(1, SessionType.R) == 25
    assert _points_for(10, SessionType.R) == 1
    assert _points_for(11, SessionType.R) == 0
    assert _points_for(None, SessionType.R) == 0


def test_points_sprint_table() -> None:
    """Sprints score 8-7-6-5-4-3-2-1, not the Grand Prix table."""
    assert [_points_for(p, SessionType.S) for p in range(1, 10)] == [8, 7, 6, 5, 4, 3, 2, 1, 0]


@pytest.mark.parametrize(
    "type_", [SessionType.Q, SessionType.SQ, SessionType.FP1, SessionType.FP2, SessionType.FP3]
)
def test_points_non_scoring_sessions(type_: SessionType) -> None:
    assert _points_for(1, type_) == 0


# --- _sync_results, unit level: capture what would be upserted ---------------


@pytest.fixture()
def captured_upsert(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    box: dict[str, Any] = {}

    def fake_upsert(db, table, *, rows, conflict_cols, update_cols=None):
        box["rows"] = {r["driver_id"]: r for r in rows}
        box["update_cols"] = list(update_cols or [])
        return len(box["rows"])

    monkeypatch.setattr(hydrate_session, "upsert_many", fake_upsert)
    return box


def _sync(type_: SessionType, position: list[dict], result: list[dict]) -> None:
    hydrator = SessionHydrator.__new__(SessionHydrator)  # no DB needed: upsert is captured
    hydrator.db = None
    position_df = pd.DataFrame(position)
    if not position_df.empty:
        position_df["date"] = pd.to_datetime(position_df["date"])
    hydrator._sync_results(
        session_id=1,
        position_df=position_df,
        laps_df=pd.DataFrame(),
        result_df=pd.DataFrame(result),
        num_to_driver_id={1: 101, 44: 144, 16: 116},
        type_=type_,
    )


def _pos(drv: int, position: int, minute: int) -> dict:
    return {"driver_number": drv, "position": position, "date": f"2099-04-01T15:{minute:02d}:00Z"}


def _res(drv: int, position: int | None, **flags: bool) -> dict:
    return {"driver_number": drv, "position": position,
            "dnf": flags.get("dnf", False), "dns": flags.get("dns", False),
            "dsq": flags.get("dsq", False)}


def test_sync_results_uses_official_classification(captured_upsert: dict) -> None:
    """A post-race penalty: live order VER P1, official classification VER P2."""
    _sync(
        SessionType.R,
        position=[_pos(1, 1, 59), _pos(44, 2, 59)],
        result=[_res(44, 1), _res(1, 2)],
    )
    rows = captured_upsert["rows"]
    assert (rows[144]["position"], rows[144]["points"], rows[144]["status"]) == (1, 25, "Finished")
    assert (rows[101]["position"], rows[101]["points"], rows[101]["status"]) == (2, 18, "Finished")
    assert "status" in captured_upsert["update_cols"]


def test_sync_results_flags_dnf_dns_dsq(captured_upsert: dict) -> None:
    _sync(
        SessionType.R,
        # LEC (16) never appears in /position: did not start.
        position=[_pos(1, 1, 59), _pos(44, 2, 30)],
        result=[_res(1, None, dsq=True), _res(44, None, dnf=True), _res(16, None, dns=True)],
    )
    rows = captured_upsert["rows"]
    assert rows[101]["status"] == "DSQ" and rows[101]["points"] == 0
    assert rows[144]["status"] == "DNF" and rows[144]["position"] is None
    assert rows[116]["status"] == "DNS"  # included despite having no position samples


def test_sync_results_classified_retirement_keeps_points(captured_upsert: dict) -> None:
    """A driver who retires late but is still classified scores by position."""
    _sync(SessionType.R, position=[], result=[_res(1, 8, dnf=True)])
    row = captured_upsert["rows"][101]
    assert (row["position"], row["points"], row["status"]) == (8, 4, "DNF")


def test_sync_results_nan_flags_are_false(captured_upsert: dict) -> None:
    """Missing flags arrive as NaN, and bool(nan) is True — must not read as DNF."""
    _sync(SessionType.R, position=[], result=[
        {"driver_number": 1, "position": 1, "dnf": math.nan, "dns": None, "dsq": math.nan},
    ])
    assert captured_upsert["rows"][101]["status"] == "Finished"


def test_sync_results_sprint_points(captured_upsert: dict) -> None:
    _sync(SessionType.S, position=[], result=[_res(1, 1), _res(44, 8)])
    rows = captured_upsert["rows"]
    assert (rows[101]["points"], rows[144]["points"]) == (8, 1)


def test_sync_results_without_classification_leaves_status_unknown(captured_upsert: dict) -> None:
    """No /session_result data: fall back to the last live position, status NULL,
    and don't include status in the update so a re-run can't erase a known one."""
    _sync(SessionType.R, position=[_pos(1, 3, 1), _pos(1, 1, 59)], result=[])
    row = captured_upsert["rows"][101]
    assert (row["position"], row["grid"], row["status"], row["points"]) == (1, 3, None, 25)
    assert "status" not in captured_upsert["update_cols"]


def test_sync_laps_stores_lap_start_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gap to leader is computed from lap start times, so hydrate must keep them."""
    box: dict[str, Any] = {}

    def fake_upsert(db, table, *, rows, conflict_cols, update_cols=None):
        box["rows"], box["update_cols"] = rows, list(update_cols or [])
        return len(rows)

    monkeypatch.setattr(hydrate_session, "upsert_many", fake_upsert)
    hydrator = SessionHydrator.__new__(SessionHydrator)  # no DB needed: upsert is captured
    hydrator.db = None
    laps = pd.DataFrame([
        {"driver_number": 1, "lap_number": 1, "lap_duration": None,
         "is_pit_out_lap": True, "date_start": None},
        {"driver_number": 1, "lap_number": 2, "lap_duration": 78.55,
         "is_pit_out_lap": False, "date_start": "2099-04-01T15:01:30.25+00:00"},
    ])
    hydrator._sync_laps(1, laps, pd.DataFrame(), {1: 101})
    starts = {r["lap_number"]: r["date_start"] for r in box["rows"]}
    assert starts == {1: None, 2: datetime(2099, 4, 1, 15, 1, 30, 250000, tzinfo=UTC)}
    assert "date_start" in box["update_cols"]


def test_sync_laps_stores_sector_times(monkeypatch: pytest.MonkeyPatch) -> None:
    """The lap-delta alignment anchors cached laps to their official sector
    times, so hydrate must keep them (in ms, NULL when OpenF1 has none)."""
    box: dict[str, Any] = {}

    def fake_upsert(db, table, *, rows, conflict_cols, update_cols=None):
        box["rows"], box["update_cols"] = rows, list(update_cols or [])
        return len(rows)

    monkeypatch.setattr(hydrate_session, "upsert_many", fake_upsert)
    hydrator = SessionHydrator.__new__(SessionHydrator)  # no DB needed: upsert is captured
    hydrator.db = None
    laps = pd.DataFrame([
        {"driver_number": 1, "lap_number": 1, "lap_duration": 78.518,
         "is_pit_out_lap": False, "date_start": None,
         "duration_sector_1": 27.498, "duration_sector_2": 17.284, "duration_sector_3": 33.736},
        {"driver_number": 1, "lap_number": 2, "lap_duration": None,
         "is_pit_out_lap": False, "date_start": None,
         "duration_sector_1": 33.644, "duration_sector_2": math.nan, "duration_sector_3": None},
    ])
    hydrator._sync_laps(1, laps, pd.DataFrame(), {1: 101})
    sectors = {
        r["lap_number"]: (r["lap_time_ms"], r["sector1_ms"], r["sector2_ms"], r["sector3_ms"])
        for r in box["rows"]
    }
    assert sectors == {1: (78518, 27498, 17284, 33736), 2: (None, 33644, None, None)}
    assert {"sector1_ms", "sector2_ms", "sector3_ms"} <= set(box["update_cols"])


def test_session_type_mapping() -> None:
    assert _to_session_type("Race") == SessionType.R
    assert _to_session_type("R") == SessionType.R
    assert _to_session_type("Practice 1") == SessionType.FP1
    assert _to_session_type("Qualifying") == SessionType.Q
    assert _to_session_type("Sprint Qualifying") == SessionType.SQ
    assert _to_session_type("Sprint") == SessionType.S
    assert _to_session_type("nonsense") is None
    assert _to_session_type(None) is None


def test_compound_normalisation() -> None:
    assert _to_compound("MEDIUM") == CompoundType.MEDIUM
    assert _to_compound("soft") == CompoundType.SOFT
    assert _to_compound(" Hard ") == CompoundType.HARD
    assert _to_compound("wet") == CompoundType.WET
    assert _to_compound(None) == CompoundType.UNKNOWN
    assert _to_compound("foo") == CompoundType.UNKNOWN


# ---------------------------------------------------------------------------
# Full pipeline
# ---------------------------------------------------------------------------


def _row_counts(engine: sa.Engine) -> dict[str, int]:
    tables = [
        "seasons", "circuits", "events", "sessions", "teams", "drivers",
        "session_drivers", "race_results", "lap_times", "driver_stats",
    ]
    out: dict[str, int] = {}
    with engine.connect() as conn:
        for t in tables:
            out[t] = int(conn.scalar(sa.text(f"SELECT count(*) FROM {t}")) or 0)
    return out


def test_hydrate_run_inserts_expected_rows(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    result = hydrate_session.run(
        year=2099, grand_prix="Synthetic Grand Prix", session_type="R"
    )
    assert result.season_id is not None
    assert result.event_id is not None
    assert len(result.session_ids) == 1
    assert result.counts == {
        "session_drivers": 2,
        "lap_times": 10,        # 2 drivers × 5 laps
        "race_results": 2,
    }
    counts = _row_counts(clean_db)
    assert counts["seasons"] == 1
    assert counts["events"] == 1
    assert counts["sessions"] == 1
    assert counts["teams"] == 2
    assert counts["drivers"] == 2
    assert counts["session_drivers"] == 2
    assert counts["lap_times"] == 10
    assert counts["race_results"] == 2


def test_hydrate_is_idempotent(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    """Running the same hydrate twice must produce identical row counts."""
    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    first = _row_counts(clean_db)
    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    second = _row_counts(clean_db)
    assert first == second


def test_hydrate_dry_run_writes_nothing(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    result = hydrate_session.run(
        year=2099, grand_prix="Synthetic Grand Prix", session_type="R", dry_run=True
    )
    assert result.dry_run is True
    counts = _row_counts(clean_db)
    assert all(v == 0 for v in counts.values()), counts


def test_results_pick_final_position(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    """VER ends 1st (last position row), HAM ends 2nd. Points: 25, 18."""
    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    with clean_db.connect() as conn:
        rows = conn.execute(sa.text(
            "SELECT d.code, rr.position, rr.points "
            "FROM race_results rr JOIN drivers d ON d.id = rr.driver_id "
            "ORDER BY rr.position"
        )).all()
    assert [(r[0], r[1], float(r[2])) for r in rows] == [
        ("VER", 1, 25.0),
        ("HAM", 2, 18.0),
    ]


def test_compound_attached_from_stints(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    """All VER laps should be MEDIUM, all HAM laps SOFT."""
    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    with clean_db.connect() as conn:
        rows = conn.execute(sa.text(
            "SELECT d.code, lt.compound::text, count(*) "
            "FROM lap_times lt JOIN drivers d ON d.id = lt.driver_id "
            "GROUP BY d.code, lt.compound ORDER BY d.code"
        )).all()
    assert [(r[0], r[1], int(r[2])) for r in rows] == [
        ("HAM", "SOFT",   5),
        ("VER", "MEDIUM", 5),
    ]


def test_lap_times_converted_to_ms(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    """First VER lap: lap_duration=78.55s -> 78550ms."""
    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    with clean_db.connect() as conn:
        ms = conn.scalar(sa.text(
            "SELECT lt.lap_time_ms FROM lap_times lt "
            "JOIN drivers d ON d.id = lt.driver_id "
            "WHERE d.code = 'VER' AND lt.lap_number = 1"
        ))
    assert ms == 78550


def test_refresh_driver_stats_after_hydrate(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    res = refresh_driver_stats.run(season_year=2099)
    assert res.rows_affected == 2
    with clean_db.connect() as conn:
        rows = conn.execute(sa.text(
            "SELECT d.code, ds.wins, ds.podiums, float8(ds.points) "
            "FROM driver_stats ds JOIN drivers d ON d.id = ds.driver_id "
            "ORDER BY d.code"
        )).all()
    by_code: dict[str, tuple[Any, ...]] = {r[0]: tuple(r[1:]) for r in rows}
    assert by_code["VER"] == (1, 1, 25.0)
    assert by_code["HAM"] == (0, 1, 18.0)


def test_rehydrate_without_classification_keeps_status(clean_db: sa.Engine) -> None:
    """First run has /session_result (HAM DNF); a second run while it is
    temporarily empty must not overwrite that status with NULL."""
    result_with_dnf = [
        _MOCK_SESSION_RESULT[0],
        {**_MOCK_SESSION_RESULT[1], "position": None, "dnf": True},
    ]
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        # responses serves same-URL registrations in order.
        for result in (result_with_dnf, []):
            for path, payload in _ROUTES.items():
                body = result if path == "session_result" else payload
                rsps.add(responses.GET, f"{OPENF1_BASE}/{path}", json=body)
        hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
        hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    with clean_db.connect() as conn:
        status = conn.scalar(sa.text(
            "SELECT rr.status FROM race_results rr JOIN drivers d ON d.id = rr.driver_id "
            "WHERE d.code = 'HAM'"
        ))
    assert status == "DNF"


def test_hydrate_unknown_session_type_raises(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    with pytest.raises(ValueError, match="unknown session_type"):
        hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="ZZZ")


# ---------------------------------------------------------------------------
# Session-key self-heal (DNA-3)
# ---------------------------------------------------------------------------


def _session_rows(engine: sa.Engine) -> list[tuple[int, int]]:
    with engine.connect() as conn:
        return [
            (int(r[0]), int(r[1]))
            for r in conn.execute(
                sa.text("SELECT id, openf1_session_key FROM sessions ORDER BY id")
            )
        ]


def test_hydrate_repairs_changed_session_key_in_place(
    clean_db: sa.Engine, mocked_openf1: responses.RequestsMock
) -> None:
    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")
    before = _session_rows(clean_db)
    assert len(before) == 1
    sid = before[0][0]
    assert before[0][1] == _SESSION_KEY_RACE
    counts_before = _row_counts(clean_db)

    # The stored key goes stale: OpenF1 now returns a different one.
    with clean_db.begin() as conn:
        conn.execute(sa.text("UPDATE sessions SET openf1_session_key = 55555"))

    hydrate_session.run(year=2099, grand_prix="Synthetic Grand Prix", session_type="R")

    assert _session_rows(clean_db) == [(sid, _SESSION_KEY_RACE)]
    assert _row_counts(clean_db) == counts_before  # children intact, no duplicate
    with clean_db.connect() as conn:
        orphans = conn.scalar(
            sa.text("SELECT count(*) FROM lap_times WHERE session_id <> :s"), {"s": sid}
        )
    assert orphans == 0


def _fresh_event(h: hydrate_session.SessionHydrator) -> int:
    season = h._upsert_season(2099)
    circuit = h._resolve_circuit_id("Synthetic Grand Prix")
    return h._upsert_event(
        season_id=season, circuit_id=circuit, round_n=1, name="X", start_date=None
    )


def test_upsert_session_does_not_repair_when_type_is_ambiguous(
    clean_db: sa.Engine,
) -> None:
    from sqlalchemy.orm import Session as OrmSession

    with OrmSession(clean_db) as db:
        h = hydrate_session.SessionHydrator(db, client=object())  # type: ignore[arg-type]
        event = _fresh_event(h)
        first = h._upsert_session(
            event_id=event, type_=SessionType.SQ, date_start=None, openf1_session_key=1
        )
        second = h._upsert_session(
            event_id=event, type_=SessionType.SQ, date_start=None,
            openf1_session_key=2, allow_key_repair=False,
        )
        assert second != first
        # Several existing rows for (event, type) also blocks repair.
        third = h._upsert_session(
            event_id=event, type_=SessionType.SQ, date_start=None, openf1_session_key=3
        )
        assert third not in (first, second)
        db.commit()
    assert [k for _, k in _session_rows(clean_db)] == [1, 2, 3]


def test_sync_logs_skipped_drivers_and_dropped_laps(
    clean_db: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    import pandas as pd
    from sqlalchemy.orm import Session as OrmSession

    drivers = pd.DataFrame([
        {"driver_number": 1, "name_acronym": "VER", "full_name": "Max",
         "team_name": "Red Bull", "team_colour": "1E40AF"},
        {"driver_number": 7, "name_acronym": "NOT", "full_name": "No Team",
         "team_name": None, "team_colour": None},
    ])
    laps = pd.DataFrame([
        {"driver_number": 1, "lap_number": 1, "lap_duration": 80.0, "is_pit_out_lap": False},
        {"driver_number": 7, "lap_number": 1, "lap_duration": 81.0, "is_pit_out_lap": False},
        {"driver_number": 7, "lap_number": 2, "lap_duration": 81.0, "is_pit_out_lap": False},
    ])
    with OrmSession(clean_db) as db:
        h = hydrate_session.SessionHydrator(db, client=object())  # type: ignore[arg-type]
        event = _fresh_event(h)
        sid = h._upsert_session(
            event_id=event, type_=SessionType.R, date_start=None, openf1_session_key=1
        )
        # Attach straight to the module logger: alembic's fileConfig in other
        # tests can disable it / cut propagation, which would hide caplog.
        lg = hydrate_session.logger
        lg.disabled = False
        lg.propagate = True
        with caplog.at_level("WARNING", logger=lg.name):
            mapping = h._sync_drivers(sid, drivers)
            h._sync_laps(sid, laps, pd.DataFrame(), mapping)
        db.rollback()
    assert "skipped 1 driver(s) with no team (kept 1): NOT" in caplog.text
    assert "dropped 2 lap(s) for 1 driver number(s)" in caplog.text


# ---------------------------------------------------------------------------
# Circuit venue resolution (circuit_key first, GP name as fallback)
# ---------------------------------------------------------------------------


def _hydrate_event_circuit(
    engine: sa.Engine, meeting_name: str, circuit_key: Any
) -> dict[str, Any]:
    """Hydrate a one-session weekend and return the linked circuit row."""
    session = {**_MOCK_SESSIONS[0], "meeting_name": meeting_name}
    if circuit_key is not None:
        session["circuit_key"] = circuit_key
    routes = {**_ROUTES, "sessions": [session]}
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        for _ in range(3):
            for path, payload in routes.items():
                rsps.add(responses.GET, f"{OPENF1_BASE}/{path}", json=payload)
        hydrate_session.run(year=2099, grand_prix=meeting_name, session_type="R")
    with engine.connect() as conn:
        row = conn.execute(
            sa.text(
                "SELECT e.name AS event_name, c.name, c.x, c.y, c.sector_fractions "
                "FROM events e JOIN circuits c ON c.id = e.circuit_id"
            )
        ).one()
    return dict(row._mapping)


def test_hydrate_links_madring_by_circuit_key(clean_db: sa.Engine) -> None:
    from src.circuit_venues import load_circuits

    madring = load_circuits()["Madring"]
    row = _hydrate_event_circuit(clean_db, "Spanish Grand Prix", 153)

    assert row["name"] == "Madring"
    assert row["event_name"] == "Spanish Grand Prix"  # the event keeps the OpenF1 meeting name
    assert row["x"] == madring["x"]
    assert row["y"] == madring["y"]
    assert row["sector_fractions"] == madring["sector_fractions"]


def test_hydrate_links_barcelona_by_circuit_key(clean_db: sa.Engine) -> None:
    row = _hydrate_event_circuit(clean_db, "Barcelona Grand Prix", 15)

    assert row["name"] == "Spanish Grand Prix"
    assert row["event_name"] == "Barcelona Grand Prix"


def test_hydrate_unknown_key_with_conflicting_name_links_unknown(
    clean_db: sa.Engine, caplog: pytest.LogCaptureFixture
) -> None:
    lg = hydrate_session.logger
    lg.disabled = False
    lg.propagate = True
    with caplog.at_level("WARNING", logger=lg.name):
        row = _hydrate_event_circuit(clean_db, "Bahrain Grand Prix", 9999)

    assert row["name"] == "Unknown"
    assert row["x"] is None
    assert "Bahrain Grand Prix" in caplog.text
    assert "9999" in caplog.text


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_hydrate_without_circuit_key_falls_back_to_name(
    clean_db: sa.Engine, missing: float | None
) -> None:
    # Rows predating OpenF1's circuit_key (or NaN after a frame merge) resolve by
    # name/alias exactly as before.
    row = _hydrate_event_circuit(clean_db, "Barcelona Grand Prix", missing)

    assert row["name"] == "Spanish Grand Prix"
    assert row["x"] is not None
