"""API tests for ``GET /sessions/{id}/ghost-lap``.

OpenF1 is mocked with ``responses``; the circuit, session and drivers are seeded
by a dedicated fixture so geometry, corners and sector fractions are known.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import responses
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.config import settings
from app.services.telemetry_compute import N_POINTS
from tests.api.test_v1_analytics import (
    _FAKE_OPENF1_KEY,
    _SESSIONS_PAYLOAD,
    OPENF1,
    _make_car_data,
    _make_laps_payload,
)

_CAR_A = 911
_CAR_B = 915
_CIRCUIT = "Ghost Test Circuit"
_N_CORNERS = 4
_LAP_B = 77.0  # B's fastest lap is 1 s quicker than A's 78 s


def _circle_xy(n: int = 120) -> tuple[list[float], list[float]]:
    xs = [1000.0 + 600.0 * math.cos(2 * math.pi * i / n) for i in range(n)]
    ys = [-500.0 + 300.0 * math.sin(2 * math.pi * i / n) for i in range(n)]
    return xs, ys


def _seed(
    client: TestClient, *, with_outline: bool, official: bool = True
) -> tuple[int, int, int]:
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    xs, ys = _circle_xy()
    corners = [
        {"number": 1, "letter": None, "distance_m": 400.0},
        {"number": 2, "letter": "a", "distance_m": 1500.0},
        {"number": 3, "letter": "", "distance_m": 3000.0},
        {"number": 4, "letter": None, "distance_m": 4500.0},
    ]
    with eng.begin() as conn:
        circuit_id = conn.scalar(sa.text(
            "INSERT INTO circuits (name, length_km, sector_fractions, x, y, corners) "
            "VALUES (:n, CAST(:len AS NUMERIC), CAST('[0.35, 0.72]' AS JSONB), "
            "        CAST(:x AS JSONB), CAST(:y AS JSONB), CAST(:c AS JSONB)) "
            "ON CONFLICT (name) DO UPDATE SET length_km = EXCLUDED.length_km, "
            "  sector_fractions = EXCLUDED.sector_fractions, x = EXCLUDED.x, "
            "  y = EXCLUDED.y, corners = EXCLUDED.corners "
            "RETURNING id"
        ), {
            "n": _CIRCUIT,
            "x": json.dumps(xs) if with_outline else "null",
            "y": json.dumps(ys) if with_outline else "null",
            "c": json.dumps(corners) if official else "null",
            "len": "5.0" if official else None,
        })
        season_id = conn.scalar(sa.text(
            "INSERT INTO seasons (year) VALUES (2096) "
            "ON CONFLICT (year) DO UPDATE SET year=EXCLUDED.year RETURNING id"
        ))
        event_id = conn.scalar(sa.text(
            "INSERT INTO events (season_id, circuit_id, round, name, start_date) "
            "VALUES (:s, :c, 97, 'Ghost Test Grand Prix', '2096-01-01') "
            "ON CONFLICT (season_id, round) DO UPDATE "
            "  SET name=EXCLUDED.name, circuit_id=EXCLUDED.circuit_id RETURNING id"
        ), {"s": season_id, "c": circuit_id})
        session_id = conn.scalar(sa.text(
            "INSERT INTO sessions (event_id, type, date_start, openf1_session_key) "
            "VALUES (:e, 'Q', '2096-01-01 12:00:00+00', :k) RETURNING id"
        ), {"e": event_id, "k": _FAKE_OPENF1_KEY})
        # One shared team colour: the endpoint must differentiate driver B.
        team_id = conn.scalar(sa.text(
            "INSERT INTO teams (name, color_hex) VALUES ('Ghost Test Team', '#3671C6') "
            "ON CONFLICT (name) DO UPDATE SET color_hex=EXCLUDED.color_hex RETURNING id"
        ))
        drv_a = conn.scalar(sa.text(
            "INSERT INTO drivers (code, full_name) VALUES ('GTA', 'Gina GHOSTA') "
            "ON CONFLICT (code) DO UPDATE SET full_name=EXCLUDED.full_name RETURNING id"
        ))
        drv_b = conn.scalar(sa.text(
            "INSERT INTO drivers (code, full_name) VALUES ('GTB', 'Gus GHOSTB') "
            "ON CONFLICT (code) DO UPDATE SET full_name=EXCLUDED.full_name RETURNING id"
        ))
        for did, car in ((drv_a, _CAR_A), (drv_b, _CAR_B)):
            conn.execute(sa.text(
                "INSERT INTO session_drivers (session_id, driver_id, team_id, car_number) "
                "VALUES (:s, :d, :t, :n) "
                "ON CONFLICT (session_id, driver_id) DO UPDATE SET car_number = EXCLUDED.car_number"
            ), {"s": session_id, "d": did, "t": team_id, "n": car})
        # Official sectors for A's fastest lap only; B has no lap_times row.
        conn.execute(sa.text(
            "INSERT INTO lap_times (session_id, driver_id, lap_number, lap_time_ms, "
            "sector1_ms, sector2_ms, sector3_ms, is_pit_out, is_pit_in) "
            "VALUES (:s, :d, 3, 78000, 25000, 28000, 25000, false, false)"
        ), {"s": session_id, "d": drv_a})
    return session_id, drv_a, drv_b


def _cleanup(session_id: int) -> None:
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with eng.begin() as conn:
        for tbl in ("car_telemetry", "lap_times", "session_drivers"):
            conn.execute(sa.text(f"DELETE FROM {tbl} WHERE session_id=:s"), {"s": session_id})
        conn.execute(sa.text("DELETE FROM sessions WHERE id=:s"), {"s": session_id})


@pytest.fixture()
def ghost_session(client: TestClient) -> Iterator[tuple[int, int, int]]:
    ids = _seed(client, with_outline=True)
    try:
        yield ids
    finally:
        _cleanup(ids[0])


@pytest.fixture()
def ghost_session_no_corner_map(client: TestClient) -> Iterator[tuple[int, int, int]]:
    ids = _seed(client, with_outline=True, official=False)
    try:
        yield ids
    finally:
        _cleanup(ids[0])


@pytest.fixture()
def ghost_session_no_outline(client: TestClient) -> Iterator[tuple[int, int, int]]:
    ids = _seed(client, with_outline=False)
    try:
        yield ids
    finally:
        _cleanup(ids[0])


def _laps() -> list[dict]:
    laps_b = _make_laps_payload(_CAR_B)
    for lap in laps_b:
        if lap["lap_number"] == 3:
            lap["lap_duration"] = _LAP_B
    return _make_laps_payload(_CAR_A) + laps_b


def _get_ghost(client: TestClient, sid: int, a: int, b: int):
    with responses.RequestsMock(assert_all_requests_are_fired=False) as rsps:
        for _ in range(3):
            rsps.add(responses.GET, f"{OPENF1}/sessions", json=_SESSIONS_PAYLOAD)
            rsps.add(responses.GET, f"{OPENF1}/laps", json=_laps())
            rsps.add(responses.GET, f"{OPENF1}/car_data", json=_make_car_data(_CAR_A))
            rsps.add(responses.GET, f"{OPENF1}/car_data", json=_make_car_data(_CAR_B))
        return client.get(f"/api/v1/sessions/{sid}/ghost-lap?driver_a={a}&driver_b={b}")


def test_ghost_lap_happy(client: TestClient, ghost_session: tuple[int, int, int]) -> None:
    sid, drv_a, drv_b = ghost_session
    r = _get_ghost(client, sid, drv_a, drv_b)
    assert r.status_code == 200, r.text
    body = r.json()

    # metadata
    assert body["session_id"] == sid
    assert body["year"] == 2096
    assert body["event_name"] == "Ghost Test Grand Prix"
    assert body["session_type"] == "Q"
    assert body["circuit_name"] == _CIRCUIT
    assert body["n_points"] == N_POINTS == 400
    assert body["lap_length_m"] == pytest.approx(5000.0)
    assert body["corner_source"] == "official"
    assert body["sector_fractions"] == [0.35, 0.72]

    a, b = body["driver_a"], body["driver_b"]
    assert (a["driver_id"], b["driver_id"]) == (drv_a, drv_b)
    assert (a["code"], b["code"]) == ("GTA", "GTB")
    assert (a["full_name"], a["last_name"]) == ("Gina Ghosta", "Ghosta")
    assert (b["full_name"], b["last_name"]) == ("Gus Ghostb", "Ghostb")
    assert a["team_name"] == "Ghost Test Team"
    assert (a["car_number"], b["car_number"]) == (_CAR_A, _CAR_B)
    assert a["lap_number"] == b["lap_number"] == 3
    assert a["lap_time"] == 78.0 and b["lap_time"] == _LAP_B
    assert a["sector_times"] == [25.0, 28.0, 25.0]
    assert b["sector_times"] is None
    assert a["color"] != b["color"]
    for c in (a["color"], b["color"]):
        assert len(c) == 7 and c.startswith("#")

    # per-lap arrays
    for d in (a, b):
        for key in ("t", "speed", "throttle", "brake", "gear", "rpm"):
            assert len(d[key]) == 400, key
        assert d["t"][0] == 0
        assert all(y >= x for x, y in zip(d["t"], d["t"][1:], strict=False))
        assert d["t"][-1] == d["lap_time"]
        assert set(d["brake"]) <= {0, 1}
        assert all(isinstance(v, int) and 0 <= v <= 100 for v in d["throttle"])
        assert d["rpm_max"] == max(d["rpm"])
    assert len(body["gap"]) == 400
    for gp, ta, tb in zip(body["gap"], a["t"], b["t"], strict=True):
        assert gp == pytest.approx(tb - ta, abs=2e-3)
    assert body["gap"][0] == 0
    assert body["gap"][-1] == pytest.approx(_LAP_B - 78.0, abs=2e-3)  # B quicker

    # mini sectors
    ms = body["mini_sectors"]
    assert len(ms) == 25
    assert [m["index"] for m in ms] == list(range(25))
    assert all(m["winner"] in ("a", "b") for m in ms)
    assert ms[0]["winner"] == "b"  # B's constant pace is faster everywhere
    assert ms[0]["margin"] == pytest.approx(78 / 25 - _LAP_B / 25, abs=0.01)

    # track
    tr = body["track"]
    assert len(tr["x"]) == len(tr["y"]) == 1000
    assert tr["x"][0] == tr["x"][-1] and tr["y"][0] == tr["y"][-1]
    assert max(tr["width"], tr["height"]) == 1000
    assert min(tr["x"]) == 0 and min(tr["y"]) == 0
    assert len(tr["sectors"]) == 3
    assert [s["label"] for s in tr["sectors"]] == ["S1", "S2", "S3"]
    assert [s["fraction"] for s in tr["sectors"]] == [0, 0.35, 0.72]
    assert len(tr["corners"]) == _N_CORNERS
    assert [c["label"] for c in tr["corners"]] == ["1", "2a", "3", "4"]
    for c in tr["corners"]:
        assert math.hypot(c["nx"], c["ny"]) == pytest.approx(1, abs=1e-3)
    for s in tr["sectors"]:
        assert math.hypot(s["nx"], s["ny"]) == pytest.approx(1, abs=1e-3)
        assert math.hypot(s["tx"], s["ty"]) == pytest.approx(1, abs=1e-3)

    # story moments: B's steady pace means B leads early and gains through
    # every corner zone. The opening reads the gap at Turn 1 (0.08 at f=0.08),
    # and Turn 1's zone, clipped to start after it, gains under 0.03 s so it
    # drops out. The gap peaks at the line, so there is no comeback.
    moments = body["moments"]
    assert [(m["kind"], m["gainer"], m["headline"]) for m in moments] == [
        ("opening", "b", "Ghostb leads by 0.08s into Turn 1"),
        ("gain", "b", "Ghostb gains 0.06s through Turn 2a"),
        ("gain", "b", "Ghostb gains 0.06s through Turn 3"),
        ("gain", "b", "Ghostb gains 0.06s through Turn 4"),
    ]
    starts = [m["start_fraction"] for m in moments]
    assert starts == sorted(starts)
    for m in moments:
        assert m["t_enter"] < m["t_exit"]


def test_ghost_lap_gap_is_sector_anchored(
    client: TestClient, ghost_session: tuple[int, int, int]
) -> None:
    """Both laps go through the paired fetch, so official sectors anchor the clocks."""
    sid, drv_a, drv_b = ghost_session
    # Anchoring only applies when the official sectors sit within ~10% of the
    # circuit's sector lines (0.35 / 0.72), so the fixture's 25/28/25 for A is
    # replaced by splits that agree with them.
    s1_a, s1_b = 27.3, 26.6
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with eng.begin() as conn:
        conn.execute(sa.text(
            "UPDATE lap_times SET sector1_ms = 27300, sector2_ms = 29000, sector3_ms = 21700 "
            "WHERE session_id = :s AND driver_id = :d AND lap_number = 3"
        ), {"s": sid, "d": drv_a})
        conn.execute(sa.text(
            "INSERT INTO lap_times (session_id, driver_id, lap_number, lap_time_ms, "
            "sector1_ms, sector2_ms, sector3_ms, is_pit_out, is_pit_in) "
            "VALUES (:s, :d, 3, 77000, 26600, 28600, 21800, false, false)"
        ), {"s": sid, "d": drv_b})
        # Serve both laps from the telemetry cache, so the official sectors come
        # from lap_times (a live fetch would take them from OpenF1's /laps).
        for did, car in ((drv_a, _CAR_A), (drv_b, _CAR_B)):
            start = datetime(2099, 4, 1, 15, 3, tzinfo=UTC)
            n = 800  # 100 ms samples spanning the lap and a little beyond
            samples = {
                "dates": [(start + timedelta(milliseconds=100 * i)).isoformat() for i in range(n)],
                "speed": [250.0 + (car % 3) * 10] * n,
                "throttle": [100.0] * n,
                "brake": [0.0] * n,
                "rpm": [12000.0] * n,
                "n_gear": [7.0] * n,
                "drs": [0.0] * n,
            }
            conn.execute(sa.text(
                "INSERT INTO car_telemetry (session_id, driver_id, lap_number, lap_duration, samples) "
                "VALUES (:s, :d, 3, :t, CAST(:j AS JSONB))"
            ), {"s": sid, "d": did, "j": json.dumps(samples), "t": 78.0 if did == drv_a else _LAP_B})
    r = _get_ghost(client, sid, drv_a, drv_b)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["driver_b"]["sector_times"] == [26.6, 28.6, 21.8]

    frac = body["sector_fractions"][0]
    grid = [i / (body["n_points"] - 1) for i in range(body["n_points"])]
    gap_at_s1 = float(np.interp(frac, grid, body["gap"]))
    assert gap_at_s1 == pytest.approx(s1_b - s1_a, abs=5e-3)
    assert body["gap"][-1] == pytest.approx(_LAP_B - 78.0, abs=2e-3)


def _cache_dipping_laps(conn, sid: int, drv_a: int, drv_b: int) -> None:
    """Serve both laps from the telemetry cache, with speed dips at known times."""
    conn.execute(sa.text(
        "INSERT INTO lap_times (session_id, driver_id, lap_number, lap_time_ms, "
        "sector1_ms, sector2_ms, sector3_ms, is_pit_out, is_pit_in) "
        "VALUES (:s, :d, 3, 77000, 26600, 28600, 21800, false, false)"
    ), {"s": sid, "d": drv_b})
    start = datetime(2099, 4, 1, 15, 3, tzinfo=UTC)
    n = 800
    t = np.arange(n) / 10.0
    for did, car, lap in ((drv_a, _CAR_A, 78.0), (drv_b, _CAR_B, _LAP_B)):
        speed = np.full(n, 280.0 + (car % 3) * 5)
        for centre in (12.0, 30.0, 47.0, 63.0):
            speed -= 150.0 * np.exp(-((t - centre * lap / 78.0) ** 2) / (2 * 1.2**2))
        samples = {
            "dates": [(start + timedelta(milliseconds=100 * i)).isoformat() for i in range(n)],
            "speed": [float(v) for v in speed],
            "throttle": [100.0] * n,
            "brake": [0.0] * n,
            "rpm": [12000.0] * n,
            "n_gear": [7.0] * n,
            "drs": [0.0] * n,
        }
        conn.execute(sa.text(
            "INSERT INTO car_telemetry (session_id, driver_id, lap_number, lap_duration, samples) "
            "VALUES (:s, :d, 3, :t, CAST(:j AS JSONB))"
        ), {"s": sid, "d": did, "j": json.dumps(samples), "t": lap})


def test_ghost_lap_without_corner_map_uses_detected_corners(
    client: TestClient, ghost_session_no_corner_map: tuple[int, int, int]
) -> None:
    sid, drv_a, drv_b = ghost_session_no_corner_map
    eng = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with eng.begin() as conn:
        _cache_dipping_laps(conn, sid, drv_a, drv_b)
    r = _get_ghost(client, sid, drv_a, drv_b)
    assert r.status_code == 200, r.text
    body = r.json()

    xs, ys = _circle_xy()
    expected = round(float(np.hypot(np.diff(xs), np.diff(ys)).sum()) / 10.0, 1)
    assert body["corner_source"] == "detected"
    assert body["lap_length_m"] == pytest.approx(expected)
    assert body["track"]["corners"] == []
    assert body["moments"], "four speed dips and a 1 s pace gap should give moments"
    for m in body["moments"]:
        assert "Turn" not in m["title"] and "Turn" not in m["headline"]
    assert any(" km" in m["title"] or m["title"] == "Line to the first corner" for m in body["moments"])


def test_ghost_lap_flat_speed_without_corner_map_is_none(
    client: TestClient, ghost_session_no_corner_map: tuple[int, int, int]
) -> None:
    sid, drv_a, drv_b = ghost_session_no_corner_map
    r = _get_ghost(client, sid, drv_a, drv_b)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["corner_source"] == "none"
    assert body["track"]["corners"] == []
    assert body["moments"] == []
    assert body["lap_length_m"] is not None


def test_ghost_lap_same_driver_is_400(
    client: TestClient, ghost_session: tuple[int, int, int]
) -> None:
    sid, drv_a, _ = ghost_session
    r = client.get(f"/api/v1/sessions/{sid}/ghost-lap?driver_a={drv_a}&driver_b={drv_a}")
    assert r.status_code == 400
    assert "differ" in r.json()["detail"]


def test_ghost_lap_unknown_session_is_404(client: TestClient) -> None:
    r = client.get("/api/v1/sessions/999999/ghost-lap?driver_a=1&driver_b=2")
    assert r.status_code == 404


def test_ghost_lap_driver_not_in_session_is_404(
    client: TestClient, ghost_session: tuple[int, int, int]
) -> None:
    sid, drv_a, _ = ghost_session
    r = client.get(f"/api/v1/sessions/{sid}/ghost-lap?driver_a={drv_a}&driver_b=999999")
    assert r.status_code == 404


def test_ghost_lap_circuit_without_outline_is_503(
    client: TestClient, ghost_session_no_outline: tuple[int, int, int]
) -> None:
    sid, drv_a, drv_b = ghost_session_no_outline
    r = client.get(f"/api/v1/sessions/{sid}/ghost-lap?driver_a={drv_a}&driver_b={drv_b}")
    assert r.status_code == 503
    assert "outline" in r.json()["detail"]


def test_ghost_lap_in_openapi(client: TestClient) -> None:
    spec = client.get("/openapi.json").json()
    op = spec["paths"]["/api/v1/sessions/{session_id}/ghost-lap"]["get"]
    assert {"200", "400", "404", "503"} <= set(op["responses"])
