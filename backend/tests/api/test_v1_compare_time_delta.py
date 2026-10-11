"""Lap Time Delta regression through the compare endpoints, live and cached.

The pair from ``tests/time_delta_reference.py`` (AUS 2026 Q, RUS lap 21 vs NOR
lap 25) in the seeded test DB. The first request misses the telemetry cache,
fetches car_data from the recorded OpenF1 snapshot and writes it through; the
second is served from the cache without calling OpenF1. Both must give the
same gap, and it must match FastF1's: the alignment runs on the raw cached
samples on every read, so laps cached before the fix are corrected too.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Iterator

import numpy as np
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.core.config import settings
from tests.openf1_replay import replay_openf1
from tests.openf1_snapshot import load_snapshot
from tests.time_delta_reference import NOR, RUS, SESSION_KEY, assert_matches_fastf1


@pytest.fixture()
def rus_nor_session(client: TestClient) -> Iterator[tuple[int, int, int]]:
    """``(session_id, RUS driver_id, NOR driver_id)`` for the seeded qualifying
    session, with neither lap in the telemetry cache before or after the test."""
    engine = sa.create_engine(settings.DATABASE_URL_SYNC, future=True)
    with engine.begin() as conn:
        session_id = conn.scalar(
            sa.text("SELECT id FROM sessions WHERE openf1_session_key = :k"), {"k": SESSION_KEY}
        )
        driver_ids = dict(conn.execute(
            sa.text(
                "SELECT car_number, driver_id FROM session_drivers "
                "WHERE session_id = :s AND car_number IN (:rus, :nor)"
            ),
            {"s": session_id, "rus": RUS, "nor": NOR},
        ).all())

    def clear_cache() -> None:
        with engine.begin() as conn:
            conn.execute(
                sa.text("DELETE FROM car_telemetry WHERE session_id = :s AND driver_id IN (:a, :b)"),
                {"s": session_id, "a": driver_ids[RUS], "b": driver_ids[NOR]},
            )

    clear_cache()
    try:
        yield session_id, driver_ids[RUS], driver_ids[NOR]
    finally:
        clear_cache()
        engine.dispose()


def _plotted(values: list | dict) -> np.ndarray:
    """An array from figure_json: a list, or Plotly's base64 typed array."""
    if isinstance(values, dict):
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=values["dtype"])
    return np.asarray(values, dtype=float)


def _charted_gap(figure_json: str) -> np.ndarray:
    """The gap the Time Delta chart draws: its two leader lines, joined."""
    lines = {
        trace["name"]: _plotted(trace["y"])
        for trace in json.loads(figure_json)["data"]
        if trace.get("mode") == "lines" and "fill" not in trace
    }
    rus_ahead, nor_ahead = lines["RUS ahead"], lines["NOR ahead"]
    return np.where(np.isnan(rus_ahead), nor_ahead, rus_ahead)


def test_time_delta_live_then_cached(
    client: TestClient, rus_nor_session: tuple[int, int, int]
) -> None:
    session_id, rus, nor = rus_nor_session
    url = f"/api/v1/sessions/{session_id}/compare?driver_a={rus}&driver_b={nor}"

    with replay_openf1(load_snapshot()) as served:
        live = client.get(f"{url}&channel=TimeDelta")
    assert live.status_code == 200, live.text
    assert [key.split("?")[0] for key in served] == ["laps", "car_data", "car_data"]

    with replay_openf1({}) as served:  # any OpenF1 request would fail
        cached = client.get(f"{url}&channel=TimeDelta")
        sectors = client.get(
            f"/api/v1/sessions/{session_id}/compare/sectors?driver_a={rus}&driver_b={nor}"
        )
    assert cached.status_code == 200, cached.text
    assert sectors.status_code == 200, sectors.text
    assert served == []

    gaps = []
    for response in (live, cached):
        body = response.json()
        a, b = body["driver_a"], body["driver_b"]
        assert (a["code"], a["fastest_lap_number"]) == ("RUS", 21)
        assert (b["code"], b["fastest_lap_number"]) == ("NOR", 25)
        gap = np.asarray(b["trace"]) - np.asarray(a["trace"])  # cumtime NOR - RUS
        np.testing.assert_allclose(_charted_gap(body["figure_json"]), gap, atol=1e-9)
        assert_matches_fastf1(gap)
        gaps.append(gap)
    np.testing.assert_allclose(gaps[1], gaps[0], atol=1e-9)

    # Both laps are anchored to their official sector times, so the sector
    # splits read off the aligned laps are the official ones.
    body = sectors.json()
    splits = [[body[d][f"sector{n}_ms"] for n in (1, 2, 3)] for d in ("driver_a", "driver_b")]
    np.testing.assert_allclose(splits, [[27498, 17284, 33736], [27754, 17568, 34153]], atol=1)
