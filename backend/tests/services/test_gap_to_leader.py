"""Gap to leader through the backend: analytics adapter rows and race-chat tool.

The gap-to-leader chart, the race leaderboard's GAP column and the race-chat
gap tool all read ``gap_to_leader_rows``. OpenF1 leaves lap 1 (and some other
laps) without a duration and sometimes drops a lap row altogether, so these
check drivers are compared over the same laps, and that stored lap start
times are used when present.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import pandas as pd
import pytest

from app.llm import race_chat
from app.services import analytics_service
from src.race_engine import RaceAnalyser

T0 = datetime(2026, 3, 8, 4, 0, tzinfo=UTC)
# driver_id -> car_number, as _load_car_number_map returns it
DRV_MAP = {19: 63, 7: 12, 9: 16}


def _laps_df(rows: list[tuple[int, int, float | None, float | None]]) -> pd.DataFrame:
    """Rows of (car, lap, duration_s, start_offset_s), shaped like _load_laps_df."""
    return pd.DataFrame([
        {
            "driver_number": car,
            "lap_number": lap,
            "lap_duration": duration,
            "is_pit_out_lap": lap == 1,
            "compound": "MEDIUM",
            "tyre_life": lap,
            "date_start": None if start is None else T0 + timedelta(seconds=start),
        }
        for car, lap, duration, start in rows
    ])


def _analyser(laps_df: pd.DataFrame) -> RaceAnalyser:
    # Same assembly as analytics_service.build_analyser, minus the DB reads.
    return RaceAnalyser(
        laps_df,
        analytics_service._build_stints_df(laps_df),
        analytics_service._synthesise_position_df(laps_df, T0),
    )


def _final_gaps(rows: list[dict]) -> dict[int, tuple[int, float]]:
    out: dict[int, tuple[int, float]] = {}
    for r in sorted(rows, key=lambda r: r["lap"]):
        out[r["driver_id"]] = (r["lap"], r["gap_sec"])
    return out


# Lap 1 is untimed for everyone (as OpenF1 leaves it) and car 63 has no lap 2
# row. Car 63 leads by 4 s after lap 2, which only the timestamps show: by
# durations alone car 12 looks 0.5 s ahead. Car 16 retires after lap 2.
TIMED = _laps_df([
    (63, 1, None, 0.0), (63, 3, 85.0, 170.0),
    (12, 1, None, 0.3), (12, 2, 85.0, 89.0), (12, 3, 84.5, 174.0),
    (16, 1, None, 0.1), (16, 2, 86.0, 88.5),
])


def test_gap_rows_use_stored_lap_start_times() -> None:
    rows = analytics_service.gap_to_leader_rows(_analyser(TIMED), drv_map=DRV_MAP)
    final = _final_gaps(rows)
    assert final[19] == (3, 0.0)
    assert final[7] == (3, pytest.approx(3.5))
    assert final[9] == (2, pytest.approx(4.5))


def test_gap_rows_without_start_times_compare_the_same_laps() -> None:
    # Rows hydrated before lap_times.date_start existed: durations only.
    laps = _laps_df([
        (63, 1, None, None), (63, 2, 90.0, None), (63, 3, 90.0, None),
        (12, 1, 95.0, None), (12, 2, 91.0, None), (12, 3, 91.0, None),
    ])
    final = _final_gaps(analytics_service.gap_to_leader_rows(_analyser(laps), drv_map=DRV_MAP))
    # Summing only timed laps put car 12 a whole lap (97 s) behind.
    assert final[19] == (3, 0.0)
    assert final[7] == (3, pytest.approx(2.0))


def test_synthesised_positions_follow_lap_completion() -> None:
    pos = analytics_service._synthesise_position_df(TIMED, T0)
    last = pos.sort_values("date").groupby("driver_number").tail(1).set_index("driver_number")
    assert last.loc[63, "position"] == 1
    assert last.loc[63, "date"] == T0 + timedelta(seconds=255)
    assert last.loc[12, "position"] == 2


async def test_leader_gap_tool_names_drivers_and_reports_finishing_gap() -> None:
    codes = {19: "RUS", 7: "ANT", 9: "LEC"}
    with (
        patch.object(
            race_chat, "_build_analyser_and_map",
            AsyncMock(return_value=(_analyser(TIMED), DRV_MAP)),
        ),
        patch.object(race_chat, "_load_driver_codes", AsyncMock(return_value=codes)),
    ):
        summary = json.loads(await race_chat._tool_leader_gap(None, 5))  # type: ignore[arg-type]
    # Running order at the end: most laps first, then smallest gap.
    assert [s["code"] for s in summary] == ["RUS", "ANT", "LEC"]
    assert summary[0]["driver_id"] == 19
    assert (summary[0]["last_lap"], summary[0]["gap_at_last_lap_sec"]) == (3, 0.0)
    assert summary[1]["gap_at_last_lap_sec"] == pytest.approx(3.5)
    assert summary[2]["last_lap"] == 2
