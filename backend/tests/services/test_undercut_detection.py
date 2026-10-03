"""Undercut detection through the backend analyser.

``RaceAnalyser.detect_undercuts`` needs per-lap positions. The backend's laps
frame (``_load_laps_df``) carries ``date_start`` but no ``date`` column, so the
timestamp merge in ``_build_lap_positions`` can't run; the position frame from
``_synthesise_position_df`` has to carry ``lap_number`` instead. These build the
analyser the way ``analytics_service.build_analyser`` does, minus the DB reads.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pandas as pd

from app.services import analytics_service
from src.race_engine import RaceAnalyser

T0 = datetime(2026, 3, 8, 4, 0, tzinfo=UTC)
# driver_id -> car_number, as _load_car_number_map returns it
DRV_MAP = {19: 63, 7: 12}
CHASER, LEADER = 63, 12


def _laps_df(cars: dict[int, tuple[float, list[tuple[str, float]]]]) -> pd.DataFrame:
    """``{car: (start_offset_s, [(compound, duration_s), ...])}`` as _load_laps_df shapes it.

    Each lap starts when the previous one ended, so ``date_start`` and
    ``lap_duration`` agree the way real OpenF1 rows do.
    """
    rows = []
    for car, (offset, laps) in cars.items():
        clock = offset
        for lap, (compound, duration) in enumerate(laps, start=1):
            rows.append({
                "driver_number": car,
                "lap_number": lap,
                "lap_duration": duration,
                "is_pit_out_lap": False,
                "compound": compound,
                "tyre_life": lap,
                "date_start": T0 + timedelta(seconds=clock),
            })
            clock += duration
    return pd.DataFrame(rows)


def _analyser(laps_df: pd.DataFrame) -> RaceAnalyser:
    assert "date" not in laps_df.columns  # the backend shape that broke the date merge
    return RaceAnalyser(
        laps_df,
        analytics_service._build_stints_df(laps_df),
        analytics_service._synthesise_position_df(laps_df, T0),
    )


# Car 63 starts 2 s behind car 12 and pits at the end of lap 3 (HARD from lap 4).
# Its 96 s out-lap drops it 8 s back, then fresh tyres run 85 s against car 12's
# degrading 91-93 s mediums: still behind after lap 5 (453 s vs 451 s), ahead on lap 6.
UNDERCUT = _laps_df({
    CHASER: (2.0, [("MEDIUM", 90.0)] * 3 + [("HARD", 96.0)] + [("HARD", 85.0)] * 3),
    LEADER: (0.0, [("MEDIUM", 90.0)] * 4 + [("MEDIUM", 91.0), ("MEDIUM", 92.0), ("MEDIUM", 93.0)]),
})

# Same stop, but the out-lap and fresh-tyre pace are too slow to ever get back
# past: 63 stays behind through the whole lookahead window.
NO_PASS = _laps_df({
    CHASER: (2.0, [("MEDIUM", 90.0)] * 3 + [("HARD", 96.0)] + [("HARD", 90.0)] * 3),
    LEADER: (0.0, [("MEDIUM", 90.0)] * 7),
})


def test_synthesised_positions_carry_lap_numbers() -> None:
    pos = analytics_service._synthesise_position_df(UNDERCUT, T0)
    assert list(pos.columns) == ["driver_number", "lap_number", "position", "date"]
    on_lap_3 = pos[pos["lap_number"] == 3].set_index("driver_number")["position"]
    assert on_lap_3.to_dict() == {LEADER: 1, CHASER: 2}


def test_backend_analyser_builds_lap_positions_without_a_date_column() -> None:
    analyser = _analyser(UNDERCUT)
    assert not analyser._lap_positions.empty
    assert analyser._get_position_at_lap(CHASER, 3) == 2  # behind before the stop
    assert analyser._get_position_at_lap(CHASER, 5) == 2  # still behind after lap 5
    assert analyser._get_position_at_lap(CHASER, 6) == 1  # ahead once the fresh tyres bite
    assert analyser._get_position_at_lap(LEADER, 6) == 2


def test_detects_undercut_when_the_pitting_driver_comes_out_ahead() -> None:
    events = _analyser(UNDERCUT).detect_undercuts()
    assert events == [{
        "lap": 4,
        "attacking_driver": CHASER,
        "defending_driver": LEADER,
        "type": "undercut",
    }]


def test_undercut_rows_map_car_numbers_back_to_driver_ids() -> None:
    rows = analytics_service.undercut_events(_analyser(UNDERCUT), drv_map=DRV_MAP)
    assert rows == [{"lap": 4, "attacker_id": 19, "victim_id": 7, "type": "undercut"}]


def test_no_undercut_when_the_pitting_driver_stays_behind() -> None:
    assert _analyser(NO_PASS).detect_undercuts() == []
