"""Regression test for fake gap spikes in the Lap Time Delta (OpenF1-only path).

2026 Australian GP qualifying, RUS lap 21 (1:18.518) vs NOR lap 25 (1:19.475),
replayed from the recorded OpenF1 snapshot: the ``/laps`` and ``/car_data``
responses the compare service fetches for this pair. The chart showed NOR
+1.76 s behind near Turn 13, where FastF1 has +1.084 s. The criteria and
FastF1's curve are in ``tests/time_delta_reference.py``.

The API test ``tests/api/test_v1_compare_time_delta.py`` runs the same pair
through the endpoint, from OpenF1 and then from the telemetry cache.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from app.services import compare_service
from app.services import telemetry_compute as tc
from src.openf1 import OpenF1Client
from tests.openf1_replay import replay_openf1
from tests.openf1_snapshot import load_snapshot
from tests.services.test_telemetry_compute import _import_src_viz
from tests.time_delta_reference import (
    NOR,
    RUS,
    SECTOR_FRACTIONS,
    SESSION_KEY,
    assert_matches_fastf1,
)


@pytest.fixture(scope="module")
def snapshot() -> dict:
    return load_snapshot()


@pytest.fixture(scope="module")
def laps_df(snapshot: dict) -> pd.DataFrame:
    with replay_openf1(snapshot):
        return OpenF1Client(mode="historical").get_laps(SESSION_KEY)


@pytest.fixture(scope="module")
def rus_nor(snapshot: dict, laps_df: pd.DataFrame) -> list[compare_service._LapInputs]:
    """Both drivers' fastest laps as the compare service fetches them from OpenF1."""
    client = OpenF1Client(mode="historical")
    with replay_openf1(snapshot):
        laps = [
            compare_service._fetch_fastest_lap_from_openf1(
                client=client, session_key=SESSION_KEY, driver_number=car, laps_df=laps_df,
            )
            for car in (RUS, NOR)
        ]
    assert all(lap is not None for lap in laps)
    return laps


def _gap(laps: list[compare_service._LapInputs], sector_fractions) -> tuple[np.ndarray, list[dict]]:
    """NOR's gap to RUS on the N_POINTS grid, and the processed laps."""
    rus, nor = tc.process_laps(
        [lap.process_kwargs() for lap in laps], sector_fractions=sector_fractions
    )
    assert rus is not None and nor is not None
    return nor["cumtime"] - rus["cumtime"], [rus, nor]


def test_fetches_the_regression_laps(rus_nor: list[compare_service._LapInputs]) -> None:
    rus, nor = rus_nor
    assert (rus.lap_number, rus.lap_duration) == (21, 78.518)
    assert (nor.lap_number, nor.lap_duration) == (25, 79.475)
    assert rus.sector_times == (27.498, 17.284, 33.736)
    assert nor.sector_times == (27.754, 17.568, 34.153)
    # RUS's next lap starts 0.079 s later than its date_start plus 78.518 s say,
    # which is no earlier estimate, so its date_start stands. NOR's next lap
    # starts 0.009 s earlier, so NOR's lap started 0.009 s before its date_start.
    assert rus.lap_start == pd.Timestamp("2026-03-07T06:17:43.028Z")
    assert nor.lap_start == pd.Timestamp("2026-03-07T06:18:39.360Z")


@pytest.mark.parametrize(
    "sector_fractions", [SECTOR_FRACTIONS, None], ids=["sector_anchored", "unanchored"]
)
def test_time_delta_matches_fastf1(
    rus_nor: list[compare_service._LapInputs], sector_fractions
) -> None:
    """Peak within 0.1 s of FastF1's, no spikes. Unanchored covers cached laps
    whose sector times aren't stored yet."""
    gap, laps = _gap(rus_nor, sector_fractions)
    assert [lap["sector_anchored"] for lap in laps] == [sector_fractions is not None] * 2
    assert_matches_fastf1(gap)


def test_anchored_gap_matches_official_sector_times(
    rus_nor: list[compare_service._LapInputs],
) -> None:
    """Anchored, each lap reaches the S1 and S2 lines at its official sector
    times, so the gap there is the official one (0.256 s and 0.540 s)."""
    gap, (rus, nor) = _gap(rus_nor, SECTOR_FRACTIONS)
    grid = np.linspace(0.0, 1.0, tc.N_POINTS)
    for lap, inputs in ((rus, rus_nor[0]), (nor, rus_nor[1])):
        s1, s2, _ = inputs.sector_times
        np.testing.assert_allclose(
            np.interp(SECTOR_FRACTIONS, grid, lap["cumtime"]), [s1, s1 + s2], atol=0.002
        )
    np.testing.assert_allclose(np.interp(SECTOR_FRACTIONS, grid, gap), [0.256, 0.540], atol=0.002)
    assert tc.compute_sector_times(rus["cumtime"], list(SECTOR_FRACTIONS)) == pytest.approx(
        rus_nor[0].sector_times, abs=0.002
    )


def test_streamlit_time_delta_matches_backend(
    snapshot: dict, laps_df: pd.DataFrame, rus_nor: list[compare_service._LapInputs]
) -> None:
    """The legacy Streamlit chart (src/viz) aligns the pair the same way."""
    viz = _import_src_viz()
    with replay_openf1(snapshot):
        data_a, data_b = viz._fetch_fastest_lap_pair_openf1(
            SESSION_KEY, RUS, NOR, laps_df, sector_fractions=list(SECTOR_FRACTIONS)
        )
    assert data_a is not None and data_b is not None
    gap_viz = data_b["cumtime"] - data_a["cumtime"]
    grid_viz = np.linspace(0.0, 1.0, len(gap_viz))
    gap, _ = _gap(rus_nor, SECTOR_FRACTIONS)
    grid = np.linspace(0.0, 1.0, len(gap))
    np.testing.assert_allclose(gap_viz, np.interp(grid_viz, grid, gap), atol=0.01)
    assert_matches_fastf1(gap_viz)
