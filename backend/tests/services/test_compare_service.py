"""Unit tests for compare_service session-key resolution and laps fetching.

``_resolve_session_key`` must return the stored key WITHOUT a live OpenF1 call,
so a fully-cached compare never depends on upstream availability. The stale-key
diagnosis is deferred to ``_fetch_laps_or_raise`` (the cache-miss path), which
must distinguish a genuinely-stale key from a transient upstream failure rather
than blaming the key for both.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from app.core.errors import NotFoundError, UpstreamError
from app.services import compare_service


def _fake_db(session_row: object | None) -> MagicMock:
    db = MagicMock()
    db.get = AsyncMock(return_value=session_row)
    return db


# ---------------------------------------------------------------------------
# _resolve_session_key — no live OpenF1 call
# ---------------------------------------------------------------------------


async def test_resolve_returns_key_without_openf1_call() -> None:
    db = _fake_db(SimpleNamespace(openf1_session_key=9472))
    with patch.object(compare_service, "OpenF1Client") as client_cls:
        key = await compare_service._resolve_session_key(db, session_id=46)
    assert key == 9472
    # Resolution must never touch OpenF1 — cached requests depend on this.
    client_cls.assert_not_called()


async def test_resolve_missing_session_raises_not_found() -> None:
    db = _fake_db(None)
    with pytest.raises(NotFoundError):
        await compare_service._resolve_session_key(db, session_id=46)


async def test_resolve_missing_key_raises_upstream_error() -> None:
    db = _fake_db(SimpleNamespace(openf1_session_key=None))
    with patch.object(compare_service, "OpenF1Client") as client_cls:
        with pytest.raises(UpstreamError, match="no openf1_session_key"):
            await compare_service._resolve_session_key(db, session_id=46)
        client_cls.assert_not_called()


# ---------------------------------------------------------------------------
# _fetch_laps_or_raise — stale vs transient disambiguation on a cache miss
# ---------------------------------------------------------------------------


def _client_with(laps: pd.DataFrame, status: str = "exists") -> MagicMock:
    client = MagicMock()
    client.get_laps.return_value = laps
    client.session_status.return_value = status
    return client


def test_laps_returns_df_without_status_check() -> None:
    laps = pd.DataFrame({"driver_number": [1], "lap_number": [1]})
    client = _client_with(laps)
    out = compare_service._fetch_laps_or_raise(
        client, session_key=960, session_id=46
    )
    assert out is laps
    # A valid laps response must not trigger a redundant /sessions call.
    client.session_status.assert_not_called()


def test_empty_laps_stale_key_raises_stale_error() -> None:
    client = _client_with(pd.DataFrame(), status="not_found")
    with pytest.raises(UpstreamError, match="stale key"):
        compare_service._fetch_laps_or_raise(client, session_key=960, session_id=46)


def test_empty_laps_transient_failure_is_not_blamed_on_key() -> None:
    client = _client_with(pd.DataFrame(), status="unknown")
    with pytest.raises(UpstreamError, match="transient") as exc:
        compare_service._fetch_laps_or_raise(client, session_key=960, session_id=46)
    # Crucially, a transient failure must NOT be reported as a stale key.
    assert "stale key" not in str(exc.value)


def test_empty_laps_valid_key_reports_no_laps() -> None:
    client = _client_with(pd.DataFrame(), status="exists")
    with pytest.raises(UpstreamError, match="no laps"):
        compare_service._fetch_laps_or_raise(client, session_key=960, session_id=46)


# ---------------------------------------------------------------------------
# Cache-hit traces must match the live path (DNA-5)
# ---------------------------------------------------------------------------

_LAP_START = datetime(2026, 3, 8, 5, 3, 0, tzinfo=UTC)
_LAP_DURATION = 10.0
_SECTORS = (3.0, 3.5, 3.5)


def _raw_with_buffer() -> pd.DataFrame:
    """~4 Hz car_data for [start, start + lap + 0.5 s], speed varying so that
    including the next-lap tail visibly changes distance and cumtime."""
    t = np.arange(0.0, _LAP_DURATION + 0.5 + 1e-9, 0.25)
    n = len(t)
    speed = 150.0 + 100.0 * np.sin(t / 2.0)
    speed[t > _LAP_DURATION] = 300.0  # next lap: flat out on the straight
    return pd.DataFrame({
        "date": pd.Series(
            [pd.Timestamp(_LAP_START) + pd.Timedelta(seconds=float(x)) for x in t]
        ),
        "speed": speed,
        "throttle": np.linspace(0, 100, n),
        "brake": np.zeros(n, dtype=int),
        "rpm": 8000.0 + 10 * t,
        "n_gear": np.full(n, 5),
        "drs": np.zeros(n, dtype=int),
    })


def _laps(date_start: datetime | None) -> pd.DataFrame:
    """One driver's laps, as OpenF1's /laps and ``_driver_laps_from_db`` give them."""
    return pd.DataFrame({
        "driver_number": [1, 1],
        "lap_number": [6, 7],
        "lap_duration": [12.0, _LAP_DURATION],
        "date_start": [None, date_start],
        "is_pit_out_lap": [True, False],
        "duration_sector_1": [4.0, _SECTORS[0]],
        "duration_sector_2": [4.0, _SECTORS[1]],
        "duration_sector_3": [4.0, _SECTORS[2]],
    })


def _live_inputs() -> compare_service._LapInputs:
    client = MagicMock()
    client.get_car_data.return_value = _raw_with_buffer()
    inputs = compare_service._fetch_fastest_lap_from_openf1(
        client=client, session_key=1, driver_number=1, laps_df=_laps(_LAP_START),
    )
    assert inputs is not None
    window = client.get_car_data.call_args.kwargs
    assert (window["date_gte"], window["date_lte"]) == (
        "2026-03-08T05:03:00+00:00", "2026-03-08T05:03:10.500000+00:00",
    )
    return inputs


def test_fetch_from_openf1_returns_lap_timing() -> None:
    inputs = _live_inputs()
    assert (inputs.lap_number, inputs.lap_duration) == (7, _LAP_DURATION)
    assert inputs.lap_start == pd.Timestamp(_LAP_START)
    assert inputs.sector_times == _SECTORS


@pytest.mark.parametrize(
    "date_start",
    [_LAP_START, _LAP_START.replace(tzinfo=None), None],
    ids=["date_start", "naive_date_start_is_utc", "date_start_null"],
)
async def test_cache_hit_matches_live_fetch(date_start: datetime | None) -> None:
    """Served from car_telemetry, a lap is processed exactly as when fetched
    live. Without a stored date_start the first sample stands in for the
    lap start; here it is on the line, so even that matches."""
    from app.services import telemetry_compute as tc

    live = tc.process_car_data(**_live_inputs().process_kwargs())
    assert live is not None

    raw = _raw_with_buffer()
    cached = SimpleNamespace(samples=tc.samples_to_jsonb(raw), lap_duration=_LAP_DURATION)
    db_laps = _laps(date_start).drop(columns="driver_number")
    with (
        patch.object(compare_service, "_driver_laps_from_db", AsyncMock(return_value=db_laps)),
        patch.object(compare_service.telemetry_repo, "get_lap", AsyncMock(return_value=cached)),
    ):
        hit = await compare_service._fetch_fastest_lap_data(
            MagicMock(), session_id=1, driver_id=1, client=MagicMock(),
            session_key=1, driver_number=1, laps_df=None,
        )

    assert hit is not None
    for key in ("speed", "throttle", "brake", "rpm", "n_gear", "drs", "cumtime"):
        np.testing.assert_allclose(hit[key], live[key], rtol=1e-9, atol=1e-9, err_msg=key)
    assert hit["lap_time"] == live["lap_time"]
    assert hit["lap_number"] == 7


async def test_driver_laps_from_db_uses_openf1_columns() -> None:
    rows = [
        SimpleNamespace(
            lap_number=3, lap_time_ms=88183, date_start=_LAP_START, is_pit_out=False,
            sector1_ms=28001, sector2_ms=30100, sector3_ms=30082,
        ),
        SimpleNamespace(  # hydrated before sector times were stored
            lap_number=4, lap_time_ms=89000, date_start=None, is_pit_out=None,
            sector1_ms=None, sector2_ms=None, sector3_ms=None,
        ),
    ]
    result = MagicMock()
    result.all.return_value = rows
    db = MagicMock()
    db.execute = AsyncMock(return_value=result)

    laps = await compare_service._driver_laps_from_db(db, 1, 1)

    assert laps["lap_number"].tolist() == [3, 4]
    assert laps["lap_duration"].tolist() == [88.183, 89.0]
    assert laps["is_pit_out_lap"].tolist() == [False, False]
    assert compare_service._pick_fastest(laps)["lap_number"] == 3
    assert compare_service._sector_times(laps.iloc[0]) == (28.001, 30.1, 30.082)
    assert compare_service._sector_times(laps.iloc[1]) is None
    assert compare_service._lap_start(laps, laps.iloc[0]) == pd.Timestamp(_LAP_START)


async def test_comparable_laps_anchor_all_or_none() -> None:
    """One cached lap without sector times: neither lap is anchored, so both
    stay on the same (integrated) distance scale."""
    from app.services import telemetry_compute as tc

    def inputs(sector_times: tuple[float, float, float] | None) -> compare_service._LapInputs:
        return compare_service._LapInputs(
            car=_raw_with_buffer(), lap_duration=_LAP_DURATION, lap_number=7,
            lap_start=pd.Timestamp(_LAP_START), sector_times=sector_times,
        )

    async def run(second: tuple[float, float, float] | None) -> list[dict]:
        fetched = AsyncMock(side_effect=[inputs(_SECTORS), inputs(second)])
        with (
            patch.object(compare_service, "OpenF1Client"),
            patch.object(compare_service, "_fetch_fastest_lap_inputs", fetched),
        ):
            return await compare_service._fetch_comparable_laps(
                MagicMock(), session_id=1, session_key=1, drivers=[(1, 1), (2, 2)],
                sector_fractions=[0.39, 0.83],
            )

    anchored = await run(_SECTORS)
    assert [lap["sector_anchored"] for lap in anchored] == [True, True]
    mixed = await run(None)
    assert [lap["sector_anchored"] for lap in mixed] == [False, False]
    unanchored = tc.process_car_data(**inputs(None).process_kwargs())
    np.testing.assert_allclose(mixed[0]["cumtime"], unanchored["cumtime"], atol=1e-12)


async def test_comparable_laps_raise_without_telemetry() -> None:
    fetched = AsyncMock(return_value=None)
    with (
        patch.object(compare_service, "OpenF1Client"),
        patch.object(compare_service, "_fetch_fastest_lap_inputs", fetched),
        patch.object(compare_service, "_fetch_laps_or_raise", return_value=pd.DataFrame()),
        pytest.raises(UpstreamError, match="no usable telemetry for driver_number=44"),
    ):
        await compare_service._fetch_comparable_laps(
            MagicMock(), session_id=1, session_key=1, drivers=[(1, 44), (2, 1)],
            sector_fractions=None,
        )
