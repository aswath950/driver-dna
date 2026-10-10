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


@pytest.mark.parametrize("date_start", [_LAP_START, None], ids=["date_start", "date_start_null"])
async def test_cache_hit_trace_matches_live_trace(date_start: datetime | None) -> None:
    from app.services import telemetry_compute as tc

    raw = _raw_with_buffer()
    live = tc.process_car_data(
        raw,
        lap_duration=_LAP_DURATION,
        lap_end=pd.Timestamp(_LAP_START) + pd.Timedelta(seconds=_LAP_DURATION),
        lap_number=7,
    )
    assert live is not None

    cached = SimpleNamespace(samples=tc.samples_to_jsonb(raw), lap_duration=_LAP_DURATION)
    db_lap = (7, _LAP_DURATION, date_start)
    with (
        patch.object(compare_service, "_fastest_lap_from_db", AsyncMock(return_value=db_lap)),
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


async def test_fastest_lap_from_db_returns_date_start() -> None:
    row = SimpleNamespace(lap_number=3, lap_time_ms=88183, date_start=_LAP_START)
    result = MagicMock()
    result.first.return_value = row
    db = MagicMock()
    db.execute = AsyncMock(return_value=result)
    assert await compare_service._fastest_lap_from_db(db, 1, 1) == (3, 88.183, _LAP_START)


def test_cached_lap_end_naive_date_start_is_treated_as_utc() -> None:
    raw = _raw_with_buffer()
    naive = _LAP_START.replace(tzinfo=None)
    end = compare_service._cached_lap_end(raw, _LAP_DURATION, naive)
    assert end == pd.Timestamp(_LAP_START) + pd.Timedelta(seconds=_LAP_DURATION)
