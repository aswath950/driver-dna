"""Unit tests for ``src/lap_alignment.py``, the lap alignment shared by the
backend (``telemetry_compute``) and the legacy Streamlit charts (``src/viz``)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import app  # noqa: F401  — puts the shared src/ library on sys.path
from src.lap_alignment import lap_positions, refine_lap_start, resample_lap, resample_laps

T0 = pd.Timestamp("2026-03-07T06:00:00Z")


def _laps(starts_s: list[float], durations: list[float], numbers: list[int] | None = None) -> pd.DataFrame:
    return pd.DataFrame({
        "lap_number": numbers or list(range(1, len(starts_s) + 1)),
        "date_start": [T0 + pd.Timedelta(seconds=s) for s in starts_s],
        "lap_duration": durations,
    })


def _car(times_s: np.ndarray, speed_kmh: np.ndarray, start: pd.Timestamp = T0) -> pd.DataFrame:
    return pd.DataFrame({
        "date": [start + pd.Timedelta(seconds=float(t)) for t in times_s],
        "speed": speed_kmh,
        "throttle": np.linspace(0.0, 100.0, len(times_s)),
    })


# ---------------------------------------------------------------------------
# refine_lap_start
# ---------------------------------------------------------------------------

# True line crossings at 0, 80, 160.5 and 241 s; OpenF1's date_start trails
# each by a different latency.
_DURATIONS = [80.0, 80.5, 80.5, 81.0]
_TRUE_STARTS = [0.0, 80.0, 160.5, 241.0]


def _reported(latencies: list[float]) -> list[float]:
    return [t + lat for t, lat in zip(_TRUE_STARTS, latencies)]


def test_refine_lap_start_takes_earliest_back_to_back_estimate() -> None:
    laps = _laps(_reported([0.20, 0.15, 0.03, 0.10]), _DURATIONS)
    # Lap 3's date_start minus lap 2's duration is the earliest estimate.
    assert refine_lap_start(laps, 2) == T0 + pd.Timedelta(seconds=80.03)
    # Estimates chain over several laps, backwards and forwards.
    assert refine_lap_start(laps, 1) == T0 + pd.Timedelta(seconds=0.03)
    assert refine_lap_start(laps, 4) == T0 + pd.Timedelta(seconds=241.03)


def test_refine_lap_start_keeps_date_start_when_it_is_earliest() -> None:
    laps = _laps(_reported([0.20, 0.01, 0.03, 0.10]), _DURATIONS)
    assert refine_lap_start(laps, 2) == T0 + pd.Timedelta(seconds=80.01)


def test_refine_lap_start_does_not_link_across_a_pit_stop() -> None:
    starts = _reported([0.20, 0.15, 0.03, 0.10])
    starts[2] += 25.0  # lap 3 starts after a stop, not when lap 2 ended
    laps = _laps(starts, _DURATIONS)
    assert refine_lap_start(laps, 2) == T0 + pd.Timedelta(seconds=80.15)


@pytest.mark.parametrize("gap", ["missing_lap", "untimed_lap", "no_date_start"])
def test_refine_lap_start_chain_breaks(gap: str) -> None:
    starts = _reported([0.20, 0.15, 0.03, 0.10])
    durations = list(_DURATIONS)
    numbers = [1, 2, 3, 4]
    laps = _laps(starts, durations, numbers)
    if gap == "missing_lap":
        laps = laps[laps["lap_number"] != 3]
    elif gap == "untimed_lap":
        laps.loc[laps["lap_number"] == 2, "lap_duration"] = np.nan
    else:
        laps.loc[laps["lap_number"] == 3, "date_start"] = pd.NaT
    # Lap 3 can no longer vouch for lap 2, but lap 1 still can: 0.20 + 80.
    assert refine_lap_start(laps, 2) == T0 + pd.Timedelta(seconds=80.15)


def test_refine_lap_start_unknown_lap() -> None:
    laps = _laps(_reported([0.2, 0.1, 0.0, 0.0]), _DURATIONS)
    assert refine_lap_start(laps, 9) is None
    laps.loc[laps["lap_number"] == 2, "date_start"] = pd.NaT
    assert refine_lap_start(laps, 2) is None
    assert refine_lap_start(laps.iloc[0:0], 1) is None


def test_refine_lap_start_reads_strings_and_naive_times_as_utc() -> None:
    laps = _laps(_reported([0.20, 0.15, 0.03, 0.10]), _DURATIONS)
    laps["date_start"] = [ts.tz_localize(None).isoformat() for ts in laps["date_start"]]
    assert refine_lap_start(laps, 2) == T0 + pd.Timedelta(seconds=80.03)


# ---------------------------------------------------------------------------
# lap_positions / resample_lap
# ---------------------------------------------------------------------------

_L = 30.0


def _accelerating(times_s: np.ndarray) -> np.ndarray:
    """v = 50 + 2 t m/s, in km/h. Linear, so the trapezoid rule is exact."""
    return (50.0 + 2.0 * times_s) * 3.6


def _distance(t: np.ndarray | float) -> np.ndarray:
    return 50.0 * np.asarray(t) + np.asarray(t) ** 2


def test_lap_edges_interpolate_speed_on_the_line() -> None:
    """Samples straddle both lines: each sample lands exactly where it is."""
    times = np.arange(-0.15, _L + 0.4, 0.27)
    pos = lap_positions(_car(times, _accelerating(times))["date"], _accelerating(times),
                        lap_duration=_L, lap_start=T0)
    assert pos is not None and not pos.sector_anchored
    on_lap = (times >= 0) & (times <= _L)
    np.testing.assert_allclose(pos.sample_frac[on_lap], _distance(times[on_lap]) / _distance(_L), atol=1e-12)
    assert np.isnan(pos.sample_frac[~on_lap]).all()
    assert (pos.knot_time[0], pos.knot_time[-1]) == (0.0, _L)


def test_lap_edges_hold_speed_without_a_sample_beyond_the_line() -> None:
    times = np.arange(0.1, _L - 0.05, 0.25)  # nothing before or after the lap
    speed = np.full(len(times), 180.0)
    speed[0], speed[-1] = 100.0, 300.0
    pos = lap_positions(_car(times, speed)["date"], speed, lap_duration=_L, lap_start=T0)
    assert pos is not None
    # Held: the first 0.1 s at 100 km/h, the last stretch at 300 km/h.
    first_m = 0.1 * 100 / 3.6
    total_m = first_m + np.trapezoid(speed / 3.6, times) + (_L - times[-1]) * 300 / 3.6
    assert pos.sample_frac[0] == pytest.approx(first_m / total_m, abs=1e-12)


def test_phase_shifted_samples_of_one_lap_line_up() -> None:
    """The old bug: two laps driven identically but sampled at different
    moments (as OpenF1's ~3.7 Hz car_data is) showed a gap spike at slow
    corners, because each lap's time ran from its own first sample: 0.31 s at
    this hairpin. Timed from the line, the gap stays within ~2 ms."""
    L = 80.0

    def speed_kmh(t: np.ndarray) -> np.ndarray:  # ~300 km/h, a ~70 km/h hairpin at 40 s
        return 300.0 - 230.0 * np.exp(-(((t - 40.0) / 2.5) ** 2))

    out = []
    for offset in (0.02, 0.25):
        times = np.arange(offset, L + 0.5, 0.27)
        car = _car(times, speed_kmh(times))
        out.append(resample_lap(car, n_points=400, channels=("speed",), lap_duration=L, lap_start=T0))
    gap = out[1]["cumtime"] - out[0]["cumtime"]
    assert np.abs(gap).max() < 0.02


def test_resample_lap_cumtime_and_channels() -> None:
    times = np.arange(-0.15, _L + 0.4, 0.27)
    car = _car(times, _accelerating(times))
    out = resample_lap(car, n_points=101, channels=("speed", "throttle", "rpm"),
                       lap_duration=_L, lap_start=T0)
    assert out is not None
    grid = np.linspace(0.0, 1.0, 101)
    expected_t = (-50.0 + np.sqrt(2500.0 + 4.0 * grid * _distance(_L))) / 2.0
    # Exact at the samples, linear in between.
    np.testing.assert_allclose(out["cumtime"], expected_t, atol=5e-4)
    assert (out["cumtime"][0], out["cumtime"][-1]) == (0.0, _L)
    assert np.isnan(out["rpm"]).all()  # missing column
    assert out["speed"].shape == out["throttle"].shape == (101,)


def test_resample_lap_without_lap_start_times_from_first_sample() -> None:
    times = np.arange(0.0, _L + 0.4, 0.27)
    car = _car(times, _accelerating(times))
    with_start = resample_lap(car, n_points=50, channels=(), lap_duration=_L, lap_start=T0)
    without = resample_lap(car, n_points=50, channels=(), lap_duration=_L)
    np.testing.assert_allclose(without["cumtime"], with_start["cumtime"], atol=1e-12)


@pytest.mark.parametrize("case", ["one_sample", "no_speed", "bad_duration", "empty"])
def test_resample_lap_none_without_usable_telemetry(case: str) -> None:
    times = np.arange(0.1, _L, 0.27)
    car = _car(times, _accelerating(times))
    duration = _L
    if case == "one_sample":
        car = car.iloc[:1]
    elif case == "no_speed":
        car["speed"] = np.nan
    elif case == "bad_duration":
        duration = float("nan")
    else:
        car = car.iloc[0:0]
    assert resample_lap(car, n_points=50, channels=("speed",), lap_duration=duration, lap_start=T0) is None


# ---------------------------------------------------------------------------
# Sector anchoring
# ---------------------------------------------------------------------------

# Sector crossings at 10 s and 21 s of the 30 s accelerating lap fall at these
# fractions of its distance.
_SECTORS = (10.0, 11.0, 9.0)
_NATURAL = (float(_distance(10.0) / _distance(_L)), float(_distance(21.0) / _distance(_L)))


def _anchored_positions(sector_times, sector_fractions):
    times = np.arange(-0.15, _L + 0.4, 0.27)
    return lap_positions(_car(times, _accelerating(times))["date"], _accelerating(times),
                         lap_duration=_L, lap_start=T0,
                         sector_times=sector_times, sector_fractions=sector_fractions)


def test_sector_anchoring_pins_crossings_to_the_sector_lines() -> None:
    lines = (_NATURAL[0] + 0.01, _NATURAL[1] - 0.01)
    pos = _anchored_positions(_SECTORS, lines)
    assert pos is not None and pos.sector_anchored
    np.testing.assert_allclose(np.interp([10.0, 21.0], pos.knot_time, pos.knot_frac), lines, atol=1e-12)
    assert (pos.knot_frac[0], pos.knot_frac[-1]) == (0.0, 1.0)
    assert (np.diff(pos.knot_frac) >= 0).all()

    out = resample_lap(_car(np.arange(-0.15, _L + 0.4, 0.27), _accelerating(np.arange(-0.15, _L + 0.4, 0.27))),
                       n_points=400, channels=(), lap_duration=_L, lap_start=T0,
                       sector_times=_SECTORS, sector_fractions=lines)
    grid = np.linspace(0.0, 1.0, 400)
    np.testing.assert_allclose(np.interp(lines, grid, out["cumtime"]), [10.0, 21.0], atol=0.01)


def test_sector_anchoring_is_a_no_op_on_the_natural_fractions() -> None:
    plain = _anchored_positions(None, None)
    pos = _anchored_positions(_SECTORS, _NATURAL)
    assert pos.sector_anchored
    np.testing.assert_allclose(np.interp(plain.knot_time, pos.knot_time, pos.knot_frac),
                               plain.knot_frac, atol=1e-12)


@pytest.mark.parametrize(
    ("sector_times", "sector_fractions"),
    [
        (None, _NATURAL),
        (_SECTORS, None),
        ((10.0, 11.0, 9.02), _NATURAL),  # 0.02 s short of the lap time
        ((10.0, 11.0, float("nan")), _NATURAL),
        ((0.0, 21.0, 9.0), _NATURAL),
        ((10.0, 20.0), _NATURAL),
        (_SECTORS, (0.6, 0.3)),  # out of order
        (_SECTORS, (0.0, 0.5)),
        (_SECTORS, (_NATURAL[0] * 1.15, _NATURAL[1])),  # stretches S1 by 15%
    ],
    ids=["no_sector_times", "no_fractions", "sum_mismatch", "nan_sector", "zero_sector",
         "two_sectors", "unordered_fractions", "fraction_at_start", "over_stretched"],
)
def test_sector_anchoring_skipped(sector_times, sector_fractions) -> None:
    pos = _anchored_positions(sector_times, sector_fractions)
    assert pos is not None and not pos.sector_anchored
    plain = _anchored_positions(None, None)
    np.testing.assert_allclose(np.interp(plain.knot_time, pos.knot_time, pos.knot_frac),
                               plain.knot_frac, atol=1e-12)


def test_resample_laps_anchors_all_or_none() -> None:
    times = np.arange(-0.15, _L + 0.4, 0.27)
    lap = {"car": _car(times, _accelerating(times)), "lap_duration": _L, "lap_start": T0}
    lines = (_NATURAL[0] + 0.01, _NATURAL[1] - 0.01)

    def run(*laps):
        return resample_laps(list(laps), n_points=50, channels=(), sector_fractions=lines)

    both = run({**lap, "sector_times": _SECTORS}, {**lap, "sector_times": _SECTORS})
    assert [r["sector_anchored"] for r in both] == [True, True]
    mixed = run({**lap, "sector_times": _SECTORS}, lap)
    assert [r["sector_anchored"] for r in mixed] == [False, False]
    np.testing.assert_allclose(mixed[0]["cumtime"], mixed[1]["cumtime"], atol=1e-12)
    # A lap without telemetry doesn't count either way.
    no_data = {**lap, "car": lap["car"].iloc[0:0], "sector_times": None}
    with_missing = run({**lap, "sector_times": _SECTORS}, no_data)
    assert with_missing[0]["sector_anchored"] and with_missing[1] is None
