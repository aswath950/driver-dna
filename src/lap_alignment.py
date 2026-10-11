"""Place a lap's car_data samples along the lap, so two laps can be compared
at the same point on track (the Lap Time Delta and every per-distance trace).

OpenF1 gives speed at ~3.7 Hz, with gaps of up to ~1.2 s, and no position that
is reliable enough to use, so each sample's place on the lap is integrated from
speed. Three things decide whether two laps line up:

* Lap edges. Time and distance run from the timing line, with a sample
  interpolated on the line at both ends. Starting at the first sample inside the
  lap window and stretching time to the official lap time instead shifts each
  lap by up to ~40 m, differently per lap. Slow corners turn that into fake gap
  spikes of up to ~0.7 s (+1.76 s instead of +1.08 s for RUS vs NOR, AUS 2026 Q).
* Integration. The trapezoid rule. A one-sided sum gains or loses up to ~10 m
  through every heavy braking zone with a sample gap.
* Sector anchoring. With official sector times, the distance covered when each
  sector time has elapsed is pinned to that sector line's fraction of the lap,
  so integration drift resets at every sector instead of building up over the
  lap. Two laps are only comparable when both are anchored or neither is
  (:func:`resample_laps`).

Pure NumPy/pandas, no I/O. Shared by the backend
(``app.services.telemetry_compute``) and the legacy Streamlit charts
(``src/viz.py``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Consecutive laps run back to back when the next lap starts within this of the
# previous lap's start plus its official duration. OpenF1's start times trail
# the line by up to ~0.25 s (more in races), while pit stops and garage visits
# leave gaps of many seconds, so this keeps the first and breaks the second.
_MAX_LINK_GAP_S = 0.5

# Official sector times must add up to the lap time (OpenF1 rounds to the ms).
_SECTOR_SUM_TOLERANCE_S = 0.01

# Anchoring may stretch or shrink a sector's integrated length by at most this
# factor (real laps stay within ~5%). Beyond it the sector fractions don't
# describe this lap (wrong circuit data or broken telemetry), so it is skipped.
_MAX_SECTOR_STRETCH = 1.1


def refine_lap_start(laps: pd.DataFrame, lap_number: int) -> pd.Timestamp | None:
    """Best estimate of when ``lap_number`` started, from one driver's laps.

    OpenF1's ``date_start`` trails the real line crossing by a different amount
    every lap: 0-0.24 s in AUS 2026 qualifying (median 0.08 s) when compared with
    FastF1. Lap durations are exact, so every back-to-back neighbour gives
    another estimate of the same crossing: its ``date_start`` minus (or plus)
    the official durations in between. An estimate can only be late, never
    early, so the earliest is the closest. FastF1 syncs its lap times the same
    way. That cut the median error to 2 ms for the same laps.

    ``laps`` holds one driver's laps with ``lap_number``, ``date_start`` and
    ``lap_duration`` (seconds); naive timestamps are read as UTC. Returns the
    lap's own ``date_start`` when no neighbour links up, and None when the lap
    is missing or has no ``date_start``.
    """
    if laps.empty or not {"lap_number", "date_start", "lap_duration"} <= set(laps.columns):
        return None
    df = laps[["lap_number", "date_start", "lap_duration"]].copy()
    df["lap_number"] = pd.to_numeric(df["lap_number"], errors="coerce")
    df = (
        df.dropna(subset=["lap_number"])
        .drop_duplicates("lap_number")
        .sort_values("lap_number")
        .reset_index(drop=True)
    )
    nums = df["lap_number"].to_numpy(dtype=float)
    starts = pd.to_datetime(df["date_start"], utc=True, errors="coerce")
    durations = pd.to_numeric(df["lap_duration"], errors="coerce").to_numpy(dtype=float)

    hits = np.flatnonzero(nums == lap_number)
    if len(hits) == 0 or pd.isna(starts.iloc[hits[0]]):
        return None
    i = int(hits[0])
    own_start = starts.iloc[i]
    # Every start in seconds relative to this lap's own date_start (NaN if unknown).
    rel = (starts - own_start).dt.total_seconds().to_numpy(dtype=float)

    def back_to_back(j: int) -> bool:
        """Lap j runs straight into lap j + 1."""
        return bool(
            nums[j + 1] == nums[j] + 1
            and np.isfinite(durations[j])
            and np.isfinite(rel[j])
            and np.isfinite(rel[j + 1])
            and abs(rel[j + 1] - rel[j] - durations[j]) <= _MAX_LINK_GAP_S
        )

    best = 0.0
    elapsed, j = 0.0, i
    while j + 1 < len(nums) and back_to_back(j):  # later laps, minus the laps in between
        elapsed += durations[j]
        best = min(best, rel[j + 1] - elapsed)
        j += 1
    elapsed, j = 0.0, i
    while j > 0 and back_to_back(j - 1):  # earlier laps, plus the laps in between
        elapsed += durations[j - 1]
        best = min(best, rel[j - 1] + elapsed)
        j -= 1
    # Rounded to the microsecond: the inputs are whole milliseconds, so this only
    # drops float noise.
    return own_start + pd.Timedelta(seconds=max(best, -_MAX_LINK_GAP_S)).round("us")


@dataclass(frozen=True)
class LapPositions:
    """Where a lap's samples sit along the lap (0 = start line, 1 = finish line)."""

    sample_frac: np.ndarray  # per input sample; NaN outside the lap or without a timestamp
    knot_frac: np.ndarray  # integration knots, start line to finish line (non-decreasing)
    knot_time: np.ndarray  # seconds since the start line at each knot (0 ... lap_duration)
    sector_anchored: bool


def lap_positions(
    dates: pd.Series,
    speed_kmh: Sequence[float] | np.ndarray | pd.Series,
    *,
    lap_duration: float,
    lap_start: pd.Timestamp | None = None,
    sector_times: Sequence[float] | None = None,
    sector_fractions: Sequence[float] | None = None,
) -> LapPositions | None:
    """Integrate one lap's speed samples into positions along the lap.

    ``dates`` are the sample timestamps (naive ones are read as UTC) and
    ``lap_start`` is when the lap crossed the line (see
    :func:`refine_lap_start`). Without ``lap_start`` the first sample stands in
    for it. Samples before the line or after ``lap_start + lap_duration`` (the
    fetch buffer) are only used to interpolate the speed on the line itself.

    ``sector_times`` (S1, S2, S3 seconds) and ``sector_fractions`` (where the S1
    and S2 lines sit, as fractions of the lap) switch on sector anchoring.
    ``sector_anchored`` reports whether it was applied; it is skipped when
    either is missing or inconsistent with the lap.

    Returns None when fewer than two samples with a speed fall inside the lap.
    """
    if not np.isfinite(lap_duration) or lap_duration <= 0:
        return None
    when = pd.to_datetime(pd.Series(dates).reset_index(drop=True), utc=True, errors="coerce")
    speed = pd.to_numeric(pd.Series(speed_kmh).reset_index(drop=True), errors="coerce").to_numpy(
        dtype=float
    ) / 3.6
    if lap_start is not None and not pd.isna(lap_start):
        origin = pd.Timestamp(lap_start)
        origin = origin.tz_localize("UTC") if origin.tzinfo is None else origin.tz_convert("UTC")
    elif when.notna().any():
        origin = when.min()
    else:
        return None
    tau = (when - origin).dt.total_seconds().to_numpy(dtype=float)
    lap_end = float(lap_duration)

    usable = np.isfinite(tau) & np.isfinite(speed)
    t_ok, v_ok = tau[usable], speed[usable]
    order = np.argsort(t_ok, kind="stable")
    t_ok, v_ok = t_ok[order], v_ok[order]

    inside = (t_ok > 0.0) & (t_ok < lap_end)
    t_in, first = np.unique(t_ok[inside], return_index=True)
    v_in = v_ok[inside][first]
    if len(t_in) < 2:
        return None

    # Speed exactly on the line at both ends: interpolated when a sample exists
    # on the far side of it, otherwise held from the nearest sample. (Fetch
    # windows start at date_start, so the start is usually held: the line sits
    # on the main straight, where speed barely changes.)
    before, after = t_ok <= 0.0, t_ok >= lap_end
    v_start = (
        np.interp(0.0, [t_ok[before][-1], t_in[0]], [v_ok[before][-1], v_in[0]])
        if before.any() else v_in[0]
    )
    v_end = (
        np.interp(lap_end, [t_in[-1], t_ok[after][0]], [v_in[-1], v_ok[after][0]])
        if after.any() else v_in[-1]
    )
    knot_t = np.concatenate([[0.0], t_in, [lap_end]])
    knot_v = np.concatenate([[v_start], v_in, [v_end]])
    crossings = _sector_crossings(sector_times, lap_end)
    if crossings is not None:
        # Knots on the sector lines (speed interpolated, which leaves the
        # trapezoid integral unchanged) so anchoring pins them exactly.
        new = ~np.isin(crossings, knot_t)
        knot_v = np.concatenate([knot_v, np.interp(crossings[new], knot_t, knot_v)])
        knot_t = np.concatenate([knot_t, crossings[new]])
        order = np.argsort(knot_t, kind="stable")
        knot_t, knot_v = knot_t[order], knot_v[order]

    dist = np.concatenate([[0.0], np.cumsum(0.5 * (knot_v[1:] + knot_v[:-1]) * np.diff(knot_t))])
    if not dist[-1] > 0:
        return None
    knot_frac = None
    if crossings is not None:
        knot_frac = _anchor_to_sectors(knot_t, dist, crossings, sector_fractions)
    anchored = knot_frac is not None
    if knot_frac is None:
        knot_frac = dist / dist[-1]

    sample_frac = np.full(len(tau), np.nan)
    on_lap = np.isfinite(tau) & (tau >= 0.0) & (tau <= lap_end)
    sample_frac[on_lap] = np.interp(tau[on_lap], knot_t, knot_frac)
    return LapPositions(sample_frac, knot_frac, knot_t, anchored)


def _sector_crossings(sector_times: Sequence[float] | None, lap_duration: float) -> np.ndarray | None:
    """Seconds into the lap at which the car crossed the S1 and S2 lines, or
    None when the official sector times are missing or don't add up to the lap."""
    if sector_times is None:
        return None
    try:
        secs = np.asarray(sector_times, dtype=float)
    except (TypeError, ValueError):
        return None
    if secs.shape != (3,) or not np.isfinite(secs).all() or (secs <= 0).any():
        return None
    if abs(secs.sum() - lap_duration) > _SECTOR_SUM_TOLERANCE_S:
        return None
    return np.array([secs[0], secs[0] + secs[1]])


def _anchor_to_sectors(
    knot_t: np.ndarray,
    dist: np.ndarray,
    crossings: np.ndarray,
    sector_fractions: Sequence[float] | None,
) -> np.ndarray | None:
    """Lap fraction per knot with the official sector crossings pinned to the
    sector lines (piecewise linear in distance), or None if not applicable."""
    if sector_fractions is None:
        return None
    try:
        lines = np.asarray(sector_fractions, dtype=float)
    except (TypeError, ValueError):
        return None
    if lines.shape != (2,) or not np.isfinite(lines).all() or not 0 < lines[0] < lines[1] < 1:
        return None

    cross_d = np.interp(np.concatenate([[0.0], crossings, [knot_t[-1]]]), knot_t, dist)
    target = np.array([0.0, lines[0], lines[1], 1.0])
    natural = np.diff(cross_d) / cross_d[-1]
    if (natural <= 0).any():
        return None
    stretch = np.diff(target) / natural
    if (stretch > _MAX_SECTOR_STRETCH).any() or (stretch < 1 / _MAX_SECTOR_STRETCH).any():
        return None
    return np.interp(dist, cross_d, target)


def resample_lap(
    car: pd.DataFrame,
    *,
    n_points: int,
    channels: Sequence[str],
    lap_duration: float,
    lap_start: pd.Timestamp | None = None,
    sector_times: Sequence[float] | None = None,
    sector_fractions: Sequence[float] | None = None,
) -> dict | None:
    """Resample one lap's car_data onto ``n_points`` evenly spaced lap fractions.

    Returns every column in ``channels`` (all-NaN when the column is missing),
    ``"cumtime"`` (seconds since the start line at each point: exactly 0 at the
    first point and ``lap_duration`` at the last) and ``"sector_anchored"``.
    The remaining arguments are as for :func:`lap_positions`. None when the lap
    has no usable telemetry.
    """
    if car.empty or "date" not in car.columns or "speed" not in car.columns:
        return None
    pos = lap_positions(
        car["date"], car["speed"],
        lap_duration=lap_duration, lap_start=lap_start,
        sector_times=sector_times, sector_fractions=sector_fractions,
    )
    if pos is None:
        return None

    grid = np.linspace(0.0, 1.0, n_points)
    on_lap = np.isfinite(pos.sample_frac)
    frac = pos.sample_frac[on_lap]
    # Zero-speed stretches give repeated fractions; keep the first time at each
    # so np.interp gets an increasing xp and cumtime cannot spike backwards.
    knot_frac, first = np.unique(pos.knot_frac, return_index=True)
    out: dict = {"cumtime": np.interp(grid, knot_frac, pos.knot_time[first])}
    for col in channels:
        if col not in car.columns:
            out[col] = np.full(n_points, np.nan)
            continue
        # pd.to_numeric first: a column OpenF1 omitted is backfilled with pd.NA,
        # which .to_numpy(dtype=float) can't convert; NaN propagates instead.
        values = pd.to_numeric(car[col], errors="coerce").to_numpy(dtype=float)[on_lap]
        order = np.argsort(frac, kind="stable")
        out[col] = np.interp(grid, frac[order], values[order])
    out["sector_anchored"] = pos.sector_anchored
    return out


def resample_laps(
    laps: Sequence[Mapping],
    *,
    n_points: int,
    channels: Sequence[str],
    sector_fractions: Sequence[float] | None = None,
) -> list[dict | None]:
    """:func:`resample_lap` for laps that will be compared with each other.

    Each item holds that lap's ``car``, ``lap_duration`` and optionally
    ``lap_start`` and ``sector_times``. Anchoring puts a lap on the circuit's
    sector fractions, while an unanchored lap stays on its own integrated
    distance; the two scales differ by ~10 m at Albert Park, enough for a
    0.3 s phantom gap at a slow corner. So either every lap is anchored or none
    is.
    """
    def run(fractions: Sequence[float] | None) -> list[dict | None]:
        return [
            resample_lap(
                lap["car"],
                n_points=n_points,
                channels=channels,
                lap_duration=lap["lap_duration"],
                lap_start=lap.get("lap_start"),
                sector_times=lap.get("sector_times"),
                sector_fractions=fractions,
            )
            for lap in laps
        ]

    out = run(sector_fractions)
    anchored = [r["sector_anchored"] for r in out if r is not None]
    if any(anchored) and not all(anchored):
        out = run(None)
    return out
