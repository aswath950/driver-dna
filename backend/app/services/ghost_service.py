"""Ghost lap replay payload — two time-aligned fastest laps plus track geometry.

Builds the ``GET /sessions/{id}/ghost-lap`` payload (see
``docs/tickets/ghost-lap-2026-10.md``, "API contract"). Every per-lap channel is
sampled on the shared 400-point lap-fraction grid of
:func:`telemetry_compute.process_car_data`; ``t`` is its ``cumtime`` rescaled to
the official lap time, so the replay inherits any alignment fix made to the
shared compare helpers.

The circuit outline is returned in a single normalised SVG space (y down,
``max(width, height) == 1000``) with corner and sector marks already placed, so
the frontend only has to fit it into a view box.
"""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import BadRequestError, UpstreamError
from app.db.models import Driver, Event, LapTime, Season, SessionDriver, Team
from app.db.models import Session as SessionRow
from app.services import telemetry_compute as tc
from app.services.compare_service import (
    _differentiate_colors,
    _fetch_fastest_lap_data,
    _fetch_laps_or_raise,
    _load_circuit,
    _resolve_driver,
    _resolve_session_key,
)
from app.services.ghost_moments import detect_moments
from src.openf1 import OpenF1Client

N_MINI_SECTORS = 25
TRACK_POINTS = 1000
TRACK_SIZE = 1000.0
TARGET_ASPECT = 1.9


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------


def _fill_nearest(values: Any) -> np.ndarray:
    """Replace non-finite samples with the nearest finite sample.

    An all-non-finite channel becomes zeros.
    """
    arr = np.asarray(values, dtype=float)
    finite = np.isfinite(arr)
    if finite.all():
        return arr
    if not finite.any():
        return np.zeros_like(arr)
    good = np.flatnonzero(finite)
    pos = np.searchsorted(good, np.arange(len(arr)))
    left = good[np.clip(pos - 1, 0, len(good) - 1)]
    right = good[np.clip(pos, 0, len(good) - 1)]
    idx = np.arange(len(arr))
    nearest = np.where(np.abs(idx - left) <= np.abs(right - idx), left, right)
    return arr[nearest]


def _clean_time(cumtime: Any, lap_time: float) -> np.ndarray:
    """``cumtime`` as a lap clock: ends at ``lap_time``, never decreases, starts at 0."""
    t = _fill_nearest(cumtime)
    if t[-1] > 0:
        t = t * (lap_time / t[-1])
    t = np.maximum.accumulate(t)
    t[0] = 0.0
    return t


def mini_sectors(t_a: Any, t_b: Any, n: int = N_MINI_SECTORS) -> list[dict]:
    """Per-window winner and margin between two lap clocks on a shared grid.

    ``dt_x = interp(t_x, end) - interp(t_x, start)`` for each of ``n`` equal
    fractions. The smaller time wins; ties go to ``"a"``.
    """
    ta = np.asarray(t_a, dtype=float)
    tb = np.asarray(t_b, dtype=float)
    grid = np.linspace(0.0, 1.0, len(ta))
    out: list[dict] = []
    for j in range(n):
        start, end = j / n, (j + 1) / n
        dt_a = float(np.interp(end, grid, ta) - np.interp(start, grid, ta))
        dt_b = float(np.interp(end, grid, tb) - np.interp(start, grid, tb))
        out.append({
            "index": j,
            "start": start,
            "end": end,
            "winner": "a" if dt_a <= dt_b else "b",
            "margin": round(abs(dt_a - dt_b), 3),
        })
    return out


def build_track_geometry(
    x: Any,
    y: Any,
    *,
    corners: list[dict] | None,
    lap_length_m: float | None,
    sector_fractions: Any,
    n: int = TRACK_POINTS,
    target_aspect: float = TARGET_ASPECT,
) -> dict:
    """Normalised SVG track outline with corner and sector marks.

    See the GL-1 ticket for the step-by-step spec. The result has ``y`` down,
    ``max(width, height) == 1000``, a bounding-box minimum of 0, point ``i`` at
    lap fraction ``i / (n - 1)`` and the last point equal to the first.
    """
    xs = np.asarray(x, dtype=float)
    ys = np.asarray(y, dtype=float)
    if len(xs) < 2 or len(xs) != len(ys):
        raise ValueError("track outline needs at least 2 matching x/y points")

    # 1. close the loop
    if np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]) > 1e-6:
        xs = np.append(xs, xs[0])
        ys = np.append(ys, ys[0])

    # 2. resample evenly by arc length
    seg = np.hypot(np.diff(xs), np.diff(ys))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total <= 0:
        raise ValueError("track outline has zero length")
    grid = np.linspace(0.0, total, n)
    rx = np.interp(grid, s, xs)
    ry = np.interp(grid, s, ys)

    # 3-5. rotate, flip for SVG, shift to origin, scale to 1000
    rx, ry = tc._rotate_circuit_to_fit(rx, ry, target_aspect=target_aspect)
    ry = -ry
    rx = rx - rx.min()
    ry = ry - ry.min()
    extent = max(float(rx.max()), float(ry.max()))
    if extent <= 0:
        raise ValueError("track outline is degenerate")
    scale = TRACK_SIZE / extent
    rx = rx * scale
    ry = ry * scale
    width, height = float(rx.max()), float(ry.max())
    pts = np.column_stack([rx, ry])
    m = n - 1  # point n-1 repeats point 0

    def idx(f: float) -> int:
        return int(np.clip(round(f * (n - 1)), 0, n - 1)) % m

    def unit(v: np.ndarray) -> np.ndarray | None:
        length = float(np.hypot(v[0], v[1]))
        return None if length < 1e-6 else v / length

    def tangent(i: int) -> np.ndarray:
        v = unit(pts[(i + 3) % m] - pts[(i - 3) % m])
        return v if v is not None else np.array([1.0, 0.0])

    def outward(i: int, k: int) -> np.ndarray:
        o = pts[i] - (pts[(i - k) % m] + pts[(i + k) % m]) / 2
        v = unit(o)
        if v is not None:
            return v
        t = tangent(i)
        return np.array([-t[1], t[0]])

    corner_marks: list[dict] = []
    if lap_length_m and lap_length_m > 0:
        valid = [
            c for c in (corners or [])
            if c.get("distance_m") is not None and 0 <= float(c["distance_m"]) <= lap_length_m
        ]
        for c in sorted(valid, key=lambda c: float(c["distance_m"])):
            frac = float(c["distance_m"]) / lap_length_m
            i = idx(frac)
            nx, ny = outward(i, 8)
            letter = str(c.get("letter") or "")
            number = int(c["number"])
            corner_marks.append({
                "number": number,
                "letter": letter,
                "label": f"{number}{letter}",
                "fraction": frac,
                "x": round(float(pts[i, 0]), 1),
                "y": round(float(pts[i, 1]), 1),
                "nx": round(float(nx), 4),
                "ny": round(float(ny), 4),
            })

    sector_marks: list[dict] = []
    fracs = [0.0, float(sector_fractions[0]), float(sector_fractions[1])]
    for label, frac in zip(("S1", "S2", "S3"), fracs, strict=True):
        i = idx(frac)
        nx, ny = outward(i, 20)
        tx, ty = tangent(i)
        sector_marks.append({
            "label": label,
            "fraction": frac,
            "x": round(float(pts[i, 0]), 1),
            "y": round(float(pts[i, 1]), 1),
            "nx": round(float(nx), 4),
            "ny": round(float(ny), 4),
            "tx": round(float(tx), 4),
            "ty": round(float(ty), 4),
        })

    return {
        "width": round(width, 1),
        "height": round(height, 1),
        "x": [round(float(v), 1) for v in rx],
        "y": [round(float(v), 1) for v in ry],
        "corners": corner_marks,
        "sectors": sector_marks,
    }


def _title_name(full_name: str) -> str:
    """"George RUSSELL" -> "George Russell" (only all-caps words are re-cased)."""
    return " ".join(w.title() if w.isupper() else w for w in full_name.split())


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


async def _load_pair(
    db: AsyncSession,
    *,
    session_id: int,
    session_key: int,
    driver_a_id: int,
    car_a: int,
    driver_b_id: int,
    car_b: int,
) -> tuple[dict, dict]:
    """Cache-first fastest-lap telemetry for both drivers.

    Phase 1 reads ``car_telemetry`` only (no OpenF1 call). Phase 2 fetches
    ``/laps`` once and fills whichever driver missed. Kept in one place so it can
    be swapped when the time-delta alignment fix lands.
    """
    client = OpenF1Client(mode="historical")
    data_a = await _fetch_fastest_lap_data(
        db, session_id=session_id, driver_id=driver_a_id,
        client=client, session_key=session_key,
        driver_number=car_a, laps_df=None,
    )
    data_b = await _fetch_fastest_lap_data(
        db, session_id=session_id, driver_id=driver_b_id,
        client=client, session_key=session_key,
        driver_number=car_b, laps_df=None,
    )
    if data_a is None or data_b is None:
        laps_df = await asyncio.to_thread(
            _fetch_laps_or_raise,
            client, session_key=session_key, session_id=session_id,
        )
        if data_a is None:
            data_a = await _fetch_fastest_lap_data(
                db, session_id=session_id, driver_id=driver_a_id,
                client=client, session_key=session_key,
                driver_number=car_a, laps_df=laps_df,
            )
        if data_b is None:
            data_b = await _fetch_fastest_lap_data(
                db, session_id=session_id, driver_id=driver_b_id,
                client=client, session_key=session_key,
                driver_number=car_b, laps_df=laps_df,
            )
    if data_a is None or data_b is None:
        raise UpstreamError(
            f"OpenF1 returned no usable telemetry for session_key={session_key}"
        )
    return data_a, data_b


async def _session_meta(db: AsyncSession, session_id: int) -> tuple[int, str, str]:
    row = (
        await db.execute(
            select(Season.year, Event.name, SessionRow.type)
            .select_from(SessionRow)
            .join(Event, Event.id == SessionRow.event_id)
            .join(Season, Season.id == Event.season_id)
            .where(SessionRow.id == session_id)
        )
    ).first()
    if row is None:  # defensive: _resolve_session_key already 404s
        raise UpstreamError(f"session {session_id} has no event/season")
    stype = row.type.value if hasattr(row.type, "value") else str(row.type)
    return int(row.year), str(row.name), stype


async def _driver_info(
    db: AsyncSession, session_id: int, driver_id: int
) -> tuple[str, str | None]:
    """``(full_name, team_name)`` for a driver in a session."""
    row = (
        await db.execute(
            select(Driver.full_name, Team.name)
            .select_from(SessionDriver)
            .join(Driver, Driver.id == SessionDriver.driver_id)
            .outerjoin(Team, Team.id == SessionDriver.team_id)
            .where(
                SessionDriver.session_id == session_id,
                SessionDriver.driver_id == driver_id,
            )
        )
    ).first()
    full = _title_name(str(row.full_name)) if row else ""
    return full, (str(row.name) if row and row.name else None)


async def _official_sectors(
    db: AsyncSession, session_id: int, driver_id: int, lap_number: int | None
) -> list[float] | None:
    """Official S1/S2/S3 seconds for the lap used; ``None`` if any is missing."""
    if lap_number is None:
        return None
    row = (
        await db.execute(
            select(LapTime.sector1_ms, LapTime.sector2_ms, LapTime.sector3_ms)
            .where(
                LapTime.session_id == session_id,
                LapTime.driver_id == driver_id,
                LapTime.lap_number == lap_number,
            )
            .limit(1)
        )
    ).first()
    if row is None or any(v is None for v in (row.sector1_ms, row.sector2_ms, row.sector3_ms)):
        return None
    return [row.sector1_ms / 1000.0, row.sector2_ms / 1000.0, row.sector3_ms / 1000.0]


def _channels(data: dict) -> dict:
    """Clean, rounded per-lap channels for one driver."""
    lap_time = float(data["lap_time"])
    t = _clean_time(data["cumtime"], lap_time)
    speed = _fill_nearest(data["speed"])
    throttle = np.clip(np.rint(_fill_nearest(data["throttle"])), 0, 100).astype(int)
    brake = (_fill_nearest(data["brake"]) >= 50).astype(int)
    gear = np.rint(_fill_nearest(data["n_gear"])).astype(int)
    rpm = np.rint(_fill_nearest(data["rpm"])).astype(int)
    return {
        "t_raw": t,
        "speed_raw": speed,
        "lap_time": round(lap_time, 3),
        "t": [round(float(v), 3) for v in t],
        "speed": [round(float(v), 1) for v in speed],
        "throttle": [int(v) for v in throttle],
        "brake": [int(v) for v in brake],
        "gear": [int(v) for v in gear],
        "rpm": [int(v) for v in rpm],
        "rpm_max": int(rpm.max()),
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


async def build_ghost_lap_payload(
    db: AsyncSession,
    *,
    session_id: int,
    driver_a_id: int,
    driver_b_id: int,
) -> dict:
    """Assemble the ``GhostLapPayload`` dict for two drivers' fastest laps."""
    if driver_a_id == driver_b_id:
        raise BadRequestError("driver_a and driver_b must differ")

    session_key = await _resolve_session_key(db, session_id)
    car_a, code_a, color_a = await _resolve_driver(db, session_id, driver_a_id)
    car_b, code_b, color_b = await _resolve_driver(db, session_id, driver_b_id)
    color_a, color_b = _differentiate_colors(color_a, color_b)
    circuit = await _load_circuit(db, session_id)
    if not circuit.x or not circuit.y:
        raise UpstreamError(
            f"circuit {circuit.name!r} has no outline geometry — "
            "run `python -m app.etl seed-circuits` to seed circuit x/y"
        )

    data_a, data_b = await _load_pair(
        db, session_id=session_id, session_key=session_key,
        driver_a_id=driver_a_id, car_a=car_a,
        driver_b_id=driver_b_id, car_b=car_b,
    )

    year, event_name, session_type = await _session_meta(db, session_id)
    lap_length_m = float(circuit.length_km) * 1000.0 if circuit.length_km else None
    sector_fractions = [float(circuit.sector_fractions[0]), float(circuit.sector_fractions[1])]

    try:
        track = build_track_geometry(
            circuit.x, circuit.y,
            corners=circuit.corners,
            lap_length_m=lap_length_m,
            sector_fractions=sector_fractions,
        )
    except ValueError as exc:
        raise UpstreamError(f"could not build track geometry for circuit {circuit.name!r}: {exc}") from exc

    ch_a = _channels(data_a)
    ch_b = _channels(data_b)
    gap = ch_b["t_raw"] - ch_a["t_raw"]

    drivers = []
    for did, code, color, car, data, ch in (
        (driver_a_id, code_a, color_a, car_a, data_a, ch_a),
        (driver_b_id, code_b, color_b, car_b, data_b, ch_b),
    ):
        full_name, team_name = await _driver_info(db, session_id, did)
        lap_number = data.get("lap_number")
        lap_number = int(lap_number) if lap_number is not None else None
        drivers.append({
            "driver_id": did,
            "code": code,
            "full_name": full_name,
            "last_name": full_name.split()[-1] if full_name else code,
            "team_name": team_name,
            "color": color,
            "car_number": car,
            "lap_number": lap_number,
            "lap_time": ch["lap_time"],
            "sector_times": await _official_sectors(db, session_id, did, lap_number),
            "t": ch["t"],
            "speed": ch["speed"],
            "throttle": ch["throttle"],
            "brake": ch["brake"],
            "gear": ch["gear"],
            "rpm": ch["rpm"],
            "rpm_max": ch["rpm_max"],
        })

    moments = (
        detect_moments(
            t_a=ch_a["t_raw"], t_b=ch_b["t_raw"],
            speed_a=ch_a["speed_raw"], speed_b=ch_b["speed_raw"],
            corners=circuit.corners or [],
            lap_length_m=lap_length_m,
            name_a=drivers[0]["last_name"], name_b=drivers[1]["last_name"],
        )
        if lap_length_m
        else []
    )

    return {
        "session_id": session_id,
        "year": year,
        "event_name": event_name,
        "session_type": session_type,
        "circuit_name": circuit.name,
        "n_points": tc.N_POINTS,
        "lap_length_m": lap_length_m,
        "sector_fractions": sector_fractions,
        "driver_a": drivers[0],
        "driver_b": drivers[1],
        "gap": [round(float(v), 3) for v in gap],
        "mini_sectors": mini_sectors(ch_a["t_raw"], ch_b["t_raw"]),
        "track": track,
        "moments": moments,
    }
