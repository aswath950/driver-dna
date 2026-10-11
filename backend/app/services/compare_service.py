"""Compare two drivers' fastest-lap telemetry traces.

Mirrors the chart calculation logic from ``src/viz.py`` (the legacy
Streamlit implementation, canonical reference) so the industrialized
backend produces numerically identical traces and visually-equivalent
Plotly figures.

Data sources differ from Streamlit:
- High-frequency telemetry (speed/throttle/brake samples) is cache-first:
  each driver's fastest lap is served from the ``car_telemetry`` table when
  present, and otherwise fetched from OpenF1's ``/car_data`` endpoint and
  written through (and committed) so the next request is a cache hit.
- Circuit ``sector_fractions`` and outline ``x``/``y`` come from the
  ``circuits`` table (seeded via ``python -m app.etl seed-circuits``),
  not a JSON file on disk.
- Driver team colours come from ``teams.color_hex`` joined via the driver,
  falling back to a deterministic palette when unset.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import BadRequestError, NotFoundError, UpstreamError
from app.db import session as db_session
from app.db.models import Circuit, Driver, LapTime, SessionDriver, Team
from app.db.models import Session as SessionRow
from app.db.repositories import circuits as circuits_repo
from app.db.repositories import telemetry as telemetry_repo
from app.services import telemetry_compute as tc
from src.lap_alignment import refine_lap_start
from src.openf1 import OpenF1Client

logger = logging.getLogger(__name__)

Channel = Literal[
    "Speed", "Throttle", "Brake", "RPM", "nGear", "DRS",
    "TimeDelta", "SpeedTimeDelta", "TrackMap", "SectorTimes",
]

# Fallback palette when a driver/team has no colour. Visually-distinct
# hues; cycles by driver_id parity so two drivers in the same session
# never collide.
_FALLBACK_PALETTE = ["#E10600", "#1E40AF", "#06B6D4", "#FBBF24", "#10B981", "#F472B6"]


def _complementary_color(hex_color: str) -> str:
    """Return the complementary color (hue + 180°) with enforced visibility.

    Clamps lightness to ≥ 0.60 and saturation to ≥ 0.70 so the result is
    always vivid and readable against the app's dark background.
    """
    import colorsys

    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    r, g, b = int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255
    hue, lgt, sat = colorsys.rgb_to_hls(r, g, b)
    hue_comp = (hue + 0.5) % 1.0
    lgt_comp = max(lgt, 0.60)
    sat_comp = max(sat, 0.70)
    r2, g2, b2 = colorsys.hls_to_rgb(hue_comp, lgt_comp, sat_comp)
    return f"#{int(r2 * 255):02x}{int(g2 * 255):02x}{int(b2 * 255):02x}"


def _differentiate_colors(color_a: str, color_b: str) -> tuple[str, str]:
    """When both drivers share a team color, assign the complementary hue to driver B."""
    if color_a.lower() == color_b.lower():
        return color_a, _complementary_color(color_b)
    return color_a, color_b


# ---------------------------------------------------------------------------
# DB / session helpers
# ---------------------------------------------------------------------------


async def _resolve_session_key(db: AsyncSession, session_id: int) -> int:
    """Return a session's stored ``openf1_session_key`` — no live OpenF1 call.

    Deliberately does NOT validate the key against OpenF1 here. The compare path
    is cache-first (see :func:`_fetch_fastest_lap_data`): a fully-cached session
    serves its telemetry from Postgres and never needs the key at all, so an
    eager liveness check would make every request — even a pure cache hit —
    hostage to a live upstream call. The stale-key check is deferred to the point
    of an actual cache miss (:func:`_fetch_laps_or_raise`), where it can also tell
    a genuinely-stale key apart from a transient OpenF1 failure.
    """
    s = await db.get(SessionRow, session_id)
    if s is None:
        raise NotFoundError("session", session_id)
    if s.openf1_session_key is None:
        raise UpstreamError(
            f"session {session_id} has no openf1_session_key — was it loaded by ETL?"
        )
    return int(s.openf1_session_key)


def _fetch_laps_or_raise(
    client: OpenF1Client, *, session_key: int, session_id: int
) -> pd.DataFrame:
    """Fetch a session's laps on a cache miss, disambiguating an empty result.

    Only reached when the DB cache could not satisfy the request, so this is the
    first point the live key is genuinely needed. An empty ``/laps`` response is
    ambiguous — the key may be stale (OpenF1 renumbered its sessions) or the call
    may have merely failed transiently — so we resolve it with a precise
    tri-state existence check and raise a *stale-key* error only when OpenF1
    definitively does not recognize the key. A transient failure yields a plain
    (retryable) upstream error rather than wrongly blaming the session key, which
    is exactly the confusion the old eager boolean guard produced.
    """
    laps_df = client.get_laps(session_key)
    if not laps_df.empty:
        return laps_df

    status = client.session_status(session_key)
    if status == "not_found":
        raise UpstreamError(
            f"session {session_id} openf1_session_key={session_key} is not "
            "recognized by OpenF1 (stale key) — re-resolve and update it."
        )
    if status == "unknown":
        raise UpstreamError(
            f"OpenF1 could not be reached to load laps for session_key="
            f"{session_key} (transient upstream failure) — please retry."
        )
    # status == "exists": key is valid but the session genuinely has no laps.
    raise UpstreamError(f"OpenF1 returned no laps for session_key={session_key}")


async def _resolve_driver(
    db: AsyncSession, session_id: int, driver_id: int
) -> tuple[int, str, str]:
    """Return ``(car_number, code, color_hex)`` for a driver in a given session.

    Colour resolution order: ``session_drivers.team → teams.color_hex``,
    then a fallback palette indexed by ``driver_id``.
    """
    row = (
        await db.execute(
            select(SessionDriver.car_number, Driver.code, Team.color_hex)
            .join(Driver, Driver.id == SessionDriver.driver_id)
            .join(Team, Team.id == SessionDriver.team_id)
            .where(
                SessionDriver.session_id == session_id,
                SessionDriver.driver_id == driver_id,
            )
        )
    ).first()
    if row is None:
        raise NotFoundError(
            "session_driver", f"session={session_id} driver={driver_id}"
        )
    color = row.color_hex or _FALLBACK_PALETTE[driver_id % len(_FALLBACK_PALETTE)]
    return int(row.car_number), str(row.code), str(color)


async def _load_circuit(db: AsyncSession, session_id: int) -> Circuit:
    """Load the Circuit row for a session, raising if it's missing geometry."""
    circuit = await circuits_repo.get_for_session(db, session_id)
    if circuit is None:
        raise UpstreamError(
            f"no circuit linked to session {session_id} — was the event hydrated?"
        )
    if not circuit.sector_fractions:
        raise UpstreamError(
            f"circuit {circuit.name!r} has no sector_fractions — "
            "run `python -m app.etl seed-circuits` to seed circuit geometry"
        )
    return circuit


# ---------------------------------------------------------------------------
# OpenF1 fetch — one trip per driver, all channels at once
# ---------------------------------------------------------------------------


@dataclass
class _LapInputs:
    """One driver's fastest lap as fetched (cache or OpenF1), before processing."""

    car: pd.DataFrame
    lap_duration: float
    lap_number: int | None
    lap_start: pd.Timestamp | None
    sector_times: tuple[float, float, float] | None

    def process_kwargs(self) -> dict:
        """Keyword arguments for ``tc.process_car_data`` / ``tc.process_laps``."""
        return {
            "car": self.car,
            "lap_duration": self.lap_duration,
            "lap_number": self.lap_number,
            "lap_start": self.lap_start,
            "sector_times": self.sector_times,
        }


def _pick_fastest(laps: pd.DataFrame, lap_number: int | None = None) -> pd.Series | None:
    """Return the fastest timed non-pit-out lap in one driver's ``laps``, or None.

    When ``lap_number`` is given and that lap is present (and timed) it is
    returned instead, so a cache write can be stored under — and fetched for —
    the lap number the cache lookup will query.
    """
    drv = laps
    if "is_pit_out_lap" in drv.columns:
        drv = drv[drv["is_pit_out_lap"] != True]  # noqa: E712
    drv = drv.dropna(subset=["lap_duration"])
    if drv.empty:
        return None
    if lap_number is not None:
        match = drv[drv["lap_number"] == lap_number]
        if not match.empty:
            return match.iloc[0]
    return drv.sort_values("lap_duration", kind="stable").iloc[0]


def _sector_times(lap: pd.Series) -> tuple[float, float, float] | None:
    """A lap's official (S1, S2, S3) seconds, or None if any is missing."""
    try:
        secs = tuple(float(lap.get(f"duration_sector_{n}")) for n in (1, 2, 3))
    except (TypeError, ValueError):
        return None
    return secs if all(np.isfinite(secs)) else None


def _lap_start(laps: pd.DataFrame, lap: pd.Series) -> pd.Timestamp | None:
    """When ``lap`` crossed the line: its ``date_start`` corrected against the
    driver's back-to-back ``laps`` (OpenF1's start times run up to ~0.25 s late,
    see ``src.lap_alignment.refine_lap_start``)."""
    lap_number = lap.get("lap_number")
    if lap_number is not None and not pd.isna(lap_number):
        return refine_lap_start(laps, int(lap_number))
    date_start = lap.get("date_start")
    return None if date_start is None or pd.isna(date_start) else pd.Timestamp(date_start)


def _fetch_fastest_lap_from_openf1(
    *,
    client: OpenF1Client,
    session_key: int,
    driver_number: int,
    laps_df: pd.DataFrame,
    lap_number: int | None = None,
) -> _LapInputs | None:
    """Fetch one driver's fastest-lap car_data from OpenF1, with the lap's timing.

    None when the driver has no timed lap, the lap has no ``date_start`` to
    build the fetch window from, or OpenF1 returns no samples.
    """
    drv_laps = laps_df[laps_df["driver_number"] == driver_number]
    fastest = _pick_fastest(drv_laps, lap_number)
    if fastest is None:
        return None
    date_start = fastest.get("date_start")
    if date_start is None or pd.isna(date_start):
        return None
    lap_time = float(fastest["lap_duration"])
    date_gte, date_lte = tc.car_data_window(date_start, lap_time)

    car = client.get_car_data(
        session_key=session_key,
        driver_number=driver_number,
        date_gte=date_gte.isoformat(),
        date_lte=date_lte.isoformat(),
    )
    if car.empty:
        return None
    return _LapInputs(
        car=car,
        lap_duration=lap_time,
        lap_number=int(fastest["lap_number"]) if pd.notna(fastest.get("lap_number")) else None,
        lap_start=_lap_start(drv_laps, fastest),
        sector_times=_sector_times(fastest),
    )


async def _driver_laps_from_db(
    db: AsyncSession, session_id: int, driver_id: int
) -> pd.DataFrame:
    """One driver's laps in a session from ``lap_times``, under OpenF1's /laps
    column names (durations in seconds) so the same lap helpers serve both.

    ``date_start`` is NULL for sessions hydrated before migration 0009, and the
    sector times for sessions hydrated before they were stored.
    """
    rows = (
        await db.execute(
            select(
                LapTime.lap_number,
                LapTime.lap_time_ms,
                LapTime.date_start,
                LapTime.is_pit_out,
                LapTime.sector1_ms,
                LapTime.sector2_ms,
                LapTime.sector3_ms,
            )
            .where(LapTime.session_id == session_id, LapTime.driver_id == driver_id)
            .order_by(LapTime.lap_number)
        )
    ).all()

    def seconds(ms: int | None) -> float:
        return ms / 1000.0 if ms is not None else np.nan

    return pd.DataFrame({
        "lap_number": [r.lap_number for r in rows],
        "lap_duration": [seconds(r.lap_time_ms) for r in rows],
        "date_start": [r.date_start for r in rows],
        "is_pit_out_lap": [bool(r.is_pit_out) for r in rows],
        "duration_sector_1": [seconds(r.sector1_ms) for r in rows],
        "duration_sector_2": [seconds(r.sector2_ms) for r in rows],
        "duration_sector_3": [seconds(r.sector3_ms) for r in rows],
    })


async def _fetch_fastest_lap_inputs(
    db: AsyncSession,
    *,
    session_id: int,
    driver_id: int,
    client: OpenF1Client,
    session_key: int,
    driver_number: int,
    laps_df: pd.DataFrame | None,
) -> _LapInputs | None:
    """Cache-first fetch: read from car_telemetry, fall back to OpenF1 with write-through.

    Tries the DB-stored lap_times to find the fastest lap number first so the
    cache lookup can proceed without calling OpenF1's /laps endpoint.  When
    both the lap number and the telemetry samples are cached, zero OpenF1 calls
    are made.  ``laps_df`` may be None on entry; it is populated lazily only
    when an OpenF1 fetch is actually required.
    """
    # 1. Resolve fastest lap number — prefer DB to avoid an OpenF1 call.
    db_laps = await _driver_laps_from_db(db, session_id, driver_id)
    db_fastest = _pick_fastest(db_laps)
    lap_n: int | None = int(db_fastest["lap_number"]) if db_fastest is not None else None

    # 2. Cache hit — reconstruct DataFrame from stored JSONB samples.
    if db_fastest is not None:
        cached = await telemetry_repo.get_lap(db, session_id, driver_id, lap_n)
        if cached is not None:
            s = cached.samples
            car_df = pd.DataFrame({
                "date": pd.to_datetime(s["dates"], utc=True, format="ISO8601"),
                "speed": s["speed"],
                "throttle": s["throttle"],
                "brake": s["brake"],
                "rpm": s["rpm"],
                "n_gear": s["n_gear"],
                "drs": s["drs"],
            })
            return _LapInputs(
                car=car_df,
                lap_duration=cached.lap_duration or float(db_fastest["lap_duration"]),
                lap_number=lap_n,
                lap_start=_lap_start(db_laps, db_fastest),
                sector_times=_sector_times(db_fastest),
            )

    # 3. Cache miss — need laps_df from OpenF1 to find the time window.
    if laps_df is None or laps_df.empty:
        return None  # caller must supply a valid laps_df for cache misses

    # Prefer the lap the cache lookup keys on (the DB fastest lap) so the row we
    # write is found again; only fall back to OpenF1's own fastest lap when
    # ``lap_times`` has none (or the lap is absent from the OpenF1 payload).
    # The OpenF1 client is blocking (requests + sleep back-off): run it in a
    # worker thread so the event loop keeps serving other requests.
    inputs = await asyncio.to_thread(
        _fetch_fastest_lap_from_openf1,
        client=client, session_key=session_key,
        driver_number=driver_number, laps_df=laps_df,
        lap_number=lap_n,
    )

    # 4. Write-through: persist raw samples so the next request is a cache hit.
    if (
        inputs is not None
        and inputs.lap_number is not None
        and tc.process_car_data(**inputs.process_kwargs()) is not None
    ):
        try:
            # Best-effort write in its own short-lived session that commits on
            # its own. ``get_db`` never commits, so writing through the request
            # session would be rolled back at request end; and committing or
            # rolling back the request session mid-request would expire the ORM
            # objects (Circuit, ...) callers still read afterwards. The factory
            # is looked up at call time so tests can swap it.
            async with db_session.AsyncSessionLocal() as cache_db:
                await telemetry_repo.save_lap(
                    cache_db,
                    session_id=session_id,
                    driver_id=driver_id,
                    lap_number=inputs.lap_number,
                    lap_duration=inputs.lap_duration,
                    samples=tc.samples_to_jsonb(inputs.car),
                )
                await cache_db.commit()
        except Exception:
            logger.warning(
                "telemetry cache write failed for session=%s driver=%s lap=%s "
                "(non-fatal, serving live)",
                session_id, driver_id, inputs.lap_number, exc_info=True,
            )

    return inputs


async def _fetch_fastest_lap_data(
    db: AsyncSession,
    *,
    session_id: int,
    driver_id: int,
    client: OpenF1Client,
    session_key: int,
    driver_number: int,
    laps_df: pd.DataFrame | None,
) -> dict | None:
    """:func:`_fetch_fastest_lap_inputs`, processed on its own.

    Processed alone, the lap is never sector-anchored. Laps that are compared
    with each other go through :func:`_fetch_comparable_laps` instead.
    """
    inputs = await _fetch_fastest_lap_inputs(
        db, session_id=session_id, driver_id=driver_id, client=client,
        session_key=session_key, driver_number=driver_number, laps_df=laps_df,
    )
    return None if inputs is None else tc.process_car_data(**inputs.process_kwargs())


async def _fetch_comparable_laps(
    db: AsyncSession,
    *,
    session_id: int,
    session_key: int,
    drivers: Sequence[tuple[int, int]],
    sector_fractions: Sequence[float] | None,
) -> list[dict]:
    """Processed fastest-lap data for drivers that will be compared.

    ``drivers`` holds ``(driver_id, car_number)`` pairs. Cache-first, as
    :func:`_fetch_fastest_lap_inputs`: OpenF1's /laps is fetched once, and only
    if some lap isn't cached. The laps are processed together
    (``tc.process_laps``) so sector anchoring is applied to all of them or none.

    Raises UpstreamError for the first driver without usable telemetry.
    """
    client = OpenF1Client(mode="historical")

    async def fetch(driver_id: int, car_number: int, laps_df: pd.DataFrame | None) -> _LapInputs | None:
        return await _fetch_fastest_lap_inputs(
            db, session_id=session_id, driver_id=driver_id, client=client,
            session_key=session_key, driver_number=car_number, laps_df=laps_df,
        )

    # Phase 1: try the DB cache first — zero OpenF1 calls if fully cached.
    inputs = [await fetch(driver_id, car_number, None) for driver_id, car_number in drivers]

    # Phase 2: any cache miss — fetch laps once from OpenF1 and retry.
    if any(lap is None for lap in inputs):
        laps_df = await asyncio.to_thread(
            _fetch_laps_or_raise,
            client, session_key=session_key, session_id=session_id
        )
        inputs = [
            lap if lap is not None else await fetch(driver_id, car_number, laps_df)
            for lap, (driver_id, car_number) in zip(inputs, drivers)
        ]

    def no_telemetry(car_number: int) -> UpstreamError:
        return UpstreamError(
            f"OpenF1 returned no usable telemetry for driver_number={car_number} "
            f"session_key={session_key}"
        )

    for lap, (_, car_number) in zip(inputs, drivers):
        if lap is None:
            raise no_telemetry(car_number)
    data = tc.process_laps(
        [lap.process_kwargs() for lap in inputs], sector_fractions=sector_fractions
    )
    for processed, (_, car_number) in zip(data, drivers):
        if processed is None:
            raise no_telemetry(car_number)
    return data


# ---------------------------------------------------------------------------
# Compare payload — Speed / Throttle / Brake / RPM / nGear / DRS / TimeDelta
# ---------------------------------------------------------------------------


async def build_compare_payload(
    db: AsyncSession,
    *,
    session_id: int,
    driver_a_id: int,
    driver_b_id: int,
    channel: Channel,
) -> dict:
    """Fetch fastest-lap data for two drivers, build a Plotly figure
    matching the Streamlit implementation, return the payload dict.

    Handles Speed/Throttle/Brake/RPM/nGear/DRS (car-data channels) and
    TimeDelta. For SectorTimes / TrackMap use the dedicated builders below.
    """
    if driver_a_id == driver_b_id:
        raise BadRequestError("driver_a and driver_b must differ")

    session_key = await _resolve_session_key(db, session_id)
    car_a, code_a, color_a = await _resolve_driver(db, session_id, driver_a_id)
    car_b, code_b, color_b = await _resolve_driver(db, session_id, driver_b_id)
    color_a, color_b = _differentiate_colors(color_a, color_b)

    # TimeDelta requires sector_fractions, so load (and validate) the circuit.
    # The car-data channels render fine without a seeded circuit — they only
    # use the circuit's corners to label the x-axis with turn positions — so
    # load it leniently and tolerate a missing/unseeded row.
    if channel == "TimeDelta":
        circuit = await _load_circuit(db, session_id)
    else:
        circuit = await circuits_repo.get_for_session(db, session_id)

    corners = circuit.corners if circuit else None
    circuit_length_m = (
        float(circuit.length_km) * 1000
        if circuit is not None and circuit.length_km is not None
        else None
    )

    data_a, data_b = await _fetch_comparable_laps(
        db, session_id=session_id, session_key=session_key,
        drivers=[(driver_a_id, car_a), (driver_b_id, car_b)],
        sector_fractions=circuit.sector_fractions if circuit else None,
    )

    if channel == "TimeDelta":
        assert circuit is not None  # narrowed above
        fig = tc.build_time_delta_figure(
            data_a, code_a, color_a,
            data_b, code_b, color_b,
            sector_fractions=circuit.sector_fractions,
            corners=corners,
            circuit_length_m=circuit_length_m,
        )
        # The "trace" field on TimeDelta payloads carries the per-driver
        # cumtime arrays — useful for clients that want raw numbers.
        trace_a = [float(v) for v in data_a["cumtime"]]
        trace_b = [float(v) for v in data_b["cumtime"]]
    elif channel == "SpeedTimeDelta":
        # Stacked Speed + Time-Delta view. Renders the core speed/gap story even
        # without a seeded circuit; turn ticks and sector overlays are added when
        # the circuit geometry is available (hence the lenient load above).
        fig = tc.build_speed_time_delta_figure(
            data_a, code_a, color_a,
            data_b, code_b, color_b,
            sector_fractions=circuit.sector_fractions if circuit else None,
            corners=corners,
            circuit_length_m=circuit_length_m,
        )
        # The combined view is speed-led, so the "trace" field carries Speed.
        trace_a = [float(v) for v in data_a["speed"]]
        trace_b = [float(v) for v in data_b["speed"]]
    else:
        fig = tc.build_channel_figure(
            data_a, code_a, color_a,
            data_b, code_b, color_b,
            channel=channel,
            corners=corners,
            circuit_length_m=circuit_length_m,
        )
        col = tc.CHANNEL_COLUMN[channel]
        trace_a = [float(v) for v in data_a[col]]
        trace_b = [float(v) for v in data_b[col]]

    return {
        "session_id": session_id,
        "channel": channel,
        "driver_a": {
            "driver_id": driver_a_id,
            "car_number": car_a,
            "code": code_a,
            "fastest_lap_time_sec": data_a["lap_time"],
            "fastest_lap_number": data_a["lap_number"],
            "trace": trace_a,
        },
        "driver_b": {
            "driver_id": driver_b_id,
            "car_number": car_b,
            "code": code_b,
            "fastest_lap_time_sec": data_b["lap_time"],
            "fastest_lap_number": data_b["lap_number"],
            "trace": trace_b,
        },
        "figure_json": fig.to_json(),
    }


# ---------------------------------------------------------------------------
# Sector times payload — cumtime × sector_fractions (port of src/viz)
# ---------------------------------------------------------------------------


def _sec_to_ms(val: float | None) -> int | None:
    if val is None:
        return None
    return int(round(val * 1000))


async def build_sector_times_payload(
    db: AsyncSession,
    *,
    session_id: int,
    driver_a_id: int,
    driver_b_id: int,
) -> dict:
    """Build sector splits and figure from cumtime read at sector_fractions.

    Matches ``src/viz._build_sector_times_fig``: splits = cumtime at the S1
    and S2 line fractions and at the finish. When both laps are
    sector-anchored, these are the official sector times.
    """
    if driver_a_id == driver_b_id:
        raise BadRequestError("driver_a and driver_b must differ")

    session_key = await _resolve_session_key(db, session_id)
    car_a, code_a, color_a = await _resolve_driver(db, session_id, driver_a_id)
    car_b, code_b, color_b = await _resolve_driver(db, session_id, driver_b_id)
    color_a, color_b = _differentiate_colors(color_a, color_b)
    circuit = await _load_circuit(db, session_id)

    data_a, data_b = await _fetch_comparable_laps(
        db, session_id=session_id, session_key=session_key,
        drivers=[(driver_a_id, car_a), (driver_b_id, car_b)],
        sector_fractions=circuit.sector_fractions,
    )

    fig, splits_a, splits_b = tc.build_sector_times_figure(
        data_a, code_a, color_a,
        data_b, code_b, color_b,
        sector_fractions=circuit.sector_fractions,
    )

    def _splits_dict(
        splits: tuple[float, float, float] | None,
        driver_id: int, code: str, data: dict,
    ) -> dict:
        s1 = s2 = s3 = None
        if splits is not None:
            s1, s2, s3 = (_sec_to_ms(v) for v in splits)
        return {
            "driver_id": driver_id,
            "code": code,
            "lap_number": data["lap_number"],
            "lap_time_ms": _sec_to_ms(data["lap_time"]),
            "sector1_ms": s1,
            "sector2_ms": s2,
            "sector3_ms": s3,
        }

    return {
        "session_id": session_id,
        "driver_a": _splits_dict(splits_a, driver_a_id, code_a, data_a),
        "driver_b": _splits_dict(splits_b, driver_b_id, code_b, data_b),
        "figure_json": fig.to_json(),
    }


# ---------------------------------------------------------------------------
# Track map payload — circuit outline coloured by faster driver per microsector
# ---------------------------------------------------------------------------


async def build_track_map_payload(
    db: AsyncSession,
    *,
    session_id: int,
    driver_a_id: int,
    driver_b_id: int,
) -> dict:
    """Build the track map figure from the circuit's ``x``/``y`` outline
    coloured by which driver's Speed trace is higher in each microsector.

    Replaces the previous per-driver OpenF1 ``/location`` traces.
    """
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

    data_a, data_b = await _fetch_comparable_laps(
        db, session_id=session_id, session_key=session_key,
        drivers=[(driver_a_id, car_a), (driver_b_id, car_b)],
        sector_fractions=circuit.sector_fractions,
    )

    fig = tc.build_track_map_figure(
        data_a, code_a, color_a,
        data_b, code_b, color_b,
        circuit_x=circuit.x,
        circuit_y=circuit.y,
        sector_fractions=circuit.sector_fractions,
    )
    if fig is None:  # defensive — we already validated x/y above
        raise UpstreamError(f"could not build track map for circuit {circuit.name!r}")

    return {
        "session_id": session_id,
        "driver_a": {"driver_id": driver_a_id, "code": code_a},
        "driver_b": {"driver_id": driver_b_id, "code": code_b},
        "circuit_x": [float(v) for v in circuit.x],
        "circuit_y": [float(v) for v in circuit.y],
        "figure_json": fig.to_json(),
    }
