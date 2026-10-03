"""Landing-page queries — best demo-ready session + dataset headline stats."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import exists, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Circuit,
    Event,
    LapTime,
    Season,
    SessionDriver,
    SessionType,
)
from app.db.models import Session as SessionRow


@dataclass(frozen=True, slots=True)
class FeaturedSession:
    session_id: int
    type: SessionType
    date_start: datetime | None
    event_id: int
    event_name: str
    round: int
    season_year: int
    circuit_name: str
    circuit_country: str | None
    has_telemetry: bool
    lap_count: int
    driver_count: int


@dataclass(frozen=True, slots=True)
class DatasetStats:
    sessions_with_lap_data: int
    total_laps: int
    drivers: int
    sessions_with_telemetry: int
    latest_season_year: int | None


async def get_featured_session(db: AsyncSession) -> FeaturedSession | None:
    """Pick the single best session to deep-link into, or None on a fresh DB.

    Ranking tiers, resolved in one query:

    1. telemetry already cached — compare / track-map / corners open without an
       OpenF1 cold fetch
    2. race sessions — richest analytics
    3. most recent ``date_start``
    4. highest id, so the pick is deterministic

    Uses an EXISTS semi-join rather than JOIN+GROUP BY for the lap-data gate:
    EXISTS short-circuits on the first matching row via the leading column of
    ix_lap_times_session_lap, where the aggregate form has to scan every lap.
    That gate is also the exact inverse of the condition that makes
    analytics_service.build_analyser raise 503 ("session {id} has no lap data
    hydrated yet"), so anything returned here renders the full race dashboard.
    """
    lap_count = (
        select(func.count())
        .select_from(LapTime)
        .where(LapTime.session_id == SessionRow.id)
        .scalar_subquery()
    )
    driver_count = (
        select(func.count())
        .select_from(SessionDriver)
        .where(SessionDriver.session_id == SessionRow.id)
        .scalar_subquery()
    )

    stmt = (
        select(
            SessionRow.id,
            SessionRow.type,
            SessionRow.date_start,
            SessionRow.telemetry_fetched_at,
            Event.id.label("event_id"),
            Event.name.label("event_name"),
            Event.round,
            Season.year.label("season_year"),
            Circuit.name.label("circuit_name"),
            Circuit.country.label("circuit_country"),
            lap_count.label("lap_count"),
            driver_count.label("driver_count"),
        )
        .join(Event, Event.id == SessionRow.event_id)
        .join(Season, Season.id == Event.season_id)
        .join(Circuit, Circuit.id == Event.circuit_id)
        .where(exists().where(LapTime.session_id == SessionRow.id))
        .order_by(
            SessionRow.telemetry_fetched_at.is_not(None).desc(),
            (SessionRow.type == SessionType.R).desc(),
            # NULLS LAST is load-bearing: Postgres sorts NULLs FIRST on DESC, so
            # a session with no date_start would otherwise beat every dated one.
            SessionRow.date_start.desc().nullslast(),
            SessionRow.id.desc(),
        )
        .limit(1)
    )

    row = (await db.execute(stmt)).first()
    if row is None:
        return None
    return FeaturedSession(
        session_id=row.id,
        type=row.type,
        date_start=row.date_start,
        event_id=row.event_id,
        event_name=row.event_name,
        round=row.round,
        season_year=row.season_year,
        circuit_name=row.circuit_name,
        circuit_country=row.circuit_country,
        has_telemetry=row.telemetry_fetched_at is not None,
        lap_count=row.lap_count,
        driver_count=row.driver_count,
    )


async def get_dataset_stats(db: AsyncSession) -> DatasetStats:
    """Headline counts for the landing page's stat strip.

    Every subquery is deliberately shaped to probe an index rather than scan
    lap_times: sessions are counted via EXISTS over `sessions`, and drivers off
    `session_drivers` (same answer as counting distinct lap_times.driver_id, a
    fraction of the cost).

    ``total_laps`` is the exception — count(*) over lap_times is a full scan no
    index can avoid. It is the dominant cost here and grows linearly; if the
    table ever reaches millions of rows, switch to a pg_class.reltuples estimate
    or cache this block.
    """
    session_has_laps = exists().where(LapTime.session_id == SessionRow.id)

    sessions_with_lap_data = (
        select(func.count()).select_from(SessionRow).where(session_has_laps)
    ).scalar_subquery()

    total_laps = select(func.count()).select_from(LapTime).scalar_subquery()

    drivers = (
        select(func.count(func.distinct(SessionDriver.driver_id)))
        .select_from(SessionDriver)
        .where(exists().where(LapTime.session_id == SessionDriver.session_id))
    ).scalar_subquery()

    sessions_with_telemetry = (
        select(func.count())
        .select_from(SessionRow)
        .where(SessionRow.telemetry_fetched_at.is_not(None))
    ).scalar_subquery()

    latest_season_year = (
        select(func.max(Season.year))
        .select_from(Season)
        .join(Event, Event.season_id == Season.id)
        .join(SessionRow, SessionRow.event_id == Event.id)
        .where(session_has_laps)
    ).scalar_subquery()

    stmt = select(
        sessions_with_lap_data.label("sessions_with_lap_data"),
        total_laps.label("total_laps"),
        drivers.label("drivers"),
        sessions_with_telemetry.label("sessions_with_telemetry"),
        latest_season_year.label("latest_season_year"),
    )
    row = (await db.execute(stmt)).one()
    return DatasetStats(
        sessions_with_lap_data=row.sessions_with_lap_data,
        total_laps=row.total_laps,
        drivers=row.drivers,
        sessions_with_telemetry=row.sessions_with_telemetry,
        # max() over no rows is NULL — stays None rather than being coerced.
        latest_season_year=row.latest_season_year,
    )
