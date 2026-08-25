from __future__ import annotations

from datetime import datetime

from app.api.v1.schemas.common import ORMModel
from app.db.models import SessionType


class FeaturedSessionOut(ORMModel):
    """The single best demo-ready session to deep-link a visitor into."""

    session_id: int
    type: SessionType
    date_start: datetime | None = None
    event_id: int
    event_name: str
    round: int
    season_year: int
    circuit_name: str
    circuit_country: str | None = None
    has_telemetry: bool
    lap_count: int
    driver_count: int


class FeaturedStatsOut(ORMModel):
    """Headline dataset counts for the landing page."""

    sessions_with_lap_data: int
    total_laps: int
    drivers: int
    sessions_with_telemetry: int
    latest_season_year: int | None = None


class FeaturedOut(ORMModel):
    """``session`` is null on a database with nothing hydrated yet."""

    session: FeaturedSessionOut | None = None
    stats: FeaturedStatsOut
