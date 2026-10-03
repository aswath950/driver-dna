"""Recompute the ``driver_stats`` aggregate table from ``race_results``.

Pure SQL — one statement: aggregate, delete rows that no longer qualify, and
``INSERT ... ON CONFLICT DO UPDATE`` the rest. Targets a single season by
default; pass ``season_year=None`` to refresh all known seasons.

Semantics (matching how F1 counts them):

- wins / podiums / avg_finish / dnfs — Grand Prix (``R``) results only. A
  sprint win is not a race win; avg_finish averages classified positions, so a
  classified retirement counts.
- points — Grand Prix + Sprint (``R`` + ``S``), the championship total.
- poles — P1 in Qualifying (``Q``).
- A driver gets a row only with at least one R or S result in the season, so
  practice-only reserve drivers don't appear in the standings.

CLI:

    python -m app.etl refresh-stats --season 2024
    python -m app.etl refresh-stats --all-seasons
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session

from app.core.config import settings

logger = logging.getLogger(__name__)


# `agg` aggregates per (driver, season) with session-type filters (see module
# docstring); `stale` deletes rows for the refreshed season(s) that no longer
# qualify — e.g. FP-only reserves written by the old all-sessions aggregation —
# and the INSERT upserts the rest. The two touch disjoint rows.
# `:year` is cast because Postgres can't infer a type for `$1 IS NULL` when the
# value is NULL (the --all-seasons path), and refuses the statement.
_REFRESH_SQL = text(
    """
    WITH agg AS (
        SELECT
            rr.driver_id,
            s_evt.season_id,
            COUNT(*) FILTER (WHERE s.type = 'R' AND rr.position = 1)             AS wins,
            COUNT(*) FILTER (WHERE s.type = 'R' AND rr.position BETWEEN 1 AND 3) AS podiums,
            COUNT(*) FILTER (WHERE s.type = 'Q' AND rr.position = 1)             AS poles,
            COUNT(*) FILTER (WHERE s.type = 'R' AND rr.status = 'DNF')           AS dnfs,
            COALESCE(SUM(rr.points) FILTER (WHERE s.type IN ('R', 'S')), 0)::numeric(7,2)
                                                                                 AS points,
            (AVG(rr.position) FILTER (WHERE s.type = 'R'))::numeric(4,2)         AS avg_finish
        FROM race_results rr
        JOIN sessions s        ON s.id = rr.session_id
        JOIN events s_evt      ON s_evt.id = s.event_id
        JOIN seasons sn        ON sn.id = s_evt.season_id
        WHERE (CAST(:year AS integer) IS NULL OR sn.year = :year)
        GROUP BY rr.driver_id, s_evt.season_id
        HAVING COUNT(*) FILTER (WHERE s.type IN ('R', 'S')) > 0
    ),
    stale AS (
        DELETE FROM driver_stats ds
        USING seasons sn
        WHERE sn.id = ds.season_id
          AND (CAST(:year AS integer) IS NULL OR sn.year = :year)
          AND NOT EXISTS (
              SELECT 1 FROM agg
              WHERE agg.driver_id = ds.driver_id AND agg.season_id = ds.season_id
          )
    )
    INSERT INTO driver_stats (
        driver_id, season_id, wins, podiums, poles, dnfs, points, avg_finish, updated_at
    )
    SELECT driver_id, season_id, wins, podiums, poles, dnfs, points, avg_finish, now()
    FROM agg
    ON CONFLICT (driver_id, season_id) DO UPDATE SET
        wins       = EXCLUDED.wins,
        podiums    = EXCLUDED.podiums,
        poles      = EXCLUDED.poles,
        dnfs       = EXCLUDED.dnfs,
        points     = EXCLUDED.points,
        avg_finish = EXCLUDED.avg_finish,
        updated_at = now()
    """
)


@dataclass
class StatsRefreshResult:
    season_year: int | None
    rows_affected: int

    def as_dict(self) -> dict[str, Any]:
        return {"season_year": self.season_year, "rows_affected": self.rows_affected}


def run(*, season_year: int | None = None) -> StatsRefreshResult:
    engine = create_engine(settings.DATABASE_URL_SYNC, future=True)
    with Session(engine) as db:
        try:
            cursor = db.execute(_REFRESH_SQL, {"year": season_year})
            n = cursor.rowcount or 0
            db.commit()
        except Exception:
            db.rollback()
            raise
    logger.info("etl.refresh_stats.done year=%s rows=%d", season_year, n)
    return StatsRefreshResult(season_year=season_year, rows_affected=n)
