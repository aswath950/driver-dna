"""0009 lap start timestamps

Adds ``lap_times.date_start`` (OpenF1 ``/laps`` ``date_start``). Gap-to-leader
is computed from these line-crossing times: OpenF1 leaves lap 1 and some other
laps without a duration, so summing ``lap_time_ms`` compares drivers over
different laps and misses the opening-lap spread. Backfilled by re-running
``python -m app.etl hydrate`` for each weekend; rows left NULL fall back to
summed lap times.

Revision ID: 0009
Revises: 0008
Create Date: 2026-10-03
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "lap_times", sa.Column("date_start", sa.DateTime(timezone=True), nullable=True)
    )


def downgrade() -> None:
    op.drop_column("lap_times", "date_start")
