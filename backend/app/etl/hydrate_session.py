"""Hydrate a single race-weekend session (or all sessions for a weekend)
into Postgres from the OpenF1 API. Idempotent — safe to re-run.

CLI usage:

    python -m app.etl hydrate --year 2024 --gp "Monaco" --session R
    python -m app.etl hydrate --year 2024 --gp "Monaco" --all-sessions
    python -m app.etl hydrate --year 2024 --gp "Monaco" --session R --dry-run

Returns a summary dict with row counts per table; the CLI prints it.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
import sqlalchemy as sa
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import settings
from app.db.models import (
    CompoundType,
    Driver,
    Event,
    LapTime,
    RaceResult,
    Season,
    SessionDriver,
    SessionType,
    Team,
)
from app.db.models import Session as SessionRow
from app.etl import seed_circuit_corners
from app.etl.upserts import upsert_many, upsert_one
from src.circuit_venues import coerce_circuit_key, load_circuits, resolve_circuit_name
from src.openf1 import OpenF1Client

logger = logging.getLogger(__name__)


def _load_circuits_json() -> dict[str, dict]:
    try:
        return load_circuits()
    except Exception as exc:
        logger.warning("Could not load circuits.json: %s", exc)
        return {}


# Championship points, index 0 = 1st place: top 10 in a Grand Prix, top 8 in a
# Sprint. No other session type scores.
GP_POINTS: list[float] = [25, 18, 15, 12, 10, 8, 6, 4, 2, 1]
SPRINT_POINTS: list[float] = [8, 7, 6, 5, 4, 3, 2, 1]
_POINTS_BY_TYPE: dict[SessionType, list[float]] = {
    SessionType.R: GP_POINTS,
    SessionType.S: SPRINT_POINTS,
}

# Session types with an official classification on /session_result. Practice
# has no DNF/DNS notion and its order is just best laps, already in lap_times.
_CLASSIFIED_TYPES = frozenset({SessionType.R, SessionType.S, SessionType.Q, SessionType.SQ})


def _points_for(position: int | None, type_: SessionType) -> float:
    table = _POINTS_BY_TYPE.get(type_)
    if table is None or position is None or position < 1 or position > len(table):
        return 0.0
    return table[position - 1]


def _flag(value: Any) -> bool:
    """NaN-safe truthiness for OpenF1's boolean columns — ``bool(nan)`` is True."""
    return bool(pd.notna(value) and value)


def _to_ms(seconds: Any) -> int | None:
    """An OpenF1 duration in seconds as whole milliseconds; None when missing or not positive."""
    try:
        value = float(seconds)
    except (TypeError, ValueError):
        return None
    return int(round(value * 1000)) if math.isfinite(value) and value > 0 else None


def _classification_status(rec: dict[str, Any]) -> str:
    if _flag(rec.get("dsq")):
        return "DSQ"
    if _flag(rec.get("dns")):
        return "DNS"
    if _flag(rec.get("dnf")):
        return "DNF"
    return "Finished"


def _to_session_type(raw: str | None) -> SessionType | None:
    """Map OpenF1 session_type/session_name to our enum."""
    if not raw:
        return None
    s = str(raw).strip().lower()
    mapping = {
        "practice 1": SessionType.FP1, "fp1": SessionType.FP1,
        "practice 2": SessionType.FP2, "fp2": SessionType.FP2,
        "practice 3": SessionType.FP3, "fp3": SessionType.FP3,
        "qualifying": SessionType.Q,   "q": SessionType.Q,
        "sprint qualifying": SessionType.SQ, "sq": SessionType.SQ,
        "sprint shootout": SessionType.SQ,
        "sprint": SessionType.S,        "s": SessionType.S,
        "race": SessionType.R,          "r": SessionType.R,
    }
    return mapping.get(s)


def _to_compound(raw: Any) -> CompoundType:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        return CompoundType.UNKNOWN
    try:
        return CompoundType(str(raw).strip().upper())
    except ValueError:
        return CompoundType.UNKNOWN


@dataclass
class HydrationResult:
    season_id: int | None = None
    event_id: int | None = None
    session_ids: list[int] = field(default_factory=list)
    counts: dict[str, int] = field(default_factory=dict)
    dry_run: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "season_id": self.season_id,
            "event_id": self.event_id,
            "session_ids": self.session_ids,
            "counts": self.counts,
            "dry_run": self.dry_run,
        }


class SessionHydrator:
    """Hydrates one race weekend's sessions into Postgres.

    Stateless — pass in the OpenF1 client and a DB session.
    """

    def __init__(self, db: Session, client: OpenF1Client | None = None) -> None:
        self.db = db
        # strict=True: a rate-limited fetch must raise, not look like an empty
        # weekend and get committed as a successful hydrate of 0 rows.
        self.client = client or OpenF1Client(mode="historical", strict=True)
        self._circuits_geo: dict[str, dict] = _load_circuits_json()

    # ------------------------------------------------------------------
    # Reference data
    # ------------------------------------------------------------------

    def _upsert_season(self, year: int) -> int:
        row = upsert_one(
            self.db,
            Season.__table__,
            values={"year": year},
            conflict_cols=["year"],
            update_cols=[],
        )
        return int(row["id"])

    def _resolve_circuit_id(self, meeting_name: str | None, *, circuit_key: int | None = None) -> int:
        """Resolve the FK target for ``events.circuit_id``.

        The venue is resolved by OpenF1 ``circuit_key`` first (a GP name can move
        between venues), then by meeting name / alias (see
        ``src.circuit_venues.resolve_circuit_name``). Looks up an existing
        ``circuits`` row by that name, creating it from ``data/circuits.json``
        (with full geometry) when missing.  If the row exists but has no
        geometry, backfills it from the same JSON file so TimeDelta /
        SectorTimes / TrackMap never 503 on a freshly hydrated race.

        Falls back to a sentinel "Unknown" row when the venue has no entry in
        ``circuits.json`` (a brand-new venue not yet added to the file, or one
        racing under a GP name we hold for another venue).
        """
        from app.db.models import Circuit  # local import — avoids cycles
        if meeting_name:
            canonical = resolve_circuit_name(
                self._circuits_geo, circuit_key=circuit_key, meeting_name=meeting_name
            )
            if canonical is None:
                logger.warning(
                    "no circuits.json entry for meeting_name=%r circuit_key=%r (the "
                    "name belongs to a different venue) — falling back to 'Unknown' "
                    "(add the venue to data/circuits.json)",
                    meeting_name,
                    circuit_key,
                )
            else:
                existing = self.db.execute(
                    Circuit.__table__.select().where(Circuit.name == canonical)
                ).first()
                if existing is not None:
                    # Backfill geometry inline when it wasn't seeded previously.
                    if existing.sector_fractions is None or existing.x is None or existing.y is None:
                        self._patch_circuit_geometry(canonical)
                    return int(existing.id)

                # Row missing — create it with geometry from circuits.json if available.
                geo = self._circuits_geo.get(canonical, {})
                if geo:
                    row = upsert_one(
                        self.db,
                        Circuit.__table__,
                        values={
                            "name": canonical,
                            "x": geo.get("x"),
                            "y": geo.get("y"),
                            "sector_fractions": geo.get("sector_fractions"),
                        },
                        conflict_cols=["name"],
                        update_cols=["x", "y", "sector_fractions"],
                    )
                    logger.info("Created circuit row for %r with geometry from circuits.json", canonical)
                    return int(row["id"])

                logger.warning(
                    "circuits row missing for meeting_name=%r circuit_key=%r (resolved=%r) "
                    "and not found in circuits.json — falling back to 'Unknown' (add the "
                    "venue to data/circuits.json, or an alias to CIRCUIT_NAME_ALIASES in "
                    "src/circuit_venues.py)",
                    meeting_name,
                    circuit_key,
                    canonical,
                )
        row = upsert_one(
            self.db,
            Circuit.__table__,
            values={"name": "Unknown"},
            conflict_cols=["name"],
            update_cols=[],
            returning_cols=("id",),
        )
        return int(row["id"])

    def _patch_circuit_geometry(self, canonical_name: str) -> None:
        """Backfill x/y/sector_fractions from circuits.json onto an existing row."""
        from app.db.models import Circuit  # local import — avoids cycles
        geo = self._circuits_geo.get(canonical_name, {})
        if not geo:
            return
        self.db.execute(
            Circuit.__table__.update()
            .where(Circuit.__table__.c.name == canonical_name)
            .values(
                x=geo.get("x"),
                y=geo.get("y"),
                sector_fractions=geo.get("sector_fractions"),
            )
        )
        logger.info("Backfilled geometry for circuit %r from circuits.json", canonical_name)

    def _upsert_event(
        self,
        *,
        season_id: int,
        circuit_id: int,
        round_n: int,
        name: str,
        start_date,
    ) -> int:
        row = upsert_one(
            self.db,
            Event.__table__,
            values={
                "season_id": season_id,
                "circuit_id": circuit_id,
                "round": round_n,
                "name": name,
                "start_date": start_date,
            },
            conflict_cols=["season_id", "round"],
            update_cols=["circuit_id", "name", "start_date"],
        )
        return int(row["id"])

    def _upsert_session(
        self,
        *,
        event_id: int,
        type_: SessionType,
        date_start,
        openf1_session_key: int,
        allow_key_repair: bool = True,
    ) -> int:
        """Upsert a session, repairing a changed OpenF1 key in place.

        ``sessions`` is unique only on ``openf1_session_key``. If OpenF1 hands
        back a different key for a weekend session we already have, conflicting
        on the key alone would INSERT a duplicate row. So when the key is new
        but exactly one row exists for ``(event_id, type)``, that row's key is
        updated in place (keeping its id and children). With zero or several
        matching rows, or when ``allow_key_repair`` is False (two OpenF1
        sessions in this meeting map to the same type), a new row is inserted.
        """
        by_key = self.db.execute(
            sa.select(SessionRow.__table__.c.id).where(
                SessionRow.__table__.c.openf1_session_key == openf1_session_key
            )
        ).first()
        if by_key is None:
            siblings = self.db.execute(
                sa.select(
                    SessionRow.__table__.c.id,
                    SessionRow.__table__.c.openf1_session_key,
                ).where(
                    SessionRow.__table__.c.event_id == event_id,
                    SessionRow.__table__.c.type == type_,
                )
            ).all()
            if siblings and not allow_key_repair:
                logger.warning(
                    "not repairing session key for event_id=%s type=%s: OpenF1 "
                    "returns several sessions of this type in the meeting; "
                    "inserting new session with key=%s",
                    event_id, type_.value, openf1_session_key,
                )
            elif len(siblings) > 1:
                logger.warning(
                    "not repairing session key for event_id=%s type=%s: %d "
                    "existing rows match; inserting new session with key=%s",
                    event_id, type_.value, len(siblings), openf1_session_key,
                )
            elif len(siblings) == 1:
                sid, old_key = siblings[0]
                logger.warning(
                    "session key changed for event_id=%s type=%s: repairing "
                    "session id=%s openf1_session_key %s -> %s",
                    event_id, type_.value, sid, old_key, openf1_session_key,
                )
                self.db.execute(
                    SessionRow.__table__.update()
                    .where(SessionRow.__table__.c.id == sid)
                    .values(
                        openf1_session_key=openf1_session_key,
                        date_start=date_start,
                    )
                )
                return int(sid)
        row = upsert_one(
            self.db,
            SessionRow.__table__,
            values={
                "event_id": event_id,
                "type": type_,
                "date_start": date_start,
                "openf1_session_key": openf1_session_key,
            },
            conflict_cols=["openf1_session_key"],
            update_cols=["event_id", "type", "date_start"],
        )
        return int(row["id"])

    # ------------------------------------------------------------------
    # Drivers + teams
    # ------------------------------------------------------------------

    def _upsert_team(self, name: str | None, color: str | None) -> int | None:
        if not name or (isinstance(name, float) and pd.isna(name)):
            return None
        color_hex = None
        if color and not (isinstance(color, float) and pd.isna(color)):
            color_hex = "#" + str(color).lstrip("#")[:6].upper()
        row = upsert_one(
            self.db,
            Team.__table__,
            values={"name": str(name), "color_hex": color_hex},
            conflict_cols=["name"],
            update_cols=["color_hex"],
        )
        return int(row["id"])

    def _upsert_driver(
        self, code: str, full_name: str, team_id: int | None
    ) -> int:
        row = upsert_one(
            self.db,
            Driver.__table__,
            values={
                "code": code,
                "full_name": full_name,
                "current_team_id": team_id,
            },
            conflict_cols=["code"],
            update_cols=["full_name", "current_team_id"],
        )
        return int(row["id"])

    def _sync_drivers(
        self, session_id: int, drivers_df: pd.DataFrame
    ) -> dict[int, int]:
        """Returns {driver_number → drivers.id}."""
        out: dict[int, int] = {}
        sd_rows: list[dict[str, Any]] = []
        skipped_no_team: list[str] = []
        for _, r in drivers_df.iterrows():
            num = r.get("driver_number")
            code = r.get("name_acronym")
            full = r.get("full_name") or code or "Unknown"
            if pd.isna(num) or not code or pd.isna(code):
                continue
            num = int(num)
            team_id = self._upsert_team(r.get("team_name"), r.get("team_colour"))
            if team_id is None:
                # Driver without a team — skip; session_drivers FK requires team.
                skipped_no_team.append(str(code))
                continue
            driver_id = self._upsert_driver(str(code), str(full), team_id)
            out[num] = driver_id
            sd_rows.append({
                "session_id": session_id,
                "driver_id": driver_id,
                "team_id": team_id,
                "car_number": num,
            })
        if skipped_no_team:
            logger.warning(
                "session_id=%s: skipped %d driver(s) with no team (kept %d): %s",
                session_id, len(skipped_no_team), len(out),
                ", ".join(skipped_no_team),
            )
        if sd_rows:
            upsert_many(
                self.db,
                SessionDriver.__table__,
                rows=sd_rows,
                conflict_cols=["session_id", "driver_id"],
                update_cols=["team_id", "car_number"],
            )
        return out

    # ------------------------------------------------------------------
    # Laps + stints
    # ------------------------------------------------------------------

    def _sync_laps(
        self,
        session_id: int,
        laps_df: pd.DataFrame,
        stints_df: pd.DataFrame,
        num_to_driver_id: dict[int, int],
    ) -> int:
        if laps_df.empty:
            return 0

        # Build (driver_number, lap_number) → (compound, tyre_life) lookup
        # from stints, so we can attach compound info during the lap upsert.
        compound_lookup: dict[tuple[int, int], tuple[CompoundType, int | None]] = {}
        if not stints_df.empty:
            for _, st in stints_df.iterrows():
                drv = st.get("driver_number")
                lap_start = st.get("lap_start")
                lap_end = st.get("lap_end")
                if pd.isna(drv) or pd.isna(lap_start) or pd.isna(lap_end):
                    continue
                drv = int(drv)
                comp = _to_compound(st.get("compound"))
                age_at_start = st.get("tyre_age_at_start")
                age_at_start = int(age_at_start) if not pd.isna(age_at_start) else 0
                for lap_n in range(int(lap_start), int(lap_end) + 1):
                    tyre_life = age_at_start + (lap_n - int(lap_start))
                    compound_lookup[(drv, lap_n)] = (comp, tyre_life)

        starts = (
            pd.to_datetime(laps_df["date_start"], utc=True, errors="coerce")
            if "date_start" in laps_df.columns
            else pd.Series(pd.NaT, index=laps_df.index)
        )
        rows: list[dict[str, Any]] = []
        dropped_by_driver: dict[int, int] = {}
        for (_, lap), date_start in zip(laps_df.iterrows(), starts):
            drv = lap.get("driver_number")
            lap_n = lap.get("lap_number")
            dur = lap.get("lap_duration")
            if pd.isna(drv) or pd.isna(lap_n) or int(lap_n) < 1:
                continue
            drv = int(drv)
            driver_id = num_to_driver_id.get(drv)
            if driver_id is None:
                dropped_by_driver[drv] = dropped_by_driver.get(drv, 0) + 1
                continue
            lap_time_ms = _to_ms(dur)
            compound, tyre_life = compound_lookup.get(
                (drv, int(lap_n)), (CompoundType.UNKNOWN, None)
            )
            is_pit_out = bool(lap.get("is_pit_out_lap")) if not pd.isna(
                lap.get("is_pit_out_lap")
            ) else False
            rows.append({
                "session_id": session_id,
                "driver_id": driver_id,
                "lap_number": int(lap_n),
                "lap_time_ms": lap_time_ms,
                # Official sector times anchor the lap-delta alignment
                # (src/lap_alignment.py) on cached laps.
                "sector1_ms": _to_ms(lap.get("duration_sector_1")),
                "sector2_ms": _to_ms(lap.get("duration_sector_2")),
                "sector3_ms": _to_ms(lap.get("duration_sector_3")),
                "compound": compound,
                "tyre_life": tyre_life,
                "is_pit_out": is_pit_out,
                "is_pit_in": False,  # OpenF1 doesn't expose this directly
                "date_start": None if pd.isna(date_start) else date_start.to_pydatetime(),
            })
        if dropped_by_driver:
            logger.warning(
                "session_id=%s: dropped %d lap(s) for %d driver number(s) with "
                "no synced driver (kept %d): %s",
                session_id, sum(dropped_by_driver.values()),
                len(dropped_by_driver), len(rows),
                ", ".join(f"#{n}={c}" for n, c in sorted(dropped_by_driver.items())),
            )
        return upsert_many(
            self.db,
            LapTime.__table__,
            rows=rows,
            conflict_cols=["session_id", "driver_id", "lap_number"],
            update_cols=[
                "lap_time_ms", "sector1_ms", "sector2_ms", "sector3_ms",
                "compound", "tyre_life", "is_pit_out", "is_pit_in", "date_start",
            ],
        )

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------

    def _sync_results(
        self,
        session_id: int,
        position_df: pd.DataFrame,
        laps_df: pd.DataFrame,
        result_df: pd.DataFrame,
        num_to_driver_id: dict[int, int],
        type_: SessionType,
    ) -> int:
        """Write one ``race_results`` row per driver in the session.

        Final position and status come from ``/session_result`` — the official
        classification, with penalties applied and DNF/DNS/DSQ flagged — for
        every driver it lists. A driver it doesn't list (or a session it has no
        data for) falls back to their last live ``/position`` sample, with
        status left unknown (NULL) rather than guessed as "Finished".
        """
        last_pos: dict[int, int] = {}
        first_pos: dict[int, int] = {}  # grid = first position seen this session
        if not position_df.empty:
            live = position_df.dropna(subset=["driver_number", "position"])
            if "date" in live.columns:
                live = live.sort_values("date")
            for drv, sub in live.groupby("driver_number"):
                last_pos[int(drv)] = int(sub["position"].iloc[-1])
                first_pos[int(drv)] = int(sub["position"].iloc[0])

        official: dict[int, dict[str, Any]] = {}
        if not result_df.empty:
            for rec in result_df.dropna(subset=["driver_number"]).to_dict("records"):
                official[int(rec["driver_number"])] = rec

        # Fastest lap per driver
        fastest: dict[int, int | None] = {}
        if not laps_df.empty:
            for drv, sub in laps_df.dropna(subset=["lap_duration"]).groupby("driver_number"):
                if pd.isna(drv):
                    continue
                drv_int = int(drv)
                best = sub["lap_duration"].min()
                if pd.notna(best) and best > 0:
                    fastest[drv_int] = int(round(float(best) * 1000))

        rows: list[dict[str, Any]] = []
        # Union: a DNS driver is classified but has no position samples.
        for drv_num in sorted(set(last_pos) | set(official)):
            driver_id = num_to_driver_id.get(drv_num)
            if driver_id is None:
                continue
            rec = official.get(drv_num)
            position: int | None
            status: str | None
            if rec is not None:
                raw = rec.get("position")
                position = int(raw) if raw is not None and pd.notna(raw) else None
                status = _classification_status(rec)
            else:
                position = last_pos.get(drv_num)
                status = None
            rows.append({
                "session_id": session_id,
                "driver_id": driver_id,
                "position": position,
                "grid": first_pos.get(drv_num),
                "points": 0.0 if status == "DSQ" else _points_for(position, type_),
                "status": status,
                "fastest_lap_ms": fastest.get(drv_num),
            })

        update_cols = ["position", "grid", "points", "fastest_lap_ms"]
        if official:
            # Only overwrite status when we have the classification — a re-run
            # while /session_result is lagging must not erase a known DNF.
            update_cols.append("status")
        return upsert_many(
            self.db,
            RaceResult.__table__,
            rows=rows,
            conflict_cols=["session_id", "driver_id"],
            update_cols=update_cols,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def hydrate(
        self,
        *,
        year: int,
        grand_prix: str,
        session_type: str | None = None,
        round_hint: int | None = None,
        dry_run: bool = False,
    ) -> HydrationResult:
        """Hydrate either one session (when ``session_type`` given) or all
        sessions for the weekend (when ``session_type`` is None).
        """
        result = HydrationResult(dry_run=dry_run)
        result.counts = {
            "session_drivers": 0, "lap_times": 0, "race_results": 0,
        }

        sessions_df = self.client.get_sessions(year, grand_prix)
        if sessions_df.empty:
            raise ValueError(f"OpenF1 returned no sessions for {grand_prix} {year}")

        # Filter by session_type if requested.
        targets = sessions_df.copy()
        if session_type:
            wanted = _to_session_type(session_type)
            if wanted is None:
                raise ValueError(f"unknown session_type: {session_type!r}")
            # pandas Series == Enum compares oddly (always False); use .apply().
            mask_name = targets["session_name"].apply(lambda v: _to_session_type(v) == wanted)
            mask = mask_name
            if "session_type" in targets.columns:
                mask_type = targets["session_type"].apply(lambda v: _to_session_type(v) == wanted)
                mask = mask_name | mask_type
            targets = targets[mask]
            if targets.empty:
                raise ValueError(f"no {session_type!r} session found for {grand_prix} {year}")

        # Common reference data (season, circuit, event) — derived from the
        # first matching session.
        first = targets.iloc[0]
        season_id = self._upsert_season(year)
        # OpenF1 /sessions doesn't return meeting_name; fall back to the
        # grand_prix argument (e.g. "Monaco Grand Prix"), which is the name
        # fallback when the session's circuit_key resolves no circuits.json entry.
        raw_meeting_name = first.get("meeting_name")
        meeting_name = (
            str(raw_meeting_name)
            if raw_meeting_name and pd.notna(raw_meeting_name)
            else grand_prix
        )
        circuit_id = self._resolve_circuit_id(
            meeting_name, circuit_key=coerce_circuit_key(first.get("circuit_key"))
        )
        round_n = int(first.get("meeting_key", 0)) if round_hint is None else round_hint
        if round_n == 0 and round_hint is None:
            # meeting_key works as a unique-per-season round substitute when we
            # don't have round info.
            round_n = int(first.get("meeting_key", 1))
        event_id = self._upsert_event(
            season_id=season_id,
            circuit_id=circuit_id,
            round_n=round_n,
            name=str(first.get("meeting_name") or grand_prix),
            start_date=(
                first["date_start"].date()
                if "date_start" in first and pd.notna(first.get("date_start"))
                else None
            ),
        )
        result.season_id = season_id
        result.event_id = event_id

        # Key repair relies on (event_id, type) being a unique identity. If two
        # OpenF1 sessions in this meeting map to the same type (e.g. both a
        # "Sprint Shootout" and a "Sprint Qualifying" -> SQ), skip the repair.
        type_counts: dict[SessionType, int] = {}
        for _, srow in sessions_df.iterrows():
            t = _to_session_type(srow.get("session_name")) or _to_session_type(
                srow.get("session_type")
            )
            if t is not None:
                type_counts[t] = type_counts.get(t, 0) + 1

        for _, srow in targets.iterrows():
            sk = int(srow["session_key"])
            ttype = _to_session_type(srow.get("session_name")) or _to_session_type(
                srow.get("session_type")
            )
            if ttype is None:
                logger.warning("skipping session_key=%s — unknown session_name=%r",
                               sk, srow.get("session_name"))
                continue
            sid = self._upsert_session(
                event_id=event_id,
                type_=ttype,
                date_start=srow.get("date_start"),
                openf1_session_key=sk,
                allow_key_repair=type_counts.get(ttype, 0) <= 1,
            )
            result.session_ids.append(sid)

            drivers_df = self.client.get_drivers(sk)
            num_to_driver = self._sync_drivers(sid, drivers_df)
            result.counts["session_drivers"] += len(num_to_driver)

            laps_df = self.client.get_laps(sk)
            stints_df = self.client.get_stints(sk)
            n_laps = self._sync_laps(sid, laps_df, stints_df, num_to_driver)
            result.counts["lap_times"] += n_laps

            position_df = self.client.get_position(sk)
            result_df = (
                self.client.get_session_result(sk)
                if ttype in _CLASSIFIED_TYPES
                else pd.DataFrame()
            )
            n_results = self._sync_results(
                sid, position_df, laps_df, result_df, num_to_driver, ttype
            )
            result.counts["race_results"] += n_results

        return result


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------


def run(
    *,
    year: int,
    grand_prix: str,
    session_type: str | None = None,
    dry_run: bool = False,
) -> HydrationResult:
    """Open a sync DB session, hydrate the requested session(s), then commit
    (or rollback on dry-run). One transaction wraps the whole job — partial
    failures leave the DB untouched.
    """
    engine = create_engine(settings.DATABASE_URL_SYNC, future=True)
    with Session(engine) as db:
        try:
            hydrator = SessionHydrator(db)
            result = hydrator.hydrate(
                year=year,
                grand_prix=grand_prix,
                session_type=session_type,
                dry_run=dry_run,
            )
            if dry_run:
                db.rollback()
                logger.info("etl.hydrate.dry_run", extra={"summary": result.as_dict()})
            else:
                db.commit()
        except Exception:
            db.rollback()
            raise

        # Opportunistic corner seed for newly hydrated circuits (after the
        # hydrate transaction commits — a corner-seed failure must never undo
        # it). No-op when the circuit already has corner data.
        if not dry_run and result.event_id is not None:
            try:
                seed_circuit_corners.seed_for_event(db, result.event_id)
            except Exception as exc:
                logger.warning(
                    "corner seed failed for event_id=%s: %s", result.event_id, exc
                )
    return result
