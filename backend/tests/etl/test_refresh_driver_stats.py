"""driver_stats semantics, tested on hand-built results across session types.

The old aggregation counted every session: a practice or qualifying P1 was a
"win", sprint and race points were mixed with practice rows, and practice-only
reserve drivers appeared in the standings. One weekend here exercises each rule:

    session   ALO        BOT        PIA                  RES (reserve)
    FP1       -          P2         -                    P1
    Q         P1 (pole)  P2         P3                   -
    S         P2  7pt    P1  8pt    P3  6pt              -
    R         P1 25pt    P2 18pt    DNF (unclassified)   -
"""

from __future__ import annotations

from decimal import Decimal

import sqlalchemy as sa

from app.etl import refresh_driver_stats


def _seed_weekend(engine: sa.Engine) -> dict[str, int]:
    with engine.begin() as c:
        def one(sql: str, **params) -> int:
            return int(c.execute(sa.text(sql), params).scalar_one())

        season = one("INSERT INTO seasons (year) VALUES (2099) RETURNING id")
        old_season = one("INSERT INTO seasons (year) VALUES (2098) RETURNING id")
        circuit = one("INSERT INTO circuits (name) VALUES ('Test Circuit') RETURNING id")
        event = one(
            "INSERT INTO events (season_id, circuit_id, round, name) "
            "VALUES (:s, :c, 1, 'Test Grand Prix') RETURNING id",
            s=season, c=circuit,
        )
        sessions = {
            t: one(
                "INSERT INTO sessions (event_id, type) VALUES (:e, CAST(:t AS session_type)) "
                "RETURNING id",
                e=event, t=t,
            )
            for t in ("FP1", "Q", "S", "R")
        }
        drivers = {
            code: one(
                "INSERT INTO drivers (code, full_name) VALUES (:code, :name) RETURNING id",
                code=code, name=f"Driver {code}",
            )
            for code in ("ALO", "BOT", "PIA", "RES")
        }
        results = [
            ("FP1", "RES", 1, 0, "Finished"),
            ("FP1", "BOT", 2, 0, "Finished"),
            ("Q", "ALO", 1, 0, "Finished"),
            ("Q", "BOT", 2, 0, "Finished"),
            ("Q", "PIA", 3, 0, "Finished"),
            ("S", "BOT", 1, 8, "Finished"),
            ("S", "ALO", 2, 7, "Finished"),
            ("S", "PIA", 3, 6, "Finished"),
            ("R", "ALO", 1, 25, "Finished"),
            ("R", "BOT", 2, 18, "Finished"),
            ("R", "PIA", None, 0, "DNF"),
        ]
        for stype, code, position, points, status in results:
            c.execute(
                sa.text(
                    "INSERT INTO race_results (session_id, driver_id, position, points, status) "
                    "VALUES (:s, :d, :p, :pts, :st)"
                ),
                {"s": sessions[stype], "d": drivers[code], "p": position,
                 "pts": points, "st": status},
            )
        # Stale rows from the old aggregation: the reserve in 2099 (must go) and
        # in 2098 (another season — must survive a 2099-only refresh).
        for season_id in (season, old_season):
            c.execute(
                sa.text(
                    "INSERT INTO driver_stats "
                    "(driver_id, season_id, wins, podiums, poles, dnfs, points, updated_at) "
                    "VALUES (:d, :s, 1, 1, 0, 0, 0, now())"
                ),
                {"d": drivers["RES"], "s": season_id},
            )
    return {"season": season, "old_season": old_season, **drivers}


def _stats(engine: sa.Engine, season_id: int) -> dict[str, tuple]:
    with engine.connect() as c:
        rows = c.execute(
            sa.text(
                "SELECT d.code, ds.wins, ds.podiums, ds.poles, ds.dnfs, ds.points, ds.avg_finish "
                "FROM driver_stats ds JOIN drivers d ON d.id = ds.driver_id "
                "WHERE ds.season_id = :s"
            ),
            {"s": season_id},
        ).all()
    return {r[0]: tuple(r[1:]) for r in rows}


def test_stats_follow_f1_counting_rules(clean_db: sa.Engine) -> None:
    ids = _seed_weekend(clean_db)
    res = refresh_driver_stats.run(season_year=2099)
    assert res.rows_affected == 3

    stats = _stats(clean_db, ids["season"])
    #                 wins podiums poles dnfs points            avg_finish
    assert stats["ALO"] == (1, 1, 1, 0, Decimal("32.00"), Decimal("1.00"))
    # A sprint win and an FP1 P2 are not race wins; points are sprint + race.
    assert stats["BOT"] == (0, 1, 0, 0, Decimal("26.00"), Decimal("2.00"))
    # Race DNF counted; unclassified, so no race finishing position to average.
    assert stats["PIA"] == (0, 0, 0, 1, Decimal("6.00"), None)


def test_practice_only_driver_has_no_row_and_stale_row_is_removed(clean_db: sa.Engine) -> None:
    ids = _seed_weekend(clean_db)
    refresh_driver_stats.run(season_year=2099)
    assert "RES" not in _stats(clean_db, ids["season"])
    # The refresh was scoped to 2099; other seasons' rows are left alone.
    assert "RES" in _stats(clean_db, ids["old_season"])


def test_all_seasons_refresh_removes_every_stale_row(clean_db: sa.Engine) -> None:
    ids = _seed_weekend(clean_db)
    refresh_driver_stats.run(season_year=None)
    assert "RES" not in _stats(clean_db, ids["old_season"])
    assert set(_stats(clean_db, ids["season"])) == {"ALO", "BOT", "PIA"}


def test_refresh_is_idempotent(clean_db: sa.Engine) -> None:
    ids = _seed_weekend(clean_db)
    refresh_driver_stats.run(season_year=2099)
    first = _stats(clean_db, ids["season"])
    refresh_driver_stats.run(season_year=2099)
    assert _stats(clean_db, ids["season"]) == first
