"""Write the golden fixtures for the Rust race_engine crate.

Runs the Python ``src/race_engine.py`` on a synthetic, seeded race and saves
inputs and outputs as JSON for ``rust/crates/race_engine/tests/golden.rs``.

The race (no OpenF1 data is fetched): 20 drivers over 52 laps with fuel burn,
tyre wear, one or two pit stops each (pit-out laps flagged), a three-lap
safety car, a retirement on lap 23, a lapped car, lap 1 without a time (as
OpenF1 leaves it), a few more missing times and missing rows, and position
reports whenever the running order changes. It is fed to Python in several
shapes, because the code takes different paths depending on which columns it
gets:

* ``openf1``: laps with ``date_start`` and time-stamped positions, as OpenF1
  returns them (positions can't be mapped to laps: laps have no ``date``);
* ``timed_positions``: laps also carry their completion ``date``, so positions
  are matched to laps by time (``merge_asof``);
* ``lap_positions``: one position row per completed lap (``lap_number``);
* ``no_timestamps``: no ``date_start``, so ``lap_end_times`` falls back to
  summing durations;
* ``minimal``: the 3-driver, 5-lap race from ``tests/conftest.py``;
* ``edge``: duplicated and missing rows, a lap 0, a driver with no times;
* ``empty``.

Lap times are made unique within each lap and medians unique across drivers:
Python sorts those with an unstable sort, so ties could come out in either
order and the expected output wouldn't be well defined.

Usage, from the repository root (needs numpy and pandas):

    python rust/scripts/golden_race_engine.py            # rewrite the fixtures
    python rust/scripts/golden_race_engine.py --check    # fail if they are stale
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden_io import REPO, write_or_check  # noqa: E402

sys.path.insert(0, str(REPO))
from src.race_engine import (  # noqa: E402
    RaceAnalyser,
    compute_pace_summary,
    detect_undercut_windows,
    lap_end_times,
    project_finishing_order,
    rolling_pace,
    stint_degradation,
)

OUT = REPO / "rust" / "crates" / "race_engine" / "tests" / "golden" / "race_engine.json"

T0_US = 1_773_500_400_000_000  # 2026-03-14T15:00:00Z
DRIVERS = [1, 4, 81, 16, 44, 63, 12, 55, 23, 14, 18, 10, 31, 27, 87, 30, 6, 22, 43, 5]
N_LAPS = 52
SC_LAPS = (30, 31, 32)
DNF_DRIVER, DNF_AFTER = 18, 23
LAPPED_DRIVER = 43


# ---------------------------------------------------------------------------
# The synthetic race
# ---------------------------------------------------------------------------

def synthetic_race(seed: int = 2026):
    rng = np.random.default_rng(seed)
    laps, stints, truth = [], [], {}
    wear = {"SOFT": 0.055, "MEDIUM": 0.035, "HARD": 0.022}
    for rank, drv in enumerate(DRIVERS):
        pace = 81.6 + 0.11 * rank + rng.normal(0, 0.08)
        n_stops = 1 if rng.random() < 0.6 else 2
        pit_laps = sorted(rng.choice(np.arange(14, 41), n_stops, replace=False).tolist())
        compounds = list(rng.choice(["SOFT", "MEDIUM", "HARD"], n_stops + 1))
        starts = [1, *pit_laps]
        ends = [p - 1 for p in pit_laps] + [N_LAPS]
        start_ages = [int(rng.choice([0, 0, 3])) for _ in starts]
        last_lap = DNF_AFTER if drv == DNF_DRIVER else (N_LAPS - 1 if drv == LAPPED_DRIVER else N_LAPS)
        for k, (s, e) in enumerate(zip(starts, ends)):
            if s > last_lap:
                break
            stints.append({
                "driver_number": drv, "stint_number": k + 1, "compound": str(compounds[k]),
                "tyre_age_at_start": start_ages[k], "lap_start": s, "lap_end": min(e, last_lap),
            })
        t = 0.32 * rank  # grid slot behind the leader
        for lap in range(1, last_lap + 1):
            k = sum(lap >= p for p in pit_laps)
            age = lap - starts[k] + start_ages[k]  # k = stint index
            true = pace + 6.0 * (lap == 1) - 0.045 * lap + wear[str(compounds[k])] * age + rng.normal(0, 0.22)
            if lap in pit_laps:
                true += 19.5  # pit stop on the out-lap
            if lap + 1 in pit_laps:
                true += 2.5   # in-lap
            if lap in SC_LAPS:
                true *= 1.42
            true = round(true, 3)
            truth[(drv, lap)] = (t, true, age)
            laps.append({
                "driver_number": drv, "lap_number": lap, "lap_duration": true,
                "is_pit_out_lap": lap in pit_laps,
                "date_start_us": T0_US + round((t + rng.uniform(0.0, 0.2)) * 1e6),
                "date_us": T0_US + round((t + true) * 1e6),
                "tyre_age": float(age),
            })
            t += true

    # Make every lap time unique within its lap (see the module docstring).
    by_lap: dict[int, set] = {}
    for row in laps:
        seen = by_lap.setdefault(row["lap_number"], set())
        while row["lap_duration"] in seen:
            row["lap_duration"] = round(row["lap_duration"] + 0.001, 3)
        seen.add(row["lap_duration"])

    # OpenF1 gaps: lap 1 untimed, a few more untimed laps, a few rows missing,
    # a pit-out flag left empty, a tyre age left empty.
    for row in laps:
        if row["lap_number"] == 1:
            row["lap_duration"] = None
    for i in rng.choice(len(laps), 7, replace=False):
        laps[i]["lap_duration"] = None
    for i in rng.choice(len(laps), 4, replace=False):
        laps[i]["is_pit_out_lap"] = None
    for i in rng.choice(len(laps), 5, replace=False):
        laps[i]["tyre_age"] = None
    drop = set(rng.choice(len(laps), 4, replace=False).tolist())
    laps = [row for i, row in enumerate(laps) if i not in drop]

    # Position reports whenever the running order changes at a lap end.
    order_prev: dict[int, int] = {}
    positions, lap_positions = [], []
    for lap in range(1, N_LAPS + 1):
        done = sorted((truth[(d, lap)][0] + truth[(d, lap)][1], d) for d in DRIVERS if (d, lap) in truth)
        for pos, (end, d) in enumerate(done, 1):
            date_us = T0_US + round((end + 0.35 + 0.001 * pos) * 1e6)
            lap_positions.append({"driver_number": d, "lap_number": lap, "position": pos, "date_us": date_us})
            if order_prev.get(d) != pos:
                positions.append({"driver_number": d, "position": pos, "date_us": date_us})
                order_prev[d] = pos
    grid = [{"driver_number": d, "position": i + 1, "date_us": T0_US - 60_000_000 + i} for i, d in enumerate(DRIVERS)]
    return laps, stints, grid + positions, lap_positions


def minimal_race():
    """tests/conftest.py's minimal_laps / minimal_stints / minimal_position."""
    base = 1_775_451_600_000_000  # 2026-04-06T05:00:00Z
    laps, positions = [], []
    for drv, pace in {1: 90.0, 2: 91.0, 3: 92.0}.items():
        cumulative = 0.0
        for lap in range(1, 6):
            lap_time = pace + lap * 0.1
            cumulative += lap_time
            date_us = base + int(pd.Timedelta(seconds=cumulative).value // 1000)
            laps.append({"driver_number": drv, "lap_number": lap, "lap_duration": lap_time,
                         "is_pit_out_lap": False, "date_us": date_us})
            positions.append({"driver_number": drv, "position": drv, "date_us": date_us})
    stints = [
        {"driver_number": 1, "stint_number": 1, "compound": "SOFT", "tyre_age_at_start": 0, "lap_start": 1, "lap_end": 5},
        {"driver_number": 2, "stint_number": 1, "compound": "MEDIUM", "tyre_age_at_start": 0, "lap_start": 1, "lap_end": 3},
        {"driver_number": 2, "stint_number": 2, "compound": "HARD", "tyre_age_at_start": 0, "lap_start": 4, "lap_end": 5},
        {"driver_number": 3, "stint_number": 1, "compound": "HARD", "tyre_age_at_start": 0, "lap_start": 1, "lap_end": 5},
    ]
    return laps, stints, positions


def edge_race():
    """Small hand-made race with the awkward rows lap_end_times must survive."""
    s = 1_773_500_400_000_000
    rows = [
        # driver 7: a duplicated lap 2 whose second copy has no time
        (7, 1, 95.0, s), (7, 2, 91.0, s + 95_100_000), (7, 2, None, s + 95_100_000), (7, 3, 90.5, None),
        (7, 4, None, s + 276_700_000), (7, 5, 90.8, s + 367_000_000),
        # driver 8: lap 0 (ignored), lap 2 missing entirely, a non-positive time
        (8, 0, 80.0, s), (8, 1, 96.2, s + 200_000), (8, 3, 91.4, s + 279_000_000), (8, 4, -1.0, s + 370_000_000),
        (8, 5, 90.1, s + 461_000_000),
        # driver 9: never timed
        (9, 1, None, s + 400_000), (9, 2, None, None),
        # driver 3: only an early lap, then gone
        (3, 1, 97.0, s + 600_000),
    ]
    laps = [{"driver_number": d, "lap_number": n, "lap_duration": t, "is_pit_out_lap": False,
             "date_start_us": ds} for d, n, t, ds in rows]
    stints = [
        {"driver_number": 7, "stint_number": 2, "compound": "HARD", "tyre_age_at_start": 1, "lap_start": 3, "lap_end": 5},
        {"driver_number": 7, "stint_number": 1, "compound": "SOFT", "tyre_age_at_start": 0, "lap_start": 1, "lap_end": 2},
        {"driver_number": 8, "stint_number": 1, "compound": None, "tyre_age_at_start": 2, "lap_start": 1, "lap_end": None},
    ]
    positions = [
        {"driver_number": 7, "lap_number": 2, "position": 2, "date_us": s + 1},
        {"driver_number": 7, "lap_number": 2, "position": 1, "date_us": s + 2},
        {"driver_number": 8, "lap_number": 2, "position": 2, "date_us": s + 3},
        {"driver_number": 8, "lap_number": 3, "position": None, "date_us": s + 4},
        {"driver_number": 8, "lap_number": 4, "position": 1, "date_us": s + 5},
        {"driver_number": 7, "lap_number": 4, "position": 2, "date_us": s + 6},
    ]
    return laps, stints, positions


# ---------------------------------------------------------------------------
# Frames and JSON
# ---------------------------------------------------------------------------

def ts(micros):
    return pd.to_datetime(pd.Series(micros, dtype="float64"), unit="us", utc=True)


def laps_frame(rows: list[dict], columns: list[str]) -> pd.DataFrame:
    df = pd.DataFrame({
        "driver_number": [r["driver_number"] for r in rows],
        "lap_number": [r["lap_number"] for r in rows],
        "lap_duration": [np.nan if r["lap_duration"] is None else r["lap_duration"] for r in rows],
    })
    if "is_pit_out_lap" in columns:
        df["is_pit_out_lap"] = pd.Series([r.get("is_pit_out_lap") for r in rows], dtype=object)
    if "date_start" in columns:
        df["date_start"] = ts([r.get("date_start_us") for r in rows])
    if "date" in columns:
        df["date"] = ts([r.get("date_us") for r in rows])
    if "tyre_age" in columns:
        df["tyre_age"] = [np.nan if r.get("tyre_age") is None else r["tyre_age"] for r in rows]
    return df


def stints_frame(rows: list[dict]) -> pd.DataFrame:
    cols = ["driver_number", "stint_number", "compound", "tyre_age_at_start", "lap_start", "lap_end"]
    return pd.DataFrame(rows, columns=cols)


def position_frame(rows: list[dict], with_lap: bool) -> pd.DataFrame:
    df = pd.DataFrame({
        "driver_number": [r["driver_number"] for r in rows],
        "position": [np.nan if r["position"] is None else r["position"] for r in rows],
        "date": ts([r["date_us"] for r in rows]),
    })
    if with_lap:
        df["lap_number"] = [r["lap_number"] for r in rows]
    return df


def jnum(x):
    """A number for JSON: NaN and infinities become strings."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    if math.isnan(x):
        return "nan"
    if math.isinf(x):
        return "inf" if x > 0 else "-inf"
    return x


def grid_json(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"laps": [], "drivers": [], "values": []}
    return {
        "laps": [int(v) for v in df.index],
        "drivers": [int(v) for v in df.columns],
        "values": [[jnum(v) for v in row] for row in df.to_numpy(dtype=float)],
    }


def records_json(df: pd.DataFrame, columns: list[str]) -> list[dict]:
    out = []
    for row in df.to_dict(orient="records"):
        rec = {}
        for c in columns:
            v = row.get(c)
            rec[c] = v if isinstance(v, str) else (None if v is None or (isinstance(v, float) and math.isnan(v) and c == "compound") else jnum(v))
        out.append(rec)
    return out


def dicts_json(items: list[dict]) -> list[dict]:
    return [{k: (v if isinstance(v, str) else jnum(v)) for k, v in item.items()} for item in items]


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

PACE_COLS = ["driver_number", "mean_pace", "median_pace", "std_pace", "fastest_lap", "lap_count"]
DEG_COLS = ["driver_number", "stint_number", "compound", "laps_in_stint", "deg_per_lap", "mean_pace"]


def analyse(name, data, data_id, lap_cols, pos_key) -> dict:
    lap_rows, stint_rows, pos_rows = data["laps"], data["stints"], data[pos_key]
    pos_with_lap = pos_key == "lap_positions"
    laps = laps_frame(lap_rows, lap_cols)
    stints = stints_frame(stint_rows)
    position = position_frame(pos_rows, pos_with_lap)
    ra = RaceAnalyser(laps, stints, position)

    pace = ra.pace_summary().reset_index()
    medians = pace["median_pace"].tolist()
    assert len(set(medians)) == len(medians), f"{name}: tied medians"

    outputs = {
        "rolling_pace_5": grid_json(ra.rolling_pace(5)),
        "rolling_pace_1": grid_json(ra.rolling_pace(1)),
        "gap_to_leader": grid_json(ra.gap_to_leader()),
        "undercuts_3": dicts_json(ra.detect_undercuts(3)),
        "undercuts_1": dicts_json(ra.detect_undercuts(1)),
        "projection_10_5": dicts_json(ra.project_finishing_order(10, 5)),
        "projection_0_3": dicts_json(ra.project_finishing_order(0, 3)),
        "projection_30_5": dicts_json(ra.project_finishing_order(30, 5)),
        "tyre_degradation": records_json(ra.tyre_degradation(), DEG_COLS),
        "pace_summary": records_json(pace, PACE_COLS),
        "clean_laps": [[int(d), int(n)] for d, n in zip(ra._clean["driver_number"], ra._clean["lap_number"])],
    }
    return {"name": name, "data": data_id, "lap_columns": lap_cols, "positions": pos_key, "outputs": outputs}


def standalone(name, data, data_id, with_projection=True) -> dict:
    lap_rows, stint_rows = data["laps"], data["stints"]
    cols = ["is_pit_out_lap", "date_start", "tyre_age"]
    laps = laps_frame(lap_rows, cols)
    stints = stints_frame(stint_rows)

    pace = compute_pace_summary(laps).reset_index()
    assert pace["median_pace"].is_unique, f"{name}: tied medians"
    rp = rolling_pace(laps, 5)
    rp3 = rolling_pace(laps, 3)
    out = {
        "pace_summary": records_json(pace, PACE_COLS),
        "rolling_pace_5": [[int(d), int(n), jnum(v)] for d, n, v in zip(rp["driver_number"], rp["lap_number"], rp["rolling_pace"])],
        "rolling_pace_3": [[int(d), int(n), jnum(v)] for d, n, v in zip(rp3["driver_number"], rp3["lap_number"], rp3["rolling_pace"])],
        "stint_degradation": records_json(stint_degradation(laps, stints), DEG_COLS),
        "undercut_windows": records_json(detect_undercut_windows(laps, stints, 1.5),
                                         ["driver_number", "target_driver", "lap_number", "pace_delta", "tyre_age_delta"]),
        "undercut_windows_no_tyre_age": records_json(detect_undercut_windows(laps.drop(columns=["tyre_age"]), stints, 1.5),
                                                     ["driver_number", "target_driver", "lap_number", "pace_delta", "tyre_age_delta"]),
        "lap_end_times": grid_json(lap_end_times(laps)),
        "lap_end_times_no_dates": grid_json(lap_end_times(laps.drop(columns=["date_start"]))),
    }
    if with_projection:
        proj = project_finishing_order(laps, pd.DataFrame(), 58, 5)
        assert proj["projected_total"].is_unique, f"{name}: tied projections"
        out["projection_58_5"] = records_json(proj, ["driver_number", "laps_completed", "recent_pace",
                                                     "projected_remaining", "projected_total", "projected_position"])
    return {"name": name, "data": data_id, "outputs": out}


def build() -> dict:
    laps, stints, positions, lap_positions = synthetic_race()
    m_laps, m_stints, m_positions = minimal_race()
    e_laps, e_stints, e_positions = edge_race()
    # Each race's rows are stored once; cases name the race and which columns
    # of it they use.
    data = {
        "race": {"laps": laps, "stints": stints, "positions": positions, "lap_positions": lap_positions},
        "minimal": {"laps": m_laps, "stints": m_stints, "positions": m_positions, "lap_positions": []},
        "edge": {"laps": e_laps, "stints": e_stints, "positions": [], "lap_positions": e_positions},
        "empty": {"laps": [], "stints": [], "positions": [], "lap_positions": []},
    }

    analyser_cases = [
        analyse("openf1", data["race"], "race", ["is_pit_out_lap", "date_start"], "positions"),
        analyse("timed_positions", data["race"], "race", ["is_pit_out_lap", "date_start", "date"], "positions"),
        analyse("lap_positions", data["race"], "race", ["is_pit_out_lap", "date_start"], "lap_positions"),
        analyse("no_timestamps", data["race"], "race", ["is_pit_out_lap", "date"], "positions"),
        analyse("minimal", data["minimal"], "minimal", ["is_pit_out_lap", "date"], "positions"),
        analyse("edge", data["edge"], "edge", ["is_pit_out_lap", "date_start"], "lap_positions"),
        analyse("empty", data["empty"], "empty", ["is_pit_out_lap"], "positions"),
    ]
    standalone_cases = [
        standalone("race", data["race"], "race"),
        standalone("edge", data["edge"], "edge"),
    ]
    return {"data": data, "analyser_cases": analyser_cases, "standalone_cases": standalone_cases}


if __name__ == "__main__":
    raise SystemExit(write_or_check(OUT, build(), "golden_race_engine.py", __doc__.splitlines()[0]))
