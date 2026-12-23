"""Write the golden fixtures for the Rust lap_alignment crate.

Runs the Python ``src/lap_alignment.py`` on a fixed set of sample laps and
saves the inputs together with Python's outputs as JSON. The Rust tests in
``rust/crates/lap_alignment/tests/golden.rs`` read that file, run the Rust port
on the same inputs and check the outputs match.

The sample laps are synthetic (OpenF1 is not fetched): a made-up circuit with
straights and slow corners, sampled the way OpenF1's car_data is (~3.7 Hz,
jittered, with occasional ~1.2 s gaps, whole km/h), plus edge cases taken from
the Python unit tests (stops, duplicate and missing timestamps, NaN values,
inconsistent sector data). Everything is seeded, so reruns give the same file.

Usage, from the repository root (needs numpy and pandas):

    python rust/scripts/generate_golden.py            # rewrite the fixtures
    python rust/scripts/generate_golden.py --check    # fail if they are stale
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.lap_alignment import lap_positions, refine_lap_start, resample_lap, resample_laps  # noqa: E402

OUT = REPO / "rust" / "crates" / "lap_alignment" / "tests" / "golden" / "lap_alignment.json"

T0_US = 1_772_863_200_000_000  # 2026-03-07T06:00:00Z, AUS 2026 qualifying day
ALBERT_PARK_SECTORS = [0.3295, 0.5969]  # data/circuits.json
CHANNELS = ["speed", "throttle", "brake", "rpm", "n_gear"]


# ---------------------------------------------------------------------------
# Synthetic telemetry
# ---------------------------------------------------------------------------

def speed_profile(rng: np.random.Generator, n_corners: int) -> callable:
    """A speed trace in m/s as a function of seconds since the first line
    crossing, repeating every lap: straights near 85 m/s with dips to slow
    corners. Smooth, so it integrates cleanly."""
    centres = np.sort(rng.uniform(0.05, 0.95, n_corners))
    depths = rng.uniform(25.0, 60.0, n_corners)
    widths = rng.uniform(0.012, 0.03, n_corners)

    def speed(t: np.ndarray, lap_time: float) -> np.ndarray:
        phase = (np.asarray(t, dtype=float) / lap_time) % 1.0
        v = np.full_like(phase, 86.0)
        for c, d, w in zip(centres, depths, widths):
            gap = np.minimum(np.abs(phase - c), 1.0 - np.abs(phase - c))
            v -= d * np.exp(-0.5 * (gap / w) ** 2)
        return v

    return speed


def sample_times(rng: np.random.Generator, start: float, end: float) -> np.ndarray:
    """OpenF1-like sample times: ~0.27 s apart with jitter, occasional ~1.2 s gaps."""
    times, t = [], start + rng.uniform(0.0, 0.27)
    while t < end:
        times.append(t)
        t += 1.2 if rng.random() < 0.03 else min(max(rng.normal(0.27, 0.04), 0.12), 0.45)
    return np.round(np.array(times), 3)  # whole milliseconds


def true_distance(speed, lap_time: float, t: np.ndarray) -> np.ndarray:
    """Distance covered since the first crossing, on a fine grid (the 'truth'
    the official sector times come from)."""
    fine = np.linspace(0.0, float(np.max(t)), 200_001)
    d = np.concatenate([[0.0], np.cumsum(0.5 * (speed(fine[1:], lap_time) + speed(fine[:-1], lap_time)) * np.diff(fine))])
    return np.interp(t, fine, d)


def driver_run(rng: np.random.Generator, n_laps: int, lap_time: float, n_corners: int = 9):
    """A run of back-to-back laps: telemetry, OpenF1-style laps rows and
    official sector times."""
    speed = speed_profile(rng, n_corners)
    durations = np.round(lap_time + rng.normal(0.0, 0.35, n_laps), 3)
    crossings = np.concatenate([[0.0], np.cumsum(durations)])
    times = sample_times(rng, -3.0, crossings[-1] + 3.0)
    kmh = np.round(speed(times, lap_time) * 3.6)  # OpenF1 speed is whole km/h

    # Official sectors: when the true distance passes each sector line.
    fine_t = np.linspace(0.0, crossings[-1], 400_001)
    fine_d = true_distance(speed, lap_time, fine_t)
    sectors = []
    for k in range(n_laps):
        d0 = np.interp(crossings[k], fine_t, fine_d)
        d1 = np.interp(crossings[k + 1], fine_t, fine_d)
        lines = [np.interp(d0 + f * (d1 - d0), fine_d, fine_t) - crossings[k] for f in ALBERT_PARK_SECTORS]
        s1 = round(lines[0], 3)
        s2 = round(lines[1] - lines[0], 3)
        sectors.append([s1, s2, round(durations[k] - s1 - s2, 3)])

    latencies = rng.uniform(0.0, 0.24, n_laps)  # OpenF1 date_start trails the line
    laps = [
        {"lap_number": k + 1, "date_start_s": round(crossings[k] + latencies[k], 3), "lap_duration": float(durations[k])}
        for k in range(n_laps)
    ]
    car = {
        "t": times,
        "speed": kmh,
        "throttle": np.clip(np.round((kmh - 120) / 1.8), 0, 100),
        "brake": np.where(np.diff(kmh, append=kmh[-1]) < -4, 100.0, 0.0),
        "rpm": np.round(4000 + kmh * 35 + rng.normal(0, 60, len(kmh))),
        "n_gear": np.clip(np.round(kmh / 42), 1, 8),
    }
    return car, laps, sectors, crossings


# ---------------------------------------------------------------------------
# JSON helpers (NaN becomes null; timestamps are integer microseconds)
# ---------------------------------------------------------------------------

def jfloat(x):
    x = float(x)
    return None if math.isnan(x) else x


def jlist(a):
    return [jfloat(x) for x in np.asarray(a, dtype=float)]


def us(seconds: float) -> int:
    return T0_US + int(round(seconds * 1e6))


def to_ts(micros):
    return pd.NaT if micros is None else pd.Timestamp(micros, unit="us", tz="UTC")


def car_frame(car_json: dict) -> pd.DataFrame:
    df = pd.DataFrame({"date": [to_ts(m) for m in car_json["date_us"]]})
    for name, values in car_json["columns"].items():
        df[name] = [np.nan if v is None else v for v in values]
    return df


def window(car: dict, start: float, end: float, *, drop: tuple[str, ...] = ()) -> dict:
    """car_data between two times (seconds), as fixture JSON."""
    keep = (car["t"] >= start) & (car["t"] <= end)
    return {
        "date_us": [us(t) for t in car["t"][keep]],
        "columns": {k: jlist(v[keep]) for k, v in car.items() if k != "t" and k not in drop},
    }


# Many cases share one lap's telemetry, so each car_data window is stored once
# under "cars" and lap specs refer to it by id.
CARS: dict[str, dict] = {}


def lap_spec(car_json, lap_duration, lap_start_us=None, sector_times=None) -> dict:
    key = json.dumps(car_json, sort_keys=True)
    car_id = next((cid for cid, c in CARS.items() if json.dumps(c, sort_keys=True) == key), None)
    if car_id is None:
        car_id = f"car{len(CARS):02d}"
        CARS[car_id] = car_json
    return {"car": car_id, "lap_duration": lap_duration, "lap_start_us": lap_start_us, "sector_times": sector_times}


def py_kwargs(spec: dict) -> dict:
    return {
        "car": car_frame(CARS[spec["car"]]),
        "lap_duration": np.nan if spec["lap_duration"] is None else spec["lap_duration"],
        "lap_start": None if spec["lap_start_us"] is None else to_ts(spec["lap_start_us"]),
        "sector_times": spec["sector_times"],
    }


def lap_output(result: dict | None, channels: list[str]) -> dict | None:
    if result is None:
        return None
    return {
        "cumtime": jlist(result["cumtime"]),
        "channels": {c: jlist(result[c]) for c in channels},
        "sector_anchored": bool(result["sector_anchored"]),
    }


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------

def refine_case(name: str, laps: list[dict]) -> dict:
    rows = [
        {
            "lap_number": lap["lap_number"],
            "date_start_us": None if lap.get("date_start_s") is None else us(lap["date_start_s"]),
            "lap_duration": jfloat(lap["lap_duration"]) if lap.get("lap_duration") is not None else None,
        }
        for lap in laps
    ]
    frame = pd.DataFrame({
        "lap_number": [r["lap_number"] for r in rows],
        "date_start": [to_ts(r["date_start_us"]) for r in rows],
        "lap_duration": [np.nan if r["lap_duration"] is None else r["lap_duration"] for r in rows],
    })
    queries = []
    for n in sorted({r["lap_number"] for r in rows} | {max(r["lap_number"] for r in rows) + 1}):
        got = refine_lap_start(frame, n)
        queries.append({"lap_number": n, "expected_us": None if got is None else int(got.value // 1000)})
    return {"name": name, "laps": rows, "queries": queries}


def single_case(name: str, spec: dict, *, n_points: int = 120, channels=CHANNELS, fractions=ALBERT_PARK_SECTORS) -> dict:
    kw = py_kwargs(spec)
    pos = lap_positions(
        kw["car"]["date"] if "date" in kw["car"] else pd.Series([], dtype="datetime64[ns, UTC]"),
        kw["car"]["speed"] if "speed" in kw["car"] else [],
        lap_duration=kw["lap_duration"], lap_start=kw["lap_start"],
        sector_times=kw["sector_times"], sector_fractions=fractions,
    )
    res = resample_lap(
        kw["car"], n_points=n_points, channels=channels, lap_duration=kw["lap_duration"],
        lap_start=kw["lap_start"], sector_times=kw["sector_times"], sector_fractions=fractions,
    )
    positions = None if pos is None else {
        "sample_frac": jlist(pos.sample_frac),
        "knot_frac": jlist(pos.knot_frac),
        "knot_time": jlist(pos.knot_time),
        "sector_anchored": bool(pos.sector_anchored),
    }
    return {
        "name": name, "lap": spec, "sector_fractions": fractions, "n_points": n_points,
        "channels": list(channels), "positions": positions, "resampled": lap_output(res, list(channels)),
    }


def group_case(name: str, specs: list[dict], *, n_points: int = 80, channels=CHANNELS, fractions=ALBERT_PARK_SECTORS) -> dict:
    results = resample_laps([py_kwargs(s) for s in specs], n_points=n_points, channels=channels, sector_fractions=fractions)
    return {
        "name": name, "laps": specs, "sector_fractions": fractions, "n_points": n_points,
        "channels": list(channels), "expected": [lap_output(r, list(channels)) for r in results],
    }


def build() -> dict:
    CARS.clear()
    rng = np.random.default_rng(20261223)
    refine_cases, single_cases, group_cases = [], [], []

    # A qualifying-like run of 4 laps around a ~79 s circuit.
    car, laps, sectors, crossings = driver_run(rng, 4, 79.0)
    refine_cases.append(refine_case("quali_run_back_to_back", laps))
    frame = pd.DataFrame({
        "lap_number": [lap["lap_number"] for lap in laps],
        "date_start": [to_ts(us(lap["date_start_s"])) for lap in laps],
        "lap_duration": [lap["lap_duration"] for lap in laps],
    })
    refined = [int(refine_lap_start(frame, lap["lap_number"]).value // 1000) for lap in laps]

    specs = []
    for k, lap in enumerate(laps):
        start, dur = lap["date_start_s"], lap["lap_duration"]
        # Fetch window as the backend does it: from date_start, with a buffer after.
        cj = window(car, start, start + dur + 2.0)
        spec = lap_spec(cj, dur, refined[k], sectors[k])
        specs.append(spec)
        single_cases.append(single_case(f"quali_lap{k + 1}_anchored", spec))
    single_cases.append(single_case("quali_lap2_no_sectors", lap_spec(CARS[specs[1]["car"]], laps[1]["lap_duration"], refined[1])))
    single_cases.append(single_case("quali_lap3_no_lap_start", lap_spec(CARS[specs[2]["car"]], laps[2]["lap_duration"], None, sectors[2])))
    single_cases.append(single_case("quali_lap1_no_fractions", specs[0], fractions=None))
    bad_sum = [sectors[0][0], sectors[0][1], sectors[0][2] + 0.05]
    single_cases.append(single_case("quali_lap1_sectors_dont_add_up", lap_spec(CARS[specs[0]["car"]], laps[0]["lap_duration"], refined[0], bad_sum)))
    single_cases.append(single_case("quali_lap1_fractions_too_stretched", specs[0], fractions=[0.2, 0.5969]))
    single_cases.append(single_case("quali_lap1_bad_fractions", specs[0], fractions=[0.6, 0.3]))
    single_cases.append(single_case("quali_lap1_zero_sector", lap_spec(CARS[specs[0]["car"]], laps[0]["lap_duration"], refined[0], [0.0, sectors[0][0] + sectors[0][1], sectors[0][2]])))
    # Window with a buffer before the line too, so the start speed is interpolated.
    s0 = refined[0] / 1e6 - T0_US / 1e6
    single_cases.append(single_case("quali_lap1_buffer_both_ends", lap_spec(window(car, s0 - 1.5, s0 + laps[0]["lap_duration"] + 1.5), laps[0]["lap_duration"], refined[0], sectors[0])))
    single_cases.append(single_case("quali_lap1_one_point", specs[0], n_points=1))
    single_cases.append(single_case("quali_lap1_two_points", specs[0], n_points=2))
    single_cases.append(single_case("quali_lap1_fine_grid", specs[0], n_points=1000, channels=["speed"]))
    single_cases.append(single_case("quali_lap1_missing_channel", specs[0], channels=["speed", "drs", "throttle"]))
    single_cases.append(single_case("quali_lap1_no_channels", specs[0], channels=[]))

    group_cases.append(group_case("quali_all_anchored", specs))
    group_cases.append(group_case("quali_mixed_anchoring_falls_back", [specs[0], lap_spec(CARS[specs[1]["car"]], laps[1]["lap_duration"], refined[1], bad_sum)]))
    group_cases.append(group_case("quali_no_fractions", specs[:2], fractions=None))
    group_cases.append(group_case("quali_with_unusable_lap", [specs[0], lap_spec({"date_us": [], "columns": {"speed": []}}, 80.0), specs[1]]))

    # A race-like run (pit stop breaks the chain), refine cases only.
    _, race_laps, _, _ = driver_run(rng, 6, 82.0)
    race_laps[3]["date_start_s"] += 22.0
    refine_cases.append(refine_case("race_run_with_pit_stop", race_laps))
    gaps = [dict(lap) for lap in race_laps]
    gaps[1]["lap_duration"] = None
    gaps[4]["date_start_s"] = None
    refine_cases.append(refine_case("race_run_missing_values", gaps))
    dup = [dict(lap) for lap in race_laps[:4]] + [dict(race_laps[1], date_start_s=race_laps[1]["date_start_s"] + 5.0)]
    refine_cases.append(refine_case("duplicate_lap_number_keeps_first", dup))
    skip = [lap for lap in race_laps if lap["lap_number"] != 3]
    refine_cases.append(refine_case("missing_lap_breaks_chain", skip))
    # Each lap starts 0.45 s before the previous start plus its duration, so the
    # chain adds up to -0.9 s for lap 1 and is clamped to -0.5 s.
    clamp = [
        {"lap_number": 1, "date_start_s": 0.9, "lap_duration": 80.0},
        {"lap_number": 2, "date_start_s": 80.45, "lap_duration": 80.5},
        {"lap_number": 3, "date_start_s": 160.5, "lap_duration": 80.5},
    ]
    refine_cases.append(refine_case("clamped_to_max_link_gap", clamp))

    # Hand-built edge cases on a short 30 s lap.
    L = 30.0
    t = np.round(np.arange(-0.15, L + 0.4, 0.27), 3)
    accel = (50.0 + 2.0 * t) * 3.6
    base = {"t": t, "speed": accel, "throttle": np.linspace(0.0, 100.0, len(t))}
    s_us = us(0.0)
    single_cases.append(single_case("linear_accel_exact", lap_spec(window(base, -1, 99), L, s_us), channels=["speed", "throttle"]))
    single_cases.append(single_case("linear_accel_anchored", lap_spec(window(base, -1, 99), L, s_us, [10.0, 10.0, 10.0]),
                                    channels=["speed"], fractions=[600.0 / 2400.0, 1400.0 / 2400.0]))

    # Samples exactly on the start line, the finish line and a sector line.
    t_exact = np.round(np.concatenate([np.arange(0.0, L + 0.01, 0.5)]), 3)
    exact = {"t": t_exact, "speed": (50.0 + 2.0 * t_exact) * 3.6}
    single_cases.append(single_case("samples_on_the_lines", lap_spec(window(exact, -1, 99), L, s_us, [10.0, 10.0, 10.0]),
                                    channels=["speed"], fractions=[600.0 / 2400.0, 1400.0 / 2400.0]))

    # Car stopped mid lap: repeated fractions, cumtime must not jump back.
    stop = {"t": t, "speed": np.where((t > 12) & (t < 16), 0.0, 180.0), "throttle": np.where((t > 12) & (t < 16), 0.0, 100.0)}
    single_cases.append(single_case("stopped_mid_lap", lap_spec(window(stop, -1, 99), L, s_us), channels=["speed", "throttle"]))

    # Duplicate timestamps, missing timestamps and missing values.
    messy_t = np.concatenate([t[:20], t[19:21], t[21:]])
    messy = {"t": messy_t, "speed": (50.0 + 2.0 * messy_t) * 3.6, "throttle": np.linspace(0, 100, len(messy_t))}
    messy_json = window(messy, -1, 99)
    messy_json["columns"]["speed"][20] = 999.0  # second sample at a repeated time: ignored for speed
    messy_json["date_us"][30] = None
    messy_json["columns"]["speed"][40] = None
    messy_json["columns"]["throttle"][50] = None  # pd.NA-style gap in a channel
    single_cases.append(single_case("messy_samples", lap_spec(messy_json, L, s_us), channels=["speed", "throttle"]))

    # Unusable laps.
    two = window(base, 1.0, 1.3)
    single_cases.append(single_case("too_few_samples", lap_spec(two, L, s_us)))
    single_cases.append(single_case("bad_duration", lap_spec(window(base, -1, 99), 0.0, s_us)))
    single_cases.append(single_case("nan_duration", lap_spec(window(base, -1, 99), None, s_us)))
    single_cases.append(single_case("no_timestamps", lap_spec({"date_us": [None] * 5, "columns": {"speed": [100.0] * 5}}, L)))
    single_cases.append(single_case("all_zero_speed", lap_spec(window({"t": t, "speed": 0.0 * t}, -1, 99), L, s_us)))

    # Randomised laps for breadth: different circuits, lap times and windows.
    for k in range(12):
        lap_time = float(rng.uniform(60.0, 100.0))
        car_r, laps_r, sectors_r, _ = driver_run(rng, 2, lap_time, n_corners=int(rng.integers(5, 14)))
        lap = laps_r[0]
        start = lap["date_start_s"] - (0.0 if k % 2 else float(rng.uniform(0.2, 1.5)))
        spec = lap_spec(
            window(car_r, start, lap["date_start_s"] + lap["lap_duration"] + float(rng.uniform(0.0, 2.0))),
            lap["lap_duration"],
            us(lap["date_start_s"] - float(rng.uniform(0.0, 0.24))) if k % 3 else None,
            sectors_r[0] if k % 4 else None,
        )
        single_cases.append(single_case(f"random_lap_{k:02d}", spec, n_points=int(rng.integers(50, 250)), channels=["speed", "throttle"]))

    return {
        "about": "Inputs and Python outputs for the Rust lap_alignment golden tests. "
                 "Generated by rust/scripts/generate_golden.py; do not edit by hand.",
        "t0_us": T0_US,
        "cars": CARS,
        "refine_cases": refine_cases,
        "single_cases": single_cases,
        "group_cases": group_cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if the committed fixtures are stale")
    args = parser.parse_args()
    text = json.dumps(build(), separators=(",", ":"), allow_nan=False) + "\n"
    if args.check:
        current = OUT.read_text() if OUT.exists() else ""
        if current != text:
            print(f"{OUT.relative_to(REPO)} is stale: run python rust/scripts/generate_golden.py", file=sys.stderr)
            return 1
        print("golden fixtures are up to date")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(f"wrote {OUT.relative_to(REPO)} ({len(text) / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
