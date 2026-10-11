"""
generate_circuits.py — One-off script to build data/circuits.json.

For each F1 Grand Prix in the dashboard dropdown, loads a 2024 race session via
FastF1, extracts the circuit XY outline from the driver with the most completed laps,
resamples to 500 evenly-spaced distance points, and saves to data/circuits.json.

Every entry also carries the venue's F1 ``circuit_key`` and ``locations`` (see
circuit_venues.py), so sessions resolve by venue rather than by GP name. Venues
that aren't on the 2024 calendar are listed in EXTRA_VENUES and keyed by OpenF1's
``circuit_short_name``, because a GP name can move between venues.

Run once (takes ~10–30 minutes due to FastF1 downloads) then commit circuits.json:

    python src/generate_circuits.py

Re-run whenever a new circuit is added to the GP dropdown in app.py or EXTRA_VENUES.
"""

import sys
import json
from pathlib import Path

_expected_venv = Path(__file__).parent.parent / ".venv"
if _expected_venv.exists() and not sys.prefix.startswith(str(_expected_venv)):
    print(
        f"\nERROR: Wrong Python interpreter.\n"
        f"  Running: {sys.executable}\n"
        f"  Expected: {_expected_venv}/bin/python\n\n"
        f"  Activate the venv first:\n"
        f"    source .venv/bin/activate\n"
        f"  Then re-run:\n"
        f"    python src/generate_circuits.py\n",
        file=sys.stderr,
    )
    sys.exit(1)

import fastf1  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

CACHE_DIR = Path(__file__).parent.parent / "data"
OUTPUT_PATH = CACHE_DIR / "circuits.json"
N_CIRCUIT_POINTS = 500  # higher than telemetry N_POINTS for a smoother outline

fastf1.Cache.enable_cache(str(CACHE_DIR))

# All GPs in the app.py dropdown, with the reference year to use.
# 2024 is used for all — it was a full 24-race calendar with stable layouts.
GP_LIST = [
    "Australian Grand Prix",
    "Bahrain Grand Prix",
    "Saudi Arabian Grand Prix",
    "Japanese Grand Prix",
    "Chinese Grand Prix",
    "Miami Grand Prix",
    "Emilia Romagna Grand Prix",
    "Monaco Grand Prix",
    "Canadian Grand Prix",
    "Spanish Grand Prix",
    "Austrian Grand Prix",
    "British Grand Prix",
    "Hungarian Grand Prix",
    "Belgian Grand Prix",
    "Dutch Grand Prix",
    "Italian Grand Prix",
    "Azerbaijan Grand Prix",
    "Singapore Grand Prix",
    "United States Grand Prix",
    "Mexico City Grand Prix",
    "São Paulo Grand Prix",
    "Las Vegas Grand Prix",
    "Qatar Grand Prix",
    "Abu Dhabi Grand Prix",
]

REFERENCE_YEAR = 2024

# Venues that aren't on the 2024 calendar: (key, year, event, expected circuit_key).
# The key is OpenF1's circuit_short_name. The event name is only how FastF1 finds the
# weekend; the expected circuit_key guards against it pointing at another venue.
EXTRA_VENUES: list[tuple[str, int, str, int]] = [
    ("Madring", 2026, "Spanish Grand Prix", 153),
    ("Kuala Lumpur", 2026, "Bahrain Grand Prix", 12),
]


def extract_circuit_xy(
    year: int, gp_name: str, expected_circuit_key: int | None = None, session_type: str = "R"
) -> dict | None:
    """
    Load a session (the race by default) and extract the circuit XY outline.

    Returns {"x": [...], "y": [...], "circuit_key": int, "locations": [...]} (plus
    "sector_fractions" when available) with N_CIRCUIT_POINTS x/y values each, or None
    if the session cannot be loaded, telemetry is unavailable, or its circuit_key
    isn't ``expected_circuit_key``, or the chosen lap's timing is out of step with
    its telemetry (FastF1's lap start times were ~20 s early for the 2026 Kuala
    Lumpur race, which shifts the outline's start and the sector lines).
    """
    print(f"  Loading {year} {gp_name} [{session_type}] ...", end="", flush=True)
    try:
        session = fastf1.get_session(year, gp_name, session_type)
        session.load(telemetry=True, laps=True, weather=False)
    except Exception as exc:
        print(f" FAILED ({exc})")
        return None

    circuit_key = int(session.session_info["Meeting"]["Circuit"]["Key"])
    if expected_circuit_key is not None and circuit_key != expected_circuit_key:
        print(f" FAILED (circuit_key {circuit_key}, expected {expected_circuit_key})")
        return None

    laps = session.laps
    if laps is None or laps.empty:
        print(" FAILED (no laps)")
        return None

    # Pick the driver who completed the most laps — most likely to have a clean full circuit
    driver_lap_counts = laps.groupby("Driver")["LapNumber"].count()
    if driver_lap_counts.empty:
        print(" FAILED (no drivers)")
        return None
    best_driver = driver_lap_counts.idxmax()

    # Use that driver's fastest lap for a clean, representative circuit trace
    driver_laps = laps.pick_drivers(best_driver).pick_quicklaps()
    if driver_laps.empty:
        print(" FAILED (no quick laps)")
        return None

    fastest_lap = driver_laps.sort_values("LapTime").iloc[0]

    # Guard: the lap's start (which get_telemetry slices on) must agree with its sector
    # session times. Skipped when any of the values is missing.
    timing_vals = [
        fastest_lap[c]
        for c in ("LapStartTime", "Sector1SessionTime", "Sector2SessionTime", "Sector1Time", "Sector2Time")
    ]
    if all(pd.notna(v) for v in timing_vals):
        start, s1_end, s2_end, s1_dur, s2_dur = timing_vals
        off1 = abs(((s1_end - start) - s1_dur).total_seconds())
        off2 = abs(((s2_end - start) - (s1_dur + s2_dur)).total_seconds())
        if max(off1, off2) > 0.5:
            print(f" FAILED (lap timing {max(off1, off2):.2f}s out of step with telemetry)")
            return None
    try:
        tel = fastest_lap.get_telemetry().add_distance()
    except Exception as exc:
        print(f" FAILED (telemetry: {exc})")
        return None

    if tel.empty or "X" not in tel.columns or "Y" not in tel.columns:
        print(" FAILED (no X/Y in telemetry)")
        return None

    dist = tel["Distance"].to_numpy(dtype=float)
    x_raw = tel["X"].to_numpy(dtype=float)
    y_raw = tel["Y"].to_numpy(dtype=float)

    dist_grid = np.linspace(dist[0], dist[-1], N_CIRCUIT_POINTS)
    x_out = np.interp(dist_grid, dist, x_raw)
    y_out = np.interp(dist_grid, dist, y_raw)

    # Extract sector boundary fractions (distance fraction 0-1 at end of S1 and S2)
    sector_fracs = None
    try:
        s1_t = fastest_lap["Sector1SessionTime"]
        s2_t = fastest_lap["Sector2SessionTime"]
        if pd.notna(s1_t) and pd.notna(s2_t):
            tel_t = tel["SessionTime"].dt.total_seconds().to_numpy()
            total_dist = dist[-1] - dist[0]
            if total_dist > 0:
                s1_idx = int(np.searchsorted(tel_t, s1_t.total_seconds(), side="right")) - 1
                s2_idx = int(np.searchsorted(tel_t, s2_t.total_seconds(), side="right")) - 1
                s1_frac = float((dist[max(0, s1_idx)] - dist[0]) / total_dist)
                s2_frac = float((dist[max(0, s2_idx)] - dist[0]) / total_dist)
                if 0.05 < s1_frac < s2_frac < 0.95:
                    sector_fracs = [round(s1_frac, 4), round(s2_frac, 4)]
    except Exception:
        pass

    suffix = f", sectors={sector_fracs}" if sector_fracs else ", no sector data"
    print(f" OK ({N_CIRCUIT_POINTS} pts, driver={best_driver}{suffix})")
    result: dict = {"x": x_out.tolist(), "y": y_out.tolist()}
    if sector_fracs is not None:
        result["sector_fractions"] = sector_fracs
    result["circuit_key"] = circuit_key
    result["locations"] = [str(session.event["Location"])]
    return result


def _extract_with_fallback(year: int, gp_name: str, expected_circuit_key: int | None = None) -> dict | None:
    """Try the race, then qualifying; print which session the outline came from."""
    for session_type in ("R", "Q"):
        result = extract_circuit_xy(year, gp_name, expected_circuit_key, session_type)
        if result is not None:
            print(f"    -> built from session {session_type}")
            return result
    return None


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Load existing data so a partial run can be resumed without re-downloading
    if OUTPUT_PATH.exists():
        with open(OUTPUT_PATH) as f:
            circuits: dict = json.load(f)
        print(f"Loaded existing circuits.json ({len(circuits)} entries). Skipping already-extracted circuits.")
    else:
        circuits = {}

    failed = []
    for gp_name in GP_LIST:
        if gp_name in circuits:
            print(f"  Skipping {gp_name} (already in circuits.json)")
            continue
        result = _extract_with_fallback(REFERENCE_YEAR, gp_name)
        if result is not None:
            circuits[gp_name] = result
            # Save after each circuit so progress is preserved on interruption
            with open(OUTPUT_PATH, "w") as f:
                json.dump(circuits, f)
        else:
            failed.append(gp_name)

    for key, year, event, expected_key in EXTRA_VENUES:
        if key in circuits:
            print(f"  Skipping {key} (already in circuits.json)")
            continue
        result = _extract_with_fallback(year, event, expected_circuit_key=expected_key)
        if result is not None:
            circuits[key] = result
            with open(OUTPUT_PATH, "w") as f:
                json.dump(circuits, f)
        else:
            failed.append(key)

    print(f"\nDone. {len(circuits)} circuits saved to {OUTPUT_PATH}")
    if failed:
        print(f"Failed ({len(failed)}): {', '.join(failed)}")
        print("Re-run this script to retry failed circuits, or check the FastF1 cache.")


if __name__ == "__main__":
    main()
