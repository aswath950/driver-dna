"""Write the golden fixtures for the Rust circuit_venues crate.

Runs the Python ``src/circuit_venues.py`` on a fixed list of inputs and saves
inputs and outputs as JSON for ``rust/crates/circuit_venues/tests/golden.rs``.

Most cases use the real ``data/circuits.json`` (the Rust test reads the same
file); a few small hand-made maps cover conflicts the real file doesn't have.

Usage, from the repository root:

    python rust/scripts/golden_circuit_venues.py            # rewrite the fixtures
    python rust/scripts/golden_circuit_venues.py --check    # fail if they are stale
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden_io import REPO, write_or_check  # noqa: E402

sys.path.insert(0, str(REPO))
from src.circuit_venues import (  # noqa: E402
    canonical_circuit_name,
    circuit_locations,
    coerce_circuit_key,
    load_circuits,
    resolve_circuit_name,
)

OUT = REPO / "rust" / "crates" / "circuit_venues" / "tests" / "golden" / "circuit_venues.json"

# Small maps for situations the real file doesn't contain. "repo" means
# data/circuits.json.
MAPS = {
    "conflict": {"Bahrain Grand Prix": {"circuit_key": 63}, "Spanish Grand Prix": {"circuit_key": 15}},
    "no_keys": {"Bahrain Grand Prix": {}, "Spanish Grand Prix": {"circuit_key": None, "locations": ["Barcelona"]}},
    "duplicate_keys": {"First": {"circuit_key": 7}, "Second": {"circuit_key": 7}},
    "odd_locations": {"Somewhere": {"circuit_key": 1, "locations": ["  Straße ", "MONTRÉAL", "Yas Island"]}},
    "empty": {},
}

NAMES = [
    None, "", "   ", "Italian Grand Prix", "italian grand prix", "Barcelona Grand Prix",
    "  BARCELONA grand PRIX  ", "Spanish Grand Prix", "Bahrain Grand Prix", "Madring",
    "Kuala Lumpur", "São Paulo Grand Prix", "Unknown Grand Prix", "First", "Somewhere",
]

# JSON-representable raw circuit_key cells (NaN can't be written to JSON; the
# Rust unit tests cover it).
RAW_KEYS = [None, 9, 0, -3, 15.0, 9.7, -9.7, 153, "12", " 12 ", "+12", "-12", "1_000", "1__0",
            "_1", "9.0", "abc", "", True, False, 99999]
# Left out: floats past the i64 range (e.g. 1e20). Python returns a big int;
# Rust returns None, since circuit keys are i64.


def build() -> dict:
    maps = {"repo": load_circuits(), **MAPS}

    coerce_cases = [{"value": v, "expected": coerce_circuit_key(v)} for v in RAW_KEYS]
    canonical_cases = [{"name": n, "expected": canonical_circuit_name(n)} for n in NAMES]

    resolve_cases = []
    for map_id, circuits in maps.items():
        keys = sorted({b.get("circuit_key") for b in circuits.values() if b.get("circuit_key") is not None})
        for key in [None, *keys, 12, 99999]:
            for name in NAMES:
                resolve_cases.append({
                    "map": map_id, "circuit_key": key, "meeting_name": name,
                    "expected": resolve_circuit_name(circuits, circuit_key=key, meeting_name=name),
                })

    location_cases = []
    for map_id, circuits in maps.items():
        for name in [None, *circuits.keys(), "Unknown Grand Prix"]:
            location_cases.append({
                "map": map_id, "name": name,
                "expected": sorted(circuit_locations(circuits, name)),
            })

    return {
        "maps": MAPS,
        "coerce_cases": coerce_cases,
        "canonical_cases": canonical_cases,
        "resolve_cases": resolve_cases,
        "location_cases": location_cases,
    }


if __name__ == "__main__":
    raise SystemExit(write_or_check(OUT, build(), "golden_circuit_venues.py", __doc__.splitlines()[0]))
