"""
test_circuit_venues.py — Tests for src/circuit_venues.py and data/circuits.json.

The resolver maps a session's OpenF1 circuit_key (the venue) plus its meeting name
to a circuits.json entry; GP names alone stopped identifying venues in 2026.
"""

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from circuit_venues import (
    CIRCUIT_NAME_ALIASES,
    canonical_circuit_name,
    circuit_locations,
    coerce_circuit_key,
    load_circuits,
    resolve_circuit_name,
)

CIRCUITS = load_circuits()


# ---------------------------------------------------------------------------
# resolve_circuit_name
# ---------------------------------------------------------------------------

class TestResolveCircuitName:
    def test_circuit_key_wins_over_the_name(self):
        # 2026 "Spanish Grand Prix" is the Madring, not Barcelona.
        assert resolve_circuit_name(CIRCUITS, circuit_key=153, meeting_name="Spanish Grand Prix") == "Madring"

    @pytest.mark.parametrize("meeting", ["Spanish Grand Prix", "Barcelona Grand Prix"])
    def test_barcelona_key_resolves_for_either_gp_name(self, meeting):
        assert resolve_circuit_name(CIRCUITS, circuit_key=15, meeting_name=meeting) == "Spanish Grand Prix"

    def test_kuala_lumpur_key_wins_over_the_bahrain_name(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=12, meeting_name="Bahrain Grand Prix") == "Kuala Lumpur"

    def test_name_conflict_returns_none(self):
        # No key-12 entry here: the Bahrain name belongs to Sakhir (key 63), so this
        # is a venue we hold nothing for. Never borrow Sakhir's geometry.
        circuits = {"Bahrain Grand Prix": {"circuit_key": 63}}
        assert resolve_circuit_name(circuits, circuit_key=12, meeting_name="Bahrain Grand Prix") is None

    def test_aliased_name_conflict_returns_none(self):
        circuits = {"Spanish Grand Prix": {"circuit_key": 15}}
        assert resolve_circuit_name(circuits, circuit_key=153, meeting_name="Spanish Grand Prix") is None

    def test_name_only_fallback(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=None, meeting_name="Italian Grand Prix") == "Italian Grand Prix"

    def test_name_only_fallback_applies_the_alias(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=None, meeting_name="Barcelona Grand Prix") == "Spanish Grand Prix"

    def test_matching_key_and_name_resolves(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=39, meeting_name="Italian Grand Prix") == "Italian Grand Prix"

    def test_unknown_key_with_unheld_name_passes_the_name_through(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=9999, meeting_name="Atlantis Grand Prix") == "Atlantis Grand Prix"

    def test_unknown_name_passes_through_unchanged(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=None, meeting_name="Atlantis Grand Prix") == "Atlantis Grand Prix"

    def test_entry_without_circuit_key_is_not_a_conflict(self):
        circuits = {"Test Circuit": {"x": [1]}}
        assert resolve_circuit_name(circuits, circuit_key=5, meeting_name="Test Circuit") == "Test Circuit"

    def test_numpy_and_nan_keys(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=np.int64(153), meeting_name="x") == "Madring"
        assert resolve_circuit_name(
            CIRCUITS, circuit_key=float("nan"), meeting_name="Italian Grand Prix"
        ) == "Italian Grand Prix"

    def test_no_key_and_no_name_returns_none(self):
        assert resolve_circuit_name(CIRCUITS, circuit_key=None, meeting_name=None) is None


class TestHelpers:
    def test_canonical_circuit_name(self):
        assert canonical_circuit_name("  Barcelona Grand Prix ") == "Spanish Grand Prix"
        assert canonical_circuit_name("Monaco Grand Prix") == "Monaco Grand Prix"
        assert canonical_circuit_name(None) is None
        assert set(CIRCUIT_NAME_ALIASES) == {"barcelona grand prix"}

    def test_coerce_circuit_key(self):
        assert coerce_circuit_key(np.int64(7)) == 7
        assert coerce_circuit_key(7.0) == 7
        assert coerce_circuit_key(float("nan")) is None
        assert coerce_circuit_key(None) is None
        assert coerce_circuit_key("not a key") is None

    def test_circuit_locations_are_casefolded(self):
        assert circuit_locations(CIRCUITS, "Canadian Grand Prix") == frozenset({"montréal"})
        assert circuit_locations(CIRCUITS, "Monaco Grand Prix") == frozenset({"monaco", "monte carlo"})
        assert circuit_locations(CIRCUITS, "Madring") == frozenset({"madrid"})

    def test_circuit_locations_unknown_name_is_empty(self):
        assert circuit_locations(CIRCUITS, "Unknown") == frozenset()
        assert circuit_locations(CIRCUITS, None) == frozenset()

    def test_load_circuits_missing_file_is_empty(self, tmp_path):
        assert load_circuits(tmp_path / "nope.json") == {}


# ---------------------------------------------------------------------------
# data/circuits.json
# ---------------------------------------------------------------------------

# sha256[:16] of json.dumps([x, y, sector_fractions]) for the 24 original entries as
# committed before venue metadata was added: their geometry must never change.
_ORIGINAL_GEOMETRY = {
    'Australian Grand Prix': 'fa11d87471c0d86b',
    'Bahrain Grand Prix': '05bb3fbb697523c4',
    'Saudi Arabian Grand Prix': '6e9b55282a44cbaf',
    'Japanese Grand Prix': 'c84954bd25f80836',
    'Chinese Grand Prix': 'fd92224b09768d46',
    'Miami Grand Prix': 'a2efc8f0460f472e',
    'Emilia Romagna Grand Prix': 'cae6996521b6e343',
    'Monaco Grand Prix': '85be317685622f7a',
    'Canadian Grand Prix': '34132024c8544b16',
    'Spanish Grand Prix': '960797232eb515f9',
    'Austrian Grand Prix': 'a3dbf284265795e9',
    'British Grand Prix': 'd8c7d28885299771',
    'Hungarian Grand Prix': 'd327da1c942d8670',
    'Belgian Grand Prix': '0fd9f0056cc75f8e',
    'Dutch Grand Prix': '97bec62c57ea9774',
    'Italian Grand Prix': '4eaf929739907dd9',
    'Azerbaijan Grand Prix': 'c51ba0198eb72c43',
    'Singapore Grand Prix': 'f3e7e0c8d9866625',
    'United States Grand Prix': '39f18a19f6b04c13',
    'Mexico City Grand Prix': '95d83fe4ed8fe8a7',
    'São Paulo Grand Prix': '00beae5903e767b8',
    'Las Vegas Grand Prix': 'c7085ad9460ec1f5',
    'Qatar Grand Prix': '454ec9060f6df419',
    'Abu Dhabi Grand Prix': '0015aa29bb0a7dfa',
}

# Telemetry distance (m) of the reference lap each new outline was resampled from.
_REFERENCE_LAP_M = {
    "Madring": 5330.1,           # 2026 Spanish GP race, ANT lap 57 (1:36.030)
    # 2026 Bahrain GP qualifying, BOR lap 11 (1:36.814). Not the race: FastF1's race lap
    # starts are ~19.6 s early there, which shifted the outline and the sector lines.
    "Kuala Lumpur": 5469.6,
}


def _perimeter_m(entry: dict) -> float:
    """Open-polyline length of the outline in metres (FastF1 x/y are in 1/10 m)."""
    return float(np.hypot(np.diff(entry["x"]), np.diff(entry["y"])).sum()) / 10


def _centred(entry: dict) -> np.ndarray:
    xy = np.column_stack([entry["x"], entry["y"]]).astype(float)
    return xy - xy.mean(axis=0)


class TestCircuitsJson:
    def test_has_26_entries(self):
        assert len(CIRCUITS) == 26

    def test_every_entry_has_unique_int_key_and_locations(self):
        keys = [e["circuit_key"] for e in CIRCUITS.values()]
        assert all(type(k) is int for k in keys)
        assert len(set(keys)) == len(keys)
        for name, entry in CIRCUITS.items():
            assert entry["locations"], name
            assert all(isinstance(loc, str) and loc for loc in entry["locations"]), name

    def test_original_geometry_is_unchanged(self):
        assert set(_ORIGINAL_GEOMETRY) <= set(CIRCUITS)
        for name, digest in _ORIGINAL_GEOMETRY.items():
            e = CIRCUITS[name]
            got = hashlib.sha256(
                json.dumps([e["x"], e["y"], e.get("sector_fractions")]).encode()
            ).hexdigest()[:16]
            assert got == digest, name

    def test_file_keeps_compact_json_format(self):
        raw = (Path(__file__).parent.parent / "data" / "circuits.json").read_text(encoding="utf-8")
        assert json.dumps(json.loads(raw)) == raw

    @pytest.mark.parametrize("name,key,location", [
        ("Madring", 153, "Madrid"),
        ("Kuala Lumpur", 12, "Kuala Lumpur"),
        ("Spanish Grand Prix", 15, "Barcelona"),
        ("Bahrain Grand Prix", 63, "Sakhir"),
    ])
    def test_venue_metadata(self, name, key, location):
        assert CIRCUITS[name]["circuit_key"] == key
        assert location in CIRCUITS[name]["locations"]

    @pytest.mark.parametrize("name", ["Madring", "Kuala Lumpur"])
    def test_new_outline_is_well_formed(self, name):
        e = CIRCUITS[name]
        assert len(e["x"]) == len(e["y"]) == 500
        s1, s2 = e["sector_fractions"]
        assert 0 < s1 < s2 < 1
        # The outline closes: the first and last points are within 0.25% of a lap.
        gap_m = math.hypot(e["x"][0] - e["x"][-1], e["y"][0] - e["y"][-1]) / 10
        assert gap_m < 0.0025 * _perimeter_m(e)
        # Perimeter matches the reference lap's telemetry distance.
        assert _perimeter_m(e) == pytest.approx(_REFERENCE_LAP_M[name], rel=0.02)

    def test_kuala_lumpur_sector_lines_match_the_true_ones(self):
        # True sector lines from the qualifying lap (0.2556 / 0.5856); the race-based
        # outline had them at 0.4693 / 0.7993 because of the shifted lap timing.
        s1, s2 = CIRCUITS["Kuala Lumpur"]["sector_fractions"]
        assert s1 == pytest.approx(0.2556, abs=0.01)
        assert s2 == pytest.approx(0.5856, abs=0.01)

    @pytest.mark.parametrize("name", ["Madring", "Kuala Lumpur"])
    def test_new_outline_is_not_barcelona_or_sakhir(self, name):
        # Perimeters are no discriminator here (the Madring and Sakhir are both ~5.3 km),
        # so compare the shapes themselves, point by point.
        e = CIRCUITS[name]
        for other in ("Spanish Grand Prix", "Bahrain Grand Prix"):
            gap_m = np.linalg.norm(_centred(e) - _centred(CIRCUITS[other]), axis=1).mean() / 10
            assert gap_m > 200, (name, other)
        assert abs(_perimeter_m(e) / _perimeter_m(CIRCUITS["Spanish Grand Prix"]) - 1) > 0.05
