//! Golden tests: the Rust port must give the same answers as the Python
//! `src/circuit_venues.py` on the same inputs.
//!
//! `rust/scripts/golden_circuit_venues.py` runs the Python functions on a fixed
//! list of inputs (most against the real `data/circuits.json`, which this test
//! loads too) and saves inputs and answers to `tests/golden/circuit_venues.json`.
//! Every answer here is a string, an integer or a set of strings, so they must
//! match exactly.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use circuit_venues::{
    Circuits, canonical_circuit_name, circuit_locations, coerce_circuit_key, load_circuits,
    resolve_circuit_name,
};
use serde::Deserialize;

#[derive(Deserialize)]
struct Fixture {
    maps: BTreeMap<String, Circuits>,
    coerce_cases: Vec<CoerceCase>,
    canonical_cases: Vec<CanonicalCase>,
    resolve_cases: Vec<ResolveCase>,
    location_cases: Vec<LocationCase>,
}

#[derive(Deserialize)]
struct CoerceCase {
    value: serde_json::Value,
    expected: Option<i64>,
}

#[derive(Deserialize)]
struct CanonicalCase {
    name: Option<String>,
    expected: Option<String>,
}

#[derive(Deserialize)]
struct ResolveCase {
    map: String,
    circuit_key: Option<i64>,
    meeting_name: Option<String>,
    expected: Option<String>,
}

#[derive(Deserialize)]
struct LocationCase {
    map: String,
    name: Option<String>,
    expected: Vec<String>,
}

static FIXTURE: LazyLock<Fixture> = LazyLock::new(|| {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/circuit_venues.json");
    let text = std::fs::read_to_string(path)
        .expect("golden fixture missing: run rust/scripts/golden_circuit_venues.py");
    serde_json::from_str(&text).expect("golden fixture is not valid")
});

/// `data/circuits.json`, loaded the same way the library does it.
static REPO_CIRCUITS: LazyLock<Circuits> = LazyLock::new(|| {
    let circuits = load_circuits(None).expect("data/circuits.json should load");
    assert!(!circuits.is_empty(), "data/circuits.json not found");
    circuits
});

fn map(id: &str) -> &Circuits {
    if id == "repo" { &REPO_CIRCUITS } else { &FIXTURE.maps[id] }
}

#[test]
fn coerce_circuit_key_matches_python() {
    for case in &FIXTURE.coerce_cases {
        assert_eq!(coerce_circuit_key(&case.value), case.expected, "coerce_circuit_key({})", case.value);
    }
}

#[test]
fn canonical_circuit_name_matches_python() {
    for case in &FIXTURE.canonical_cases {
        // `as_deref` turns `&Option<String>` into `Option<&str>`.
        assert_eq!(
            canonical_circuit_name(case.name.as_deref()),
            case.expected.as_deref(),
            "canonical_circuit_name({:?})",
            case.name
        );
    }
}

#[test]
fn resolve_circuit_name_matches_python() {
    for case in &FIXTURE.resolve_cases {
        let got = resolve_circuit_name(map(&case.map), case.circuit_key, case.meeting_name.as_deref());
        assert_eq!(
            got, case.expected,
            "resolve_circuit_name(map={}, circuit_key={:?}, meeting_name={:?})",
            case.map, case.circuit_key, case.meeting_name
        );
    }
    println!("{} resolve cases match", FIXTURE.resolve_cases.len());
}

#[test]
fn circuit_locations_matches_python() {
    for case in &FIXTURE.location_cases {
        let got: Vec<String> = circuit_locations(map(&case.map), case.name.as_deref()).into_iter().collect();
        assert_eq!(got, case.expected, "circuit_locations(map={}, name={:?})", case.map, case.name);
    }
}

#[test]
fn every_repo_circuit_has_key_and_sector_fractions() {
    // Not a Python comparison: checks the typed load kept every field.
    for (name, circuit) in REPO_CIRCUITS.iter() {
        assert!(circuit.circuit_key.is_some(), "{name} has no circuit_key");
        assert!(circuit.sector_fractions.is_some(), "{name} has no sector_fractions");
        assert_eq!(circuit.x.len(), circuit.y.len(), "{name} outline x/y lengths differ");
    }
}
