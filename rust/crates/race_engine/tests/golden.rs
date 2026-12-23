//! Golden tests: the Rust port must give the same numbers as the Python
//! `src/race_engine.py` on the same race.
//!
//! `rust/scripts/golden_race_engine.py` builds a seeded synthetic race (and a
//! few small hand-made ones), runs every `RaceAnalyser` method and standalone
//! function on them, and saves inputs and outputs to
//! `tests/golden/race_engine.json`. These tests feed the same rows to the Rust
//! code and compare.
//!
//! **Tolerance: none.** Floats must be bit-for-bit equal (NaN must be NaN),
//! integers, labels and orders identical. The one place that could in
//! principle differ is the degradation slope (NumPy fits it with LAPACK), but
//! Python rounds it to 4 decimals first, and the rounded values match.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use race_engine::{
    Lap, LapGrid, PositionSample, Projection, RaceAnalyser, RunningStatus, Stint, SwapKind, Timestamp,
    compute_pace_summary, detect_undercut_windows, lap_end_times, project_finishing_order, rolling_pace,
    stint_degradation,
};
use serde::Deserialize;
use serde_json::Value;

// ---------------------------------------------------------------------------
// Fixture structs
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Fixture {
    data: BTreeMap<String, RaceData>,
    analyser_cases: Vec<AnalyserCase>,
    standalone_cases: Vec<StandaloneCase>,
}

#[derive(Deserialize)]
struct RaceData {
    laps: Vec<LapRow>,
    stints: Vec<StintRow>,
    positions: Vec<PositionRow>,
    lap_positions: Vec<PositionRow>,
}

#[derive(Deserialize)]
struct LapRow {
    driver_number: u32,
    lap_number: u32,
    lap_duration: Option<f64>,
    is_pit_out_lap: Option<bool>,
    date_start_us: Option<i64>,
    date_us: Option<i64>,
    tyre_age: Option<f64>,
}

#[derive(Deserialize)]
struct StintRow {
    driver_number: u32,
    stint_number: u32,
    compound: Option<String>,
    tyre_age_at_start: u32,
    lap_start: u32,
    lap_end: Option<u32>,
}

#[derive(Deserialize)]
struct PositionRow {
    driver_number: u32,
    position: Option<u32>,
    date_us: i64,
    lap_number: Option<u32>,
}

#[derive(Deserialize)]
struct AnalyserCase {
    name: String,
    data: String,
    lap_columns: Vec<String>,
    positions: String,
    outputs: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct StandaloneCase {
    name: String,
    data: String,
    outputs: BTreeMap<String, Value>,
}

static FIXTURE: LazyLock<Fixture> = LazyLock::new(|| {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/race_engine.json");
    let text = std::fs::read_to_string(path)
        .expect("golden fixture missing: run rust/scripts/golden_race_engine.py");
    serde_json::from_str(&text).expect("golden fixture is not valid")
});

// ---------------------------------------------------------------------------
// Fixture rows -> crate types. `columns` says which optional lap columns the
// Python frame had; the others stay `None`.
// ---------------------------------------------------------------------------

fn laps(rows: &[LapRow], columns: &[&str]) -> Vec<Lap> {
    let has = |c: &str| columns.contains(&c);
    rows.iter()
        .map(|r| Lap {
            driver_number: Some(r.driver_number),
            lap_number: Some(r.lap_number),
            lap_duration: r.lap_duration,
            is_pit_out_lap: if has("is_pit_out_lap") { r.is_pit_out_lap } else { None },
            date_start: if has("date_start") { r.date_start_us.map(Timestamp::from_micros) } else { None },
            date: if has("date") { r.date_us.map(Timestamp::from_micros) } else { None },
            tyre_age: if has("tyre_age") { r.tyre_age } else { None },
        })
        .collect()
}

fn stints(rows: &[StintRow]) -> Vec<Stint> {
    rows.iter()
        .map(|r| Stint {
            driver_number: Some(r.driver_number),
            stint_number: Some(r.stint_number),
            compound: r.compound.clone(),
            tyre_age_at_start: Some(r.tyre_age_at_start),
            lap_start: Some(r.lap_start),
            lap_end: r.lap_end,
        })
        .collect()
}

fn positions(rows: &[PositionRow]) -> Vec<PositionSample> {
    rows.iter()
        .map(|r| PositionSample {
            driver_number: Some(r.driver_number),
            position: r.position,
            date: Some(Timestamp::from_micros(r.date_us)),
            lap_number: r.lap_number,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Comparison helpers
// ---------------------------------------------------------------------------

/// A float from the fixture: a JSON number, or "nan" / "inf" / "-inf".
fn num(v: &Value) -> f64 {
    match v {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) => match s.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            other => panic!("not a number: {other}"),
        },
        other => panic!("not a number: {other}"),
    }
}

/// Bit-for-bit equality, with NaN equal to NaN.
fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

fn check_f64(got: f64, want: &Value, what: &str) {
    let want = num(want);
    assert!(same(got, want), "{what}: rust {got:?} != python {want:?} (diff {:e})", got - want);
}

fn check_grid(got: &LapGrid, want: &Value, what: &str) -> usize {
    let want_laps: Vec<u32> = serde_json::from_value(want["laps"].clone()).unwrap();
    let want_drivers: Vec<u32> = serde_json::from_value(want["drivers"].clone()).unwrap();
    assert_eq!(got.laps, want_laps, "{what}: lap labels");
    assert_eq!(got.drivers, want_drivers, "{what}: driver labels");
    let rows = want["values"].as_array().unwrap();
    for (r, row) in rows.iter().enumerate() {
        for (c, value) in row.as_array().unwrap().iter().enumerate() {
            check_f64(got.row(r)[c], value, &format!("{what} lap {} driver {}", got.laps[r], got.drivers[c]));
        }
    }
    got.values.len()
}

fn check_projection(got: &[Projection], want: &Value, what: &str) -> usize {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{what}: row count");
    for (g, w) in got.iter().zip(want) {
        let what = format!("{what} driver {}", g.driver);
        assert_eq!(Value::from(g.driver), w["driver"], "{what}: order");
        check_f64(g.projected_total_time, &w["projected_total_time"], &format!("{what} total time"));
        assert_eq!(g.current_position.map_or(Value::Null, Value::from), w["current_position"], "{what}");
        assert_eq!(Value::from(g.projected_position), w["projected_position"], "{what}");
        assert_eq!(g.position_change.map_or(Value::Null, Value::from), w["position_change"], "{what}");
        let status = match g.status {
            RunningStatus::Running => "running",
            RunningStatus::Dnf => "DNF",
        };
        assert_eq!(status, w["status"], "{what}");
    }
    got.len()
}

fn opt_str(s: Option<&String>) -> Value {
    s.map_or(Value::Null, |s| Value::from(s.as_str()))
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn race_analyser_matches_python() {
    let mut values_checked = 0;
    for case in &FIXTURE.analyser_cases {
        let data = &FIXTURE.data[&case.data];
        let columns: Vec<&str> = case.lap_columns.iter().map(String::as_str).collect();
        let pos_rows = if case.positions == "lap_positions" { &data.lap_positions } else { &data.positions };
        let ra = RaceAnalyser::new(laps(&data.laps, &columns), stints(&data.stints), &positions(pos_rows));
        let out = &case.outputs;
        let name = &case.name;

        let clean: Vec<[u32; 2]> =
            ra.clean_laps().iter().map(|l| [l.driver_number.unwrap(), l.lap_number.unwrap()]).collect();
        let want_clean: Vec<[u32; 2]> = serde_json::from_value(out["clean_laps"].clone()).unwrap();
        assert_eq!(clean, want_clean, "{name}: clean laps");

        values_checked +=
            check_grid(&ra.rolling_pace(5), &out["rolling_pace_5"], &format!("{name} rolling_pace(5)"));
        values_checked +=
            check_grid(&ra.rolling_pace(1), &out["rolling_pace_1"], &format!("{name} rolling_pace(1)"));
        values_checked +=
            check_grid(&ra.gap_to_leader(), &out["gap_to_leader"], &format!("{name} gap_to_leader"));

        for (lookahead, key) in [(3, "undercuts_3"), (1, "undercuts_1")] {
            let got: Vec<Value> = ra
                .detect_undercuts(lookahead)
                .iter()
                .map(|e| {
                    let kind = match e.kind {
                        SwapKind::Undercut => "undercut",
                        SwapKind::Overcut => "overcut",
                    };
                    serde_json::json!({"lap": e.lap, "attacking_driver": e.attacking_driver,
                                       "defending_driver": e.defending_driver, "type": kind})
                })
                .collect();
            assert_eq!(Value::Array(got), out[key], "{name}: {key}");
        }

        values_checked += check_projection(
            &ra.project_finishing_order(10, 5),
            &out["projection_10_5"],
            &format!("{name} projection(10, 5)"),
        );
        values_checked += check_projection(
            &ra.project_finishing_order(0, 3),
            &out["projection_0_3"],
            &format!("{name} projection(0, 3)"),
        );
        values_checked += check_projection(
            &ra.project_finishing_order(30, 5),
            &out["projection_30_5"],
            &format!("{name} projection(30, 5)"),
        );

        values_checked += check_degradation(
            &ra.tyre_degradation(),
            &out["tyre_degradation"],
            &format!("{name} tyre_degradation"),
        );
        values_checked +=
            check_pace(&ra.pace_summary(), &out["pace_summary"], &format!("{name} pace_summary"));
    }
    println!(
        "RaceAnalyser: {} cases, {values_checked} values match Python bit for bit",
        FIXTURE.analyser_cases.len()
    );
}

fn check_degradation(got: &[race_engine::StintDegradation], want: &Value, what: &str) -> usize {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{what}: row count");
    for (g, w) in got.iter().zip(want) {
        let what = format!("{what} driver {} stint {}", g.driver_number, g.stint_number);
        assert_eq!(Value::from(g.driver_number), w["driver_number"], "{what}");
        assert_eq!(Value::from(g.stint_number), w["stint_number"], "{what}");
        assert_eq!(opt_str(g.compound.as_ref()), w["compound"], "{what}: compound");
        assert_eq!(Value::from(g.laps_in_stint), w["laps_in_stint"], "{what}");
        check_f64(g.deg_per_lap, &w["deg_per_lap"], &format!("{what} deg_per_lap"));
        check_f64(g.mean_pace, &w["mean_pace"], &format!("{what} mean_pace"));
    }
    got.len() * 2
}

fn check_pace(got: &[race_engine::PaceSummary], want: &Value, what: &str) -> usize {
    let want = want.as_array().unwrap();
    assert_eq!(got.len(), want.len(), "{what}: row count");
    for (g, w) in got.iter().zip(want) {
        let what = format!("{what} driver {}", g.driver_number);
        assert_eq!(Value::from(g.driver_number), w["driver_number"], "{what}: order");
        check_f64(g.mean_pace, &w["mean_pace"], &format!("{what} mean"));
        check_f64(g.median_pace, &w["median_pace"], &format!("{what} median"));
        check_f64(g.std_pace, &w["std_pace"], &format!("{what} std"));
        check_f64(g.fastest_lap, &w["fastest_lap"], &format!("{what} fastest"));
        assert_eq!(Value::from(g.lap_count), w["lap_count"], "{what}: count");
    }
    got.len() * 4
}

#[test]
fn standalone_functions_match_python() {
    let mut values_checked = 0;
    for case in &FIXTURE.standalone_cases {
        let data = &FIXTURE.data[&case.data];
        let all = laps(&data.laps, &["is_pit_out_lap", "date_start", "tyre_age"]);
        let no_dates = laps(&data.laps, &["is_pit_out_lap", "tyre_age"]);
        let no_tyre_age = laps(&data.laps, &["is_pit_out_lap", "date_start"]);
        let st = stints(&data.stints);
        let out = &case.outputs;
        let name = &case.name;

        values_checked +=
            check_pace(&compute_pace_summary(&all), &out["pace_summary"], &format!("{name} pace_summary"));

        for (window, key) in [(5, "rolling_pace_5"), (3, "rolling_pace_3")] {
            let got = rolling_pace(&all, window);
            let want = out[key].as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{name} {key}: rows");
            for (g, w) in got.iter().zip(want) {
                assert_eq!(Value::from(g.lap.driver_number.unwrap()), w[0], "{name} {key}: order");
                assert_eq!(Value::from(g.lap.lap_number.unwrap()), w[1], "{name} {key}: order");
                check_f64(g.rolling_pace, &w[2], &format!("{name} {key} driver {} lap {}", w[0], w[1]));
            }
            values_checked += got.len();
        }

        values_checked += check_degradation(
            &stint_degradation(&all, &st),
            &out["stint_degradation"],
            &format!("{name} stint_degradation"),
        );

        for (laps, key) in [(&all, "undercut_windows"), (&no_tyre_age, "undercut_windows_no_tyre_age")] {
            let got = detect_undercut_windows(laps, &st, 1.5);
            let want = out[key].as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{name} {key}: rows");
            for (g, w) in got.iter().zip(want) {
                let what = format!("{name} {key} lap {}", g.lap_number);
                assert_eq!(Value::from(g.driver_number), w["driver_number"], "{what}");
                assert_eq!(Value::from(g.target_driver), w["target_driver"], "{what}");
                assert_eq!(Value::from(g.lap_number), w["lap_number"], "{what}");
                check_f64(g.pace_delta, &w["pace_delta"], &what);
                assert_eq!(Value::from(g.tyre_age_delta), w["tyre_age_delta"], "{what}");
            }
            values_checked += got.len();
        }

        values_checked +=
            check_grid(&lap_end_times(&all), &out["lap_end_times"], &format!("{name} lap_end_times"));
        values_checked += check_grid(
            &lap_end_times(&no_dates),
            &out["lap_end_times_no_dates"],
            &format!("{name} lap_end_times (no dates)"),
        );

        if let Some(want) = out.get("projection_58_5") {
            let got = project_finishing_order(&all, 58, 5);
            let want = want.as_array().unwrap();
            assert_eq!(got.len(), want.len(), "{name} projection: rows");
            for (g, w) in got.iter().zip(want) {
                let what = format!("{name} projection driver {}", g.driver_number);
                assert_eq!(Value::from(g.driver_number), w["driver_number"], "{what}: order");
                assert_eq!(Value::from(g.laps_completed), w["laps_completed"], "{what}");
                check_f64(g.recent_pace, &w["recent_pace"], &format!("{what} recent_pace"));
                check_f64(g.projected_remaining, &w["projected_remaining"], &format!("{what} remaining"));
                check_f64(g.projected_total, &w["projected_total"], &format!("{what} total"));
                assert_eq!(Value::from(g.projected_position), w["projected_position"], "{what}");
            }
            values_checked += got.len() * 3;
        }
    }
    println!(
        "standalone functions: {} cases, {values_checked} values match Python bit for bit",
        FIXTURE.standalone_cases.len()
    );
}
