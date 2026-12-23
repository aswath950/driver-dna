//! Golden tests: the Rust port must give the same numbers as the Python
//! `src/lap_alignment.py` on the same inputs.
//!
//! `rust/scripts/generate_golden.py` runs the Python code on a fixed set of
//! sample laps and saves inputs and outputs to `tests/golden/lap_alignment.json`.
//! These tests replay every case through the Rust code.
//!
//! **Tolerance.** Each float must match within `ABS_TOL + REL_TOL * |python|`
//! (1e-9 each: a nanosecond on times, a nanometre-scale fraction of a lap).
//! NaN must be NaN in both, "no result" must be "no result" in both, and the
//! anchored flag and lap start timestamps must match exactly. Run with
//! `cargo test -- --nocapture` to see how close the match actually is.

use std::collections::BTreeMap;
use std::sync::LazyLock;

use lap_alignment::{
    CarData, LapInput, LapRecord, LapTiming, ResampledLap, Timestamp, lap_positions, refine_lap_start,
    resample_lap, resample_laps,
};
use serde::Deserialize;

const ABS_TOL: f64 = 1e-9;
const REL_TOL: f64 = 1e-9;

// ---------------------------------------------------------------------------
// The fixture file, as serde structs. `Option<f64>` reads JSON null (Python's
// NaN) as None.
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Fixture {
    cars: BTreeMap<String, CarJson>,
    refine_cases: Vec<RefineCase>,
    single_cases: Vec<SingleCase>,
    group_cases: Vec<GroupCase>,
}

#[derive(Deserialize)]
struct CarJson {
    date_us: Vec<Option<i64>>,
    columns: BTreeMap<String, Vec<Option<f64>>>,
}

#[derive(Deserialize)]
struct RefineCase {
    name: String,
    laps: Vec<LapRow>,
    queries: Vec<Query>,
}

#[derive(Deserialize)]
struct LapRow {
    lap_number: u32,
    date_start_us: Option<i64>,
    lap_duration: Option<f64>,
}

#[derive(Deserialize)]
struct Query {
    lap_number: u32,
    expected_us: Option<i64>,
}

#[derive(Deserialize)]
struct LapSpec {
    car: String,
    lap_duration: Option<f64>,
    lap_start_us: Option<i64>,
    sector_times: Option<Vec<f64>>,
}

#[derive(Deserialize)]
struct SingleCase {
    name: String,
    lap: LapSpec,
    sector_fractions: Option<Vec<f64>>,
    n_points: usize,
    channels: Vec<String>,
    positions: Option<PositionsJson>,
    resampled: Option<ResampledJson>,
}

#[derive(Deserialize)]
struct GroupCase {
    name: String,
    laps: Vec<LapSpec>,
    sector_fractions: Option<Vec<f64>>,
    n_points: usize,
    channels: Vec<String>,
    expected: Vec<Option<ResampledJson>>,
}

#[derive(Deserialize)]
struct PositionsJson {
    sample_frac: Vec<Option<f64>>,
    knot_frac: Vec<Option<f64>>,
    knot_time: Vec<Option<f64>>,
    sector_anchored: bool,
}

#[derive(Deserialize)]
struct ResampledJson {
    cumtime: Vec<Option<f64>>,
    channels: BTreeMap<String, Vec<Option<f64>>>,
    sector_anchored: bool,
}

/// Parsed once and shared by every test. `LazyLock` runs the closure the first
/// time `FIXTURE` is used.
static FIXTURE: LazyLock<Fixture> = LazyLock::new(|| {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/lap_alignment.json");
    let text =
        std::fs::read_to_string(path).expect("golden fixture missing: run rust/scripts/generate_golden.py");
    serde_json::from_str(&text).expect("golden fixture is not valid")
});

// ---------------------------------------------------------------------------
// Turning fixture JSON into the crate's types
// ---------------------------------------------------------------------------

fn nan_if_null(values: &[Option<f64>]) -> Vec<f64> {
    values.iter().map(|v| v.unwrap_or(f64::NAN)).collect()
}

fn car_data(json: &CarJson) -> CarData {
    let dates = json.date_us.iter().map(|d| d.map(Timestamp::from_micros)).collect();
    let speed = nan_if_null(json.columns.get("speed").map_or(&[], Vec::as_slice));
    let mut car = CarData::new(dates, speed).unwrap();
    for (name, values) in &json.columns {
        car = car.with_channel(name.as_str(), nan_if_null(values)).unwrap();
    }
    car
}

fn timing(spec: &LapSpec) -> LapTiming {
    LapTiming {
        lap_duration: spec.lap_duration.unwrap_or(f64::NAN),
        lap_start: spec.lap_start_us.map(Timestamp::from_micros),
        // `try_into` turns a Vec into a fixed-size array, failing on a wrong length.
        sector_times: spec
            .sector_times
            .as_ref()
            .map(|s| s.as_slice().try_into().expect("three sector times")),
    }
}

fn fractions(json: Option<&Vec<f64>>) -> Option<[f64; 2]> {
    json.map(|f| f.as_slice().try_into().expect("two sector fractions"))
}

// ---------------------------------------------------------------------------
// Comparing
// ---------------------------------------------------------------------------

/// Running record of how close Rust came to Python.
#[derive(Default)]
struct Stats {
    values: usize,
    exact: usize,
    max_abs_diff: f64,
}

impl Stats {
    fn compare(&mut self, what: &str, got: &[f64], want: &[Option<f64>]) {
        assert_eq!(got.len(), want.len(), "{what}: length differs");
        for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
            self.values += 1;
            match w {
                None => assert!(g.is_nan(), "{what}[{i}]: Rust {g}, Python NaN"),
                Some(w) => {
                    let diff = (g - w).abs();
                    assert!(
                        diff <= ABS_TOL + REL_TOL * w.abs(),
                        "{what}[{i}]: Rust {g}, Python {w} (diff {diff:e})"
                    );
                    self.max_abs_diff = self.max_abs_diff.max(diff);
                }
            }
            if w.map_or(g.is_nan(), |w| g.to_bits() == w.to_bits()) {
                self.exact += 1;
            }
        }
    }

    fn compare_resampled(&mut self, what: &str, got: Option<&ResampledLap>, want: Option<&ResampledJson>) {
        match (got, want) {
            (None, None) => {}
            (Some(g), Some(w)) => {
                assert_eq!(g.sector_anchored, w.sector_anchored, "{what}: sector_anchored differs");
                self.compare(&format!("{what} cumtime"), &g.cumtime, &w.cumtime);
                let names: Vec<_> = g.channels.keys().collect();
                assert_eq!(names, w.channels.keys().collect::<Vec<_>>(), "{what}: channels differ");
                for (name, values) in &w.channels {
                    self.compare(&format!("{what} {name}"), &g.channels[name], values);
                }
            }
            (g, w) => panic!("{what}: Rust gave {}, Python gave {}", some_or_none(g), some_or_none(w)),
        }
    }

    fn report(&self, test: &str) {
        eprintln!(
            "{test}: {} values match Python ({} bit for bit), largest difference {:e}",
            self.values, self.exact, self.max_abs_diff
        );
    }
}

fn some_or_none<T>(x: Option<&T>) -> &'static str {
    if x.is_some() { "a result" } else { "no result" }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn refine_lap_start_matches_python() {
    let mut queries = 0;
    for case in &FIXTURE.refine_cases {
        let laps: Vec<LapRecord> = case
            .laps
            .iter()
            .map(|row| LapRecord {
                lap_number: row.lap_number,
                date_start: row.date_start_us.map(Timestamp::from_micros),
                lap_duration: row.lap_duration,
            })
            .collect();
        for q in &case.queries {
            let got = refine_lap_start(&laps, q.lap_number).map(Timestamp::as_micros);
            assert_eq!(got, q.expected_us, "{} lap {}", case.name, q.lap_number);
            queries += 1;
        }
    }
    assert!(queries >= 20, "fixture has too few refine queries");
    eprintln!("refine_lap_start: {queries} lap starts match Python to the microsecond");
}

#[test]
fn lap_positions_and_resample_lap_match_python() {
    let mut stats = Stats::default();
    for case in &FIXTURE.single_cases {
        let car = car_data(&FIXTURE.cars[&case.lap.car]);
        let timing = timing(&case.lap);
        let fractions = fractions(case.sector_fractions.as_ref());

        let pos = lap_positions(car.dates(), car.speed_kmh(), &timing, fractions);
        match (&pos, &case.positions) {
            (None, None) => {}
            (Some(g), Some(w)) => {
                assert_eq!(g.sector_anchored, w.sector_anchored, "{}: sector_anchored differs", case.name);
                stats.compare(&format!("{} sample_frac", case.name), &g.sample_frac, &w.sample_frac);
                stats.compare(&format!("{} knot_frac", case.name), &g.knot_frac, &w.knot_frac);
                stats.compare(&format!("{} knot_time", case.name), &g.knot_time, &w.knot_time);
            }
            (g, w) => panic!(
                "{}: Rust gave {}, Python gave {}",
                case.name,
                some_or_none(g.as_ref()),
                some_or_none(w.as_ref())
            ),
        }

        let channels: Vec<&str> = case.channels.iter().map(String::as_str).collect();
        let got = resample_lap(&car, case.n_points, &channels, &timing, fractions);
        stats.compare_resampled(&case.name, got.as_ref(), case.resampled.as_ref());
    }
    assert!(FIXTURE.single_cases.len() >= 30, "fixture has too few lap cases");
    stats.report("lap_positions + resample_lap");
}

#[test]
fn resample_laps_matches_python() {
    let mut stats = Stats::default();
    for case in &FIXTURE.group_cases {
        let cars: Vec<CarData> = case.laps.iter().map(|spec| car_data(&FIXTURE.cars[&spec.car])).collect();
        let inputs: Vec<LapInput<'_>> =
            case.laps.iter().zip(&cars).map(|(spec, car)| LapInput { car, timing: timing(spec) }).collect();
        let channels: Vec<&str> = case.channels.iter().map(String::as_str).collect();
        let got = resample_laps(&inputs, case.n_points, &channels, fractions(case.sector_fractions.as_ref()));
        assert_eq!(got.len(), case.expected.len(), "{}: lap count differs", case.name);
        for (k, (g, w)) in got.iter().zip(&case.expected).enumerate() {
            stats.compare_resampled(&format!("{} lap {k}", case.name), g.as_ref(), w.as_ref());
        }
    }
    stats.report("resample_laps");
}
