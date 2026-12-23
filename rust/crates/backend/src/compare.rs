//! Lap comparison: two drivers' fastest laps on one telemetry channel. A port
//! of the cache-hit path of the Python backend's
//! `compare_service.build_compare_payload`.
//!
//! The Python backend reads each lap's telemetry from the `car_telemetry`
//! cache and, on a miss, fetches it from OpenF1 and writes it back. This
//! backend never writes and can't reach OpenF1 from every host, so it serves
//! cache hits itself and reports a miss as [`Outcome::CacheMiss`]; the route
//! then forwards the request to the Python backend, whose write fills the
//! cache for next time.

use f1_time::Timestamp;
use lap_alignment::{CarData, LapInput, LapRecord, LapTiming, refine_lap_start, resample_laps};
use serde::{Deserialize, Serialize};
use sqlx::PgPool;

use crate::color;
use crate::db::{self, DriverLapRow, TelemetryRow};
use crate::error::ApiError;
use crate::figure::{self, Channel, DriverTrace, N_POINTS};

/// The car data columns cached and resampled, in the cache's order.
const SAMPLE_COLUMNS: [&str; 6] = ["speed", "throttle", "brake", "rpm", "n_gear", "drs"];

/// What [`compare`] produced.
#[derive(Debug)]
pub enum Outcome {
    /// The full payload, served from the cache.
    Served(Box<ComparePayload>),
    /// A lap isn't in the cache; the Python backend has to fetch it.
    CacheMiss,
}

/// The `/compare` response body (`ComparePayload`).
#[derive(Debug, Clone, Serialize)]
pub struct ComparePayload {
    /// Session id.
    pub session_id: i64,
    /// Channel API name.
    pub channel: &'static str,
    /// Driver A's lap.
    pub driver_a: CompareDriverTrace,
    /// Driver B's lap.
    pub driver_b: CompareDriverTrace,
    /// Plotly figure, as a JSON string.
    pub figure_json: String,
}

/// One driver in a [`ComparePayload`].
#[derive(Debug, Clone, Serialize)]
pub struct CompareDriverTrace {
    /// Internal driver id.
    pub driver_id: i64,
    /// Car number.
    pub car_number: i32,
    /// Three-letter code.
    pub code: String,
    /// Fastest lap time in seconds.
    pub fastest_lap_time_sec: f64,
    /// Fastest lap number.
    pub fastest_lap_number: Option<i32>,
    /// The channel at [`N_POINTS`] evenly spaced points along the lap
    /// (NaN serialises as `null`, as pydantic writes it).
    pub trace: Vec<f64>,
}

/// A driver resolved for the comparison.
struct Driver {
    id: i64,
    car_number: i32,
    code: String,
    color: String,
}

/// The cached telemetry `samples` JSON: one list per column.
#[derive(Debug, Deserialize)]
struct Samples {
    dates: Vec<Option<String>>,
    speed: Vec<Option<f64>>,
    throttle: Vec<Option<f64>>,
    brake: Vec<Option<f64>>,
    rpm: Vec<Option<f64>>,
    n_gear: Vec<Option<f64>>,
    drs: Vec<Option<f64>>,
}

/// One driver's fastest lap, ready to resample.
struct LapInputs {
    car: CarData,
    timing: LapTiming,
    lap_number: i32,
}

/// The comparison of `driver_a` and `driver_b` on `channel`, checking the
/// request in the same order as Python so errors match.
///
/// # Errors
///
/// 400 for the same driver twice, 404 for an unknown session or a driver not
/// in it, 503 for a session without an OpenF1 key or a lap without usable
/// telemetry, 500 for database failures or corrupt rows.
pub async fn compare(
    db: &PgPool,
    session_id: i64,
    driver_a: i64,
    driver_b: i64,
    channel: Channel,
) -> Result<Outcome, ApiError> {
    if driver_a == driver_b {
        return Err(ApiError::BadRequest("driver_a and driver_b must differ".to_owned()));
    }
    let session =
        db::session(db, session_id).await?.ok_or_else(|| ApiError::not_found_id("session", session_id))?;
    let Some(session_key) = session.openf1_session_key else {
        return Err(ApiError::Upstream(format!(
            "session {session_id} has no openf1_session_key \u{2014} was it loaded by ETL?"
        )));
    };
    let a = resolve_driver(db, session_id, driver_a).await?;
    let b = resolve_driver(db, session_id, driver_b).await?;
    let (color_a, color_b) = color::differentiate(a.color.clone(), b.color.clone())
        .map_err(|e| ApiError::Internal(e.to_string()))?;

    // The car data channels don't need a seeded circuit: its corners only
    // label the x-axis, and its sector fractions only refine the alignment.
    let circuit = db::circuit_for_session(db, session_id).await?;
    let sector_fractions = circuit.as_ref().and_then(|c| c.sector_fractions.as_ref()).and_then(two_fractions);

    let (Some(lap_a), Some(lap_b)) =
        (cached_lap(db, session_id, a.id).await?, cached_lap(db, session_id, b.id).await?)
    else {
        return Ok(Outcome::CacheMiss);
    };

    let inputs = [
        LapInput { car: &lap_a.car, timing: lap_a.timing },
        LapInput { car: &lap_b.car, timing: lap_b.timing },
    ];
    let mut resampled = resample_laps(&inputs, N_POINTS, &SAMPLE_COLUMNS, sector_fractions).into_iter();
    let no_telemetry = |car: i32| {
        ApiError::Upstream(format!(
            "OpenF1 returned no usable telemetry for driver_number={car} session_key={session_key}"
        ))
    };
    let res_a = resampled.next().flatten().ok_or_else(|| no_telemetry(a.car_number))?;
    let res_b = resampled.next().flatten().ok_or_else(|| no_telemetry(b.car_number))?;

    let column = channel.column();
    let trace_a = res_a.channels[column].clone();
    let trace_b = res_b.channels[column].clone();

    let length_m = circuit.as_ref().and_then(|c| c.length_km).map(|km| km * 1000.0);
    let ticks = figure::corner_axis_ticks(
        circuit.as_ref().and_then(|c| c.corners.as_ref()),
        length_m,
        (N_POINTS - 1) as f64,
    )
    .map_err(|e| ApiError::Internal(e.to_string()))?;
    let fig = figure::channel_figure(
        &DriverTrace {
            code: &a.code,
            color: &color_a,
            lap_time: lap_a.timing.lap_duration,
            lap_number: Some(lap_a.lap_number),
            values: &trace_a,
        },
        &DriverTrace {
            code: &b.code,
            color: &color_b,
            lap_time: lap_b.timing.lap_duration,
            lap_number: Some(lap_b.lap_number),
            values: &trace_b,
        },
        channel,
        ticks,
    );

    let driver = |d: &Driver, lap: &LapInputs, trace: Vec<f64>| CompareDriverTrace {
        driver_id: d.id,
        car_number: d.car_number,
        code: d.code.clone(),
        fastest_lap_time_sec: lap.timing.lap_duration,
        fastest_lap_number: Some(lap.lap_number),
        trace,
    };
    Ok(Outcome::Served(Box::new(ComparePayload {
        session_id,
        channel: channel.api_name(),
        driver_a: driver(&a, &lap_a, trace_a),
        driver_b: driver(&b, &lap_b, trace_b),
        figure_json: serde_json::to_string(&fig).map_err(|e| ApiError::Internal(e.to_string()))?,
    })))
}

async fn resolve_driver(db: &PgPool, session_id: i64, driver_id: i64) -> Result<Driver, ApiError> {
    let row = db::session_driver(db, session_id, driver_id).await?.ok_or_else(|| {
        ApiError::not_found_str("session_driver", &format!("session={session_id} driver={driver_id}"))
    })?;
    let car_number = row.car_number.ok_or_else(|| {
        ApiError::Internal(format!("driver {driver_id} has no car number in session {session_id}"))
    })?;
    Ok(Driver {
        id: driver_id,
        car_number,
        code: row.code,
        color: color::driver_color(row.color_hex.as_deref(), driver_id),
    })
}

/// The driver's fastest lap from the cache, or `None` on a cache miss.
async fn cached_lap(db: &PgPool, session_id: i64, driver_id: i64) -> Result<Option<LapInputs>, ApiError> {
    let laps = db::driver_laps(db, session_id, driver_id).await?;
    let Some(fastest) = fastest_lap(&laps) else { return Ok(None) };
    let Some(row) = db::cached_lap(db, session_id, driver_id, fastest.lap_number).await? else {
        return Ok(None);
    };
    lap_inputs(&laps, fastest, &row).map(Some)
}

/// The fastest timed lap that didn't start from the pit exit; the earliest
/// such lap on a tie. (`compare_service._pick_fastest`.)
#[must_use]
pub fn fastest_lap(laps: &[DriverLapRow]) -> Option<&DriverLapRow> {
    laps.iter()
        .filter(|lap| !lap.is_pit_out)
        .filter_map(|lap| lap.lap_time_ms.map(|ms| (ms, lap)))
        // `min_by_key` keeps the first of equal keys, like a stable sort.
        .min_by_key(|(ms, _)| *ms)
        .map(|(_, lap)| lap)
}

/// The resampling inputs for `fastest`, from its cached telemetry row and the
/// driver's laps. (The cache-hit branch of `_fetch_fastest_lap_inputs`.)
fn lap_inputs(
    laps: &[DriverLapRow],
    fastest: &DriverLapRow,
    row: &TelemetryRow,
) -> Result<LapInputs, ApiError> {
    let corrupt = |what: String| ApiError::Internal(format!("corrupt telemetry cache row: {what}"));
    let samples: Samples = serde_json::from_value(row.samples.clone()).map_err(|e| corrupt(e.to_string()))?;
    let dates = samples
        .dates
        .iter()
        .map(|d| d.as_deref().map(Timestamp::parse_iso8601).transpose())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| corrupt(e.to_string()))?;
    let nan =
        |column: Vec<Option<f64>>| column.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect::<Vec<_>>();
    let car = CarData::new(dates, nan(samples.speed))
        .and_then(|c| c.with_channel("throttle", nan(samples.throttle)))
        .and_then(|c| c.with_channel("brake", nan(samples.brake)))
        .and_then(|c| c.with_channel("rpm", nan(samples.rpm)))
        .and_then(|c| c.with_channel("n_gear", nan(samples.n_gear)))
        .and_then(|c| c.with_channel("drs", nan(samples.drs)))
        .map_err(|e| corrupt(e.to_string()))?;

    let seconds = |ms: Option<i32>| ms.map(|ms| f64::from(ms) / 1000.0);
    // Python: `cached.lap_duration or db_lap_duration`; 0.0 and None both fall back.
    let lap_duration = row
        .lap_duration
        .filter(|&d| d != 0.0)
        .or_else(|| seconds(fastest.lap_time_ms))
        .ok_or_else(|| corrupt("no lap duration".to_owned()))?;
    let records: Vec<LapRecord> = laps
        .iter()
        .filter_map(|lap| {
            Some(LapRecord {
                lap_number: u32::try_from(lap.lap_number).ok()?,
                date_start: lap.date_start_us.map(Timestamp::from_micros),
                lap_duration: seconds(lap.lap_time_ms),
            })
        })
        .collect();
    let lap_start = u32::try_from(fastest.lap_number).ok().and_then(|n| refine_lap_start(&records, n));
    let sector_times =
        match (seconds(fastest.sector1_ms), seconds(fastest.sector2_ms), seconds(fastest.sector3_ms)) {
            (Some(s1), Some(s2), Some(s3)) => Some([s1, s2, s3]),
            _ => None,
        };
    Ok(LapInputs {
        car,
        timing: LapTiming { lap_duration, lap_start, sector_times },
        lap_number: fastest.lap_number,
    })
}

/// The circuit's S1 and S2 line fractions when stored as exactly two numbers.
fn two_fractions(value: &serde_json::Value) -> Option<[f64; 2]> {
    match value.as_array()?.as_slice() {
        [s1, s2] => Some([s1.as_f64()?, s2.as_f64()?]),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn lap(n: i32, ms: Option<i32>, pit_out: bool) -> DriverLapRow {
        DriverLapRow {
            lap_number: n,
            lap_time_ms: ms,
            date_start_us: Some(1_700_000_000_000_000 + i64::from(n) * 90_000_000),
            is_pit_out: pit_out,
            sector1_ms: Some(30_000),
            sector2_ms: Some(30_000),
            sector3_ms: None,
        }
    }

    #[test]
    fn fastest_skips_pit_out_and_untimed_laps_and_keeps_the_first_tie() {
        let laps = [
            lap(1, Some(80_000), true),
            lap(2, None, false),
            lap(3, Some(85_000), false),
            lap(4, Some(85_000), false),
        ];
        assert_eq!(fastest_lap(&laps).unwrap().lap_number, 3);
        assert!(fastest_lap(&laps[..2]).is_none());
    }

    #[test]
    fn sector_fractions_need_exactly_two_numbers() {
        assert_eq!(two_fractions(&json!([0.3, 0.65])), Some([0.3, 0.65]));
        assert_eq!(two_fractions(&json!([0.3, 0.65, 1.0])), None);
        assert_eq!(two_fractions(&json!(["a", 0.5])), None);
    }

    #[test]
    fn inputs_come_from_the_cached_row() {
        let laps = [lap(1, Some(90_000), false), lap(2, Some(89_000), false)];
        let row = TelemetryRow {
            lap_duration: None,
            samples: json!({
                "dates": ["2023-11-14T22:14:20+00:00", "2023-11-14T22:14:21.5+00:00"],
                "speed": [100, 110.5], "throttle": [null, 99], "brake": [0, 0],
                "rpm": [10000, 10100], "n_gear": [5, 5], "drs": [0, 0],
            }),
        };
        let inputs = lap_inputs(&laps, &laps[1], &row).unwrap();
        assert_eq!(inputs.timing.lap_duration, 89.0);
        assert_eq!(inputs.lap_number, 2);
        assert_eq!(inputs.timing.sector_times, None); // sector 3 missing
        assert!(inputs.car.channel("throttle").unwrap()[0].is_nan());
        assert_eq!(inputs.car.len(), 2);

        let ragged = TelemetryRow { lap_duration: Some(88.5), samples: json!({"dates": [], "speed": [1]}) };
        assert!(lap_inputs(&laps, &laps[1], &ragged).is_err());
    }
}
