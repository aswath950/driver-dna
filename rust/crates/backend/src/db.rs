//! The Postgres queries, against the tables the Python backend's Alembic
//! migrations create (`backend/alembic/versions`). Read-only: this backend
//! never writes.
//!
//! Timestamps are read as whole microseconds since 1970
//! (`extract(epoch ...)` is exact in Postgres 14+), which is what
//! [`Timestamp`] holds, so no date library is needed.

use f1_time::Timestamp;
use sqlx::{FromRow, PgPool};

/// A row of `sessions`.
#[derive(Debug, Clone, FromRow)]
pub struct SessionRow {
    /// Start time, microseconds since 1970.
    pub date_start_us: Option<i64>,
    /// OpenF1's key for the session.
    pub openf1_session_key: Option<i64>,
}

impl SessionRow {
    /// Start time.
    #[must_use]
    pub fn date_start(&self) -> Option<Timestamp> {
        self.date_start_us.map(Timestamp::from_micros)
    }
}

/// One lap of `lap_times`, all drivers (the race analysis input).
#[derive(Debug, Clone, FromRow)]
pub struct SessionLapRow {
    /// Internal driver id.
    pub driver_id: i32,
    /// Lap number.
    pub lap_number: i32,
    /// Lap time in milliseconds.
    pub lap_time_ms: Option<i32>,
    /// Lap started from the pit exit.
    pub is_pit_out: bool,
    /// Tyre compound as text (`SOFT`, ...).
    pub compound: Option<String>,
    /// Tyre age in laps.
    pub tyre_life: Option<i32>,
    /// Lap start, microseconds since 1970 (NULL for sessions loaded before
    /// migration 0009).
    pub date_start_us: Option<i64>,
}

/// One lap of one driver, with what the telemetry comparison needs.
#[derive(Debug, Clone, FromRow)]
pub struct DriverLapRow {
    /// Lap number.
    pub lap_number: i32,
    /// Lap time in milliseconds.
    pub lap_time_ms: Option<i32>,
    /// Lap start, microseconds since 1970.
    pub date_start_us: Option<i64>,
    /// Lap started from the pit exit.
    pub is_pit_out: bool,
    /// Sector 1 time in milliseconds.
    pub sector1_ms: Option<i32>,
    /// Sector 2 time in milliseconds.
    pub sector2_ms: Option<i32>,
    /// Sector 3 time in milliseconds.
    pub sector3_ms: Option<i32>,
}

/// A driver as entered in one session.
#[derive(Debug, Clone, FromRow)]
pub struct SessionDriverRow {
    /// Car number.
    pub car_number: Option<i32>,
    /// Three-letter code.
    pub code: String,
    /// Team colour, `#RRGGBB`.
    pub color_hex: Option<String>,
}

/// The circuit a session was held at.
#[derive(Debug, Clone, FromRow)]
pub struct CircuitRow {
    /// Lap length in km.
    pub length_km: Option<f64>,
    /// Where the S1 and S2 lines sit along the lap (JSON list).
    pub sector_fractions: Option<serde_json::Value>,
    /// Turns: `[{"number", "letter", "distance_m"}, ...]`.
    pub corners: Option<serde_json::Value>,
}

/// A cached lap of `car_telemetry`.
#[derive(Debug, Clone, FromRow)]
pub struct TelemetryRow {
    /// Lap time in seconds stored with the samples.
    pub lap_duration: Option<f64>,
    /// Columnar samples: `{"dates": [...], "speed": [...], ...}`.
    pub samples: serde_json::Value,
}

/// The session, or `None` when there is no such id.
///
/// # Errors
///
/// Database failures.
pub async fn session(db: &PgPool, session_id: i64) -> sqlx::Result<Option<SessionRow>> {
    sqlx::query_as(
        "SELECT (extract(epoch FROM date_start) * 1000000)::int8 AS date_start_us, openf1_session_key \
         FROM sessions WHERE id = $1",
    )
    .bind(session_id)
    .fetch_optional(db)
    .await
}

/// `(driver_id, car_number)` for every driver entered in the session.
///
/// # Errors
///
/// Database failures.
pub async fn car_numbers(db: &PgPool, session_id: i64) -> sqlx::Result<Vec<(i32, Option<i32>)>> {
    sqlx::query_as("SELECT driver_id, car_number FROM session_drivers WHERE session_id = $1")
        .bind(session_id)
        .fetch_all(db)
        .await
}

/// Every lap of the session.
///
/// # Errors
///
/// Database failures.
pub async fn session_laps(db: &PgPool, session_id: i64) -> sqlx::Result<Vec<SessionLapRow>> {
    sqlx::query_as(
        "SELECT driver_id, lap_number, lap_time_ms, is_pit_out, compound::text AS compound, tyre_life, \
                (extract(epoch FROM date_start) * 1000000)::int8 AS date_start_us \
         FROM lap_times WHERE session_id = $1",
    )
    .bind(session_id)
    .fetch_all(db)
    .await
}

/// One driver's laps in the session, by lap number.
///
/// # Errors
///
/// Database failures.
pub async fn driver_laps(db: &PgPool, session_id: i64, driver_id: i64) -> sqlx::Result<Vec<DriverLapRow>> {
    sqlx::query_as(
        "SELECT lap_number, lap_time_ms, (extract(epoch FROM date_start) * 1000000)::int8 AS date_start_us, \
                is_pit_out, sector1_ms, sector2_ms, sector3_ms \
         FROM lap_times WHERE session_id = $1 AND driver_id = $2 ORDER BY lap_number",
    )
    .bind(session_id)
    .bind(driver_id)
    .fetch_all(db)
    .await
}

/// The driver's car number, code and team colour in the session. `None` when
/// the driver wasn't entered (or has no team row, as in Python's inner join).
///
/// # Errors
///
/// Database failures.
pub async fn session_driver(
    db: &PgPool,
    session_id: i64,
    driver_id: i64,
) -> sqlx::Result<Option<SessionDriverRow>> {
    sqlx::query_as(
        "SELECT sd.car_number, d.code, t.color_hex \
         FROM session_drivers sd \
         JOIN drivers d ON d.id = sd.driver_id \
         JOIN teams t ON t.id = sd.team_id \
         WHERE sd.session_id = $1 AND sd.driver_id = $2",
    )
    .bind(session_id)
    .bind(driver_id)
    .fetch_optional(db)
    .await
}

/// The circuit of the session's event, if linked.
///
/// # Errors
///
/// Database failures.
pub async fn circuit_for_session(db: &PgPool, session_id: i64) -> sqlx::Result<Option<CircuitRow>> {
    sqlx::query_as(
        "SELECT c.length_km::float8 AS length_km, c.sector_fractions, c.corners \
         FROM circuits c \
         JOIN events e ON e.circuit_id = c.id \
         JOIN sessions s ON s.event_id = e.id \
         WHERE s.id = $1 LIMIT 1",
    )
    .bind(session_id)
    .fetch_optional(db)
    .await
}

/// The cached telemetry of one lap, if the cache has it.
///
/// # Errors
///
/// Database failures.
pub async fn cached_lap(
    db: &PgPool,
    session_id: i64,
    driver_id: i64,
    lap_number: i32,
) -> sqlx::Result<Option<TelemetryRow>> {
    sqlx::query_as(
        "SELECT lap_duration, samples FROM car_telemetry \
         WHERE session_id = $1 AND driver_id = $2 AND lap_number = $3 LIMIT 1",
    )
    .bind(session_id)
    .bind(driver_id)
    .bind(lap_number)
    .fetch_optional(db)
    .await
}

/// `SELECT 1`, for `/healthz`.
///
/// # Errors
///
/// When the database can't be reached.
pub async fn ping(db: &PgPool) -> sqlx::Result<()> {
    sqlx::query("SELECT 1").execute(db).await.map(|_| ())
}
