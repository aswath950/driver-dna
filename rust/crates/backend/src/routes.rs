//! The HTTP handlers. Paths, query parameters and response bodies follow the
//! Python backend's routers (`backend/app/main.py`,
//! `backend/app/api/v1/routers/analytics.py`), so a client can't tell which
//! backend answered, apart from the `X-Backend` header.

use axum::Json;
use axum::extract::rejection::PathRejection;
use axum::extract::{Path, Query, Request, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::AppState;
use crate::analytics::{self, CarNumbers};
use crate::compare::{self, Outcome};
use crate::db;
use crate::error::ApiError;
use crate::figure::Channel;
use crate::proxy;

/// `GET /healthz`: liveness plus a database ping (503 when the ping fails).
pub async fn healthz(State(state): State<AppState>) -> Response {
    let db_ok = db::ping(&state.db).await.is_ok();
    if !db_ok {
        tracing::warn!("healthz.db_unavailable");
    }
    let body = json!({
        "status": if db_ok { "ok" } else { "unavailable" },
        "env": state.config.env,
        "version": state.config.api_version,
        "db": if db_ok { "ok" } else { "error" },
    });
    let status = if db_ok { StatusCode::OK } else { StatusCode::SERVICE_UNAVAILABLE };
    (status, Json(body)).into_response()
}

/// `GET /`: where things are.
pub async fn root(State(state): State<AppState>) -> Json<Value> {
    Json(json!({
        "name": state.config.api_title,
        "docs": "/docs",
        "openapi": "/openapi.json",
        "health": "/healthz",
        "api_v1": "/api/v1/_ping",
    }))
}

/// `GET /api/v1/_ping`.
pub async fn ping() -> Json<Value> {
    Json(json!({"pong": "ok"}))
}

/// Query of `.../analytics/rolling-pace`.
#[derive(Debug, Deserialize)]
pub struct WindowQuery {
    /// Rolling-window size in laps, 1 to 50.
    window: Option<usize>,
}

/// `GET /api/v1/sessions/{session_id}/analytics/rolling-pace?window=5`
///
/// # Errors
///
/// 422 for a bad id or window, 404 for an unknown session, 503 when its laps
/// aren't loaded.
pub async fn rolling_pace(
    State(state): State<AppState>,
    path: Result<Path<i64>, PathRejection>,
    query: Result<Query<WindowQuery>, axum::extract::rejection::QueryRejection>,
) -> Result<Json<Vec<analytics::RollingPaceRow>>, ApiError> {
    let session_id = session_id(path)?;
    let window = query?.0.window.unwrap_or(5);
    if !(1..=50).contains(&window) {
        return Err(ApiError::Validation(format!("window must be between 1 and 50, got {window}")));
    }
    analysis(&state, session_id, move |a, cars| analytics::rolling_pace_rows(a, window, cars)).await.map(Json)
}

/// `GET /api/v1/sessions/{session_id}/analytics/gap-to-leader`
///
/// # Errors
///
/// As [`rolling_pace`].
pub async fn gap_to_leader(
    State(state): State<AppState>,
    path: Result<Path<i64>, PathRejection>,
) -> Result<Json<Vec<analytics::GapRow>>, ApiError> {
    analysis(&state, session_id(path)?, analytics::gap_to_leader_rows).await.map(Json)
}

/// `GET /api/v1/sessions/{session_id}/analytics/undercuts`
///
/// # Errors
///
/// As [`rolling_pace`].
pub async fn undercuts(
    State(state): State<AppState>,
    path: Result<Path<i64>, PathRejection>,
) -> Result<Json<Vec<analytics::UndercutEvent>>, ApiError> {
    analysis(&state, session_id(path)?, analytics::undercut_events).await.map(Json)
}

/// `GET /api/v1/sessions/{session_id}/analytics/tyre-degradation`
///
/// # Errors
///
/// As [`rolling_pace`].
pub async fn tyre_degradation(
    State(state): State<AppState>,
    path: Result<Path<i64>, PathRejection>,
) -> Result<Json<Vec<analytics::DegradationRow>>, ApiError> {
    analysis(&state, session_id(path)?, analytics::degradation_rows).await.map(Json)
}

/// Query of `.../compare`.
#[derive(Debug, Deserialize)]
pub struct CompareQuery {
    driver_a: i64,
    driver_b: i64,
    channel: Option<String>,
}

/// `GET /api/v1/sessions/{session_id}/compare?driver_a=1&driver_b=2&channel=Speed`
///
/// Serves the car data channels (Speed, Throttle, Brake, RPM, nGear, DRS)
/// from the telemetry cache. TimeDelta and SpeedTimeDelta, and laps not in
/// the cache yet, are forwarded to the Python backend.
///
/// # Errors
///
/// 422 for bad parameters; otherwise as [`compare::compare`].
pub async fn compare(
    State(state): State<AppState>,
    path: Result<Path<i64>, PathRejection>,
    query: Result<Query<CompareQuery>, axum::extract::rejection::QueryRejection>,
    request: Request,
) -> Result<Response, ApiError> {
    let session_id = session_id(path)?;
    let Query(query) = query?;
    let name = query.channel.as_deref().unwrap_or("Speed");
    let channel = match Channel::from_api_name(name) {
        Some(channel) => channel,
        None if matches!(name, "TimeDelta" | "SpeedTimeDelta") => {
            return Ok(forward_compare(&state, request).await);
        }
        None => return Err(ApiError::Validation(format!("unknown channel {name:?}"))),
    };
    match compare::compare(&state.db, session_id, query.driver_a, query.driver_b, channel).await? {
        Outcome::Served(payload) => Ok(Json(payload).into_response()),
        Outcome::CacheMiss => Ok(forward_compare(&state, request).await),
    }
}

/// Forwards a compare request this backend can't serve. Without a Python
/// backend that's a 503 rather than the fallback's 404: the route exists.
async fn forward_compare(state: &AppState, request: Request) -> Response {
    match state.config.python_backend_url.as_deref() {
        Some(base) => proxy::forward(&state.http, Some(base), request).await,
        None => ApiError::Upstream(
            "this comparison needs the Python backend (telemetry not cached yet, or a time-delta chart), \
             and PYTHON_BACKEND_URL is not set"
                .to_owned(),
        )
        .into_response(),
    }
}

/// Every other path: forwarded to the Python backend, or 404 without one.
pub async fn fallback(State(state): State<AppState>, request: Request) -> Response {
    proxy::forward(&state.http, state.config.python_backend_url.as_deref(), request).await
}

fn session_id(path: Result<Path<i64>, PathRejection>) -> Result<i64, ApiError> {
    path.map(|Path(id)| id).map_err(|rejection| ApiError::Validation(rejection.body_text()))
}

/// Loads the session's laps, builds the analyser and runs `answer` on it.
/// The analysis is CPU work, so it runs on Tokio's blocking pool and leaves
/// the async workers free for other requests.
async fn analysis<T, F>(state: &AppState, session_id: i64, answer: F) -> Result<T, ApiError>
where
    T: Send + 'static,
    F: FnOnce(&race_engine::RaceAnalyser, &CarNumbers) -> T + Send + 'static,
{
    let session = db::session(&state.db, session_id)
        .await?
        .ok_or_else(|| ApiError::not_found_id("session", session_id))?;
    let cars = db::car_numbers(&state.db, session_id)
        .await?
        .into_iter()
        .map(|(driver, number)| {
            number.and_then(|n| u32::try_from(n).ok()).map(|n| (driver, n)).ok_or_else(|| {
                ApiError::Internal(format!("driver {driver} has no car number in session {session_id}"))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let cars = CarNumbers::new(&cars);
    let laps = db::session_laps(&state.db, session_id).await?;
    let start = session.date_start().unwrap_or(analytics::DEFAULT_SESSION_START);

    tokio::task::spawn_blocking(move || {
        let analyser = analytics::build_analyser(&laps, &cars, start).ok_or_else(|| {
            ApiError::Upstream(format!(
                "session {session_id} has no lap data hydrated yet \u{2014} run `python -m app.etl hydrate ...`"
            ))
        })?;
        Ok(answer(&analyser, &cars))
    })
    .await
    .map_err(|e| ApiError::Internal(format!("analysis task failed: {e}")))?
}
