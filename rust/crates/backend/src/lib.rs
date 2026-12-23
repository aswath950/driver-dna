//! A Rust web backend for Driver DNA that runs beside the Python (FastAPI)
//! backend, on the same Postgres database and the same REST contract.
//!
//! It serves these routes itself, built on the `race_engine` and
//! `lap_alignment` crates:
//!
//! | Route | Python original |
//! | --- | --- |
//! | `GET /healthz`, `GET /`, `GET /api/v1/_ping` | `app/main.py`, `app/api/v1/__init__.py` |
//! | `GET /api/v1/sessions/{id}/analytics/rolling-pace` | `routers/analytics.py` |
//! | `GET /api/v1/sessions/{id}/analytics/gap-to-leader` | `routers/analytics.py` |
//! | `GET /api/v1/sessions/{id}/analytics/undercuts` | `routers/analytics.py` |
//! | `GET /api/v1/sessions/{id}/analytics/tyre-degradation` | `routers/analytics.py` |
//! | `GET /api/v1/sessions/{id}/compare` (car data channels, cached laps) | `routers/analytics.py` |
//!
//! Everything else is forwarded to the Python backend when
//! `PYTHON_BACKEND_URL` is set (see [`proxy`]), so the Next.js app can switch
//! to this server by changing its API base URL alone.
//!
//! The stack: [axum](https://docs.rs/axum) for HTTP (Tokio's own web
//! framework, with plain async functions as handlers and `tower` middleware),
//! [sqlx](https://docs.rs/sqlx) for Postgres (async, no ORM; plain SQL
//! mapped onto structs), and [reqwest](https://docs.rs/reqwest) to forward
//! requests.

use std::sync::Arc;

use axum::Router;
use axum::http::{HeaderName, HeaderValue, header};
use axum::middleware::from_fn;
use axum::routing::get;
use sqlx::PgPool;
use tower_http::cors::{AllowHeaders, AllowMethods, AllowOrigin, CorsLayer};

pub mod analytics;
pub mod color;
pub mod compare;
pub mod config;
pub mod db;
pub mod error;
pub mod figure;
pub mod middleware;
pub mod proxy;
pub mod routes;

pub use config::Config;

/// What every handler can reach. Cloning is cheap: the pool and the HTTP
/// client are handles to shared state, and the config sits behind an `Arc`.
#[derive(Clone)]
pub struct AppState {
    /// Postgres connection pool.
    pub db: PgPool,
    /// Settings.
    pub config: Arc<Config>,
    /// HTTP client for forwarding to the Python backend.
    pub http: reqwest::Client,
}

impl AppState {
    /// State over `db` with `config`.
    ///
    /// # Panics
    ///
    /// If the HTTP client can't be built (no TLS backend is used, so it can't).
    #[must_use]
    pub fn new(db: PgPool, config: Config) -> Self {
        // The Python backend sits on the same host or private network, so
        // proxy settings in the environment are ignored for it.
        let http = reqwest::Client::builder()
            .no_proxy()
            .connect_timeout(std::time::Duration::from_secs(5))
            .build()
            .expect("an HTTP client without TLS always builds");
        Self { db, config: Arc::new(config), http }
    }
}

/// The application: routes plus middleware.
///
/// Middleware runs outside-in in the order listed in the comment below; axum
/// applies `.layer` calls inside-out, so they appear in reverse.
pub fn app(state: AppState) -> Router {
    let cors = cors(&state.config.cors_origins);
    let sessions = "/api/v1/sessions/{session_id}";
    Router::new()
        .route("/healthz", get(routes::healthz))
        .route("/", get(routes::root))
        .route("/api/v1/_ping", get(routes::ping))
        .route(&format!("{sessions}/analytics/rolling-pace"), get(routes::rolling_pace))
        .route(&format!("{sessions}/analytics/gap-to-leader"), get(routes::gap_to_leader))
        .route(&format!("{sessions}/analytics/undercuts"), get(routes::undercuts))
        .route(&format!("{sessions}/analytics/tyre-degradation"), get(routes::tyre_degradation))
        .route(&format!("{sessions}/compare"), get(routes::compare))
        .fallback(routes::fallback)
        .with_state(state)
        // Request flow: CORS -> access log -> request id -> API-Version ->
        // X-Backend -> error envelope -> handler.
        .layer(from_fn(error::problem_envelope))
        .layer(from_fn(middleware::backend_marker))
        .layer(from_fn(middleware::api_version))
        .layer(from_fn(middleware::request_id))
        .layer(from_fn(middleware::access_log))
        .layer(cors)
}

/// CORS as the Python backend configures it: listed origins, credentials
/// allowed, any method and header, and our response headers readable.
fn cors(origins: &[String]) -> CorsLayer {
    let origins: Vec<HeaderValue> = origins.iter().filter_map(|o| HeaderValue::from_str(o).ok()).collect();
    CorsLayer::new()
        .allow_origin(AllowOrigin::list(origins))
        .allow_credentials(true)
        .allow_methods(AllowMethods::mirror_request())
        .allow_headers(AllowHeaders::mirror_request())
        .expose_headers([
            middleware::REQUEST_ID,
            HeaderName::from_static("api-version"),
            header::RETRY_AFTER,
            middleware::BACKEND,
        ])
}
