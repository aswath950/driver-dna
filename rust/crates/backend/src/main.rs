//! `driver-dna-backend`: starts the Rust web backend.
//!
//! ```text
//! DATABASE_URL=postgresql://dna:dna@localhost:5432/driver_dna \
//! PYTHON_BACKEND_URL=http://localhost:8000 \
//! cargo run -p backend --release
//! ```
//!
//! Settings are environment variables; see `backend::Config`.

use std::net::SocketAddr;
use std::time::Duration;

use backend::{AppState, Config, app};
use sqlx::postgres::PgPoolOptions;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .json()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let config = Config::from_env()?;
    // Connect lazily: the server starts even while the database is down, and
    // `/healthz` reports it, as the Python backend does.
    let db = PgPoolOptions::new()
        .max_connections(10)
        .acquire_timeout(Duration::from_secs(5))
        .connect_lazy(&config.database_url)?;

    let addr = SocketAddr::from(([0, 0, 0, 0], config.port));
    tracing::info!(%addr, env = config.env, python_backend = ?config.python_backend_url, "app.startup");
    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app(AppState::new(db, config)))
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    Ok(())
}
