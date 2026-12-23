//! Settings read from environment variables, named as in the Python backend's
//! `app/core/config.py` so one `.env` file can serve both backends.

use std::env;

/// Everything the server needs to start.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Postgres connection string. The Python form
    /// `postgresql+asyncpg://...` is accepted and the driver part dropped.
    pub database_url: String,
    /// Port to listen on.
    pub port: u16,
    /// `local`, `staging`, `production`... Echoed by `/healthz`.
    pub env: String,
    /// Origins allowed to call the API from a browser.
    pub cors_origins: Vec<String>,
    /// Base URL of the Python backend (for example `http://localhost:8000`).
    /// Requests this backend does not serve itself are forwarded there. When
    /// unset they get a 404 (or, for `/compare`, a 503).
    pub python_backend_url: Option<String>,
    /// Echoed by `/healthz`, as `API_VERSION` in Python.
    pub api_version: String,
    /// Shown by `/`, as `API_TITLE` in Python.
    pub api_title: String,
}

impl Config {
    /// Reads the settings from the process environment, with the Python
    /// backend's defaults. `PORT` defaults to 8001 so both backends can run
    /// side by side on one machine.
    ///
    /// # Errors
    ///
    /// A message naming the variable when `PORT` is not a port number.
    pub fn from_env() -> Result<Self, String> {
        Self::from_lookup(|key| env::var(key).ok())
    }

    /// [`Config::from_env`] with a custom variable lookup, for tests.
    ///
    /// # Errors
    ///
    /// As [`Config::from_env`].
    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let or = |key: &str, default: &str| get(key).unwrap_or_else(|| default.to_owned());
        let port = match get("PORT") {
            Some(text) => text.trim().parse().map_err(|_| format!("PORT is not a port number: {text:?}"))?,
            None => 8001,
        };
        let python_backend_url = get("PYTHON_BACKEND_URL")
            .map(|url| url.trim().trim_end_matches('/').to_owned())
            .filter(|url| !url.is_empty());
        Ok(Self {
            database_url: normalise_database_url(&or(
                "DATABASE_URL",
                "postgresql://dna:dna@localhost:5432/driver_dna",
            )),
            port,
            env: or("ENV", "local"),
            cors_origins: or("CORS_ORIGINS", "http://localhost:3000")
                .split(',')
                .map(str::trim)
                .filter(|origin| !origin.is_empty())
                .map(str::to_owned)
                .collect(),
            python_backend_url,
            api_version: or("API_VERSION", "1.0.0"),
            api_title: or("API_TITLE", "Driver DNA API"),
        })
    }
}

/// Drops a SQLAlchemy driver suffix (`postgresql+asyncpg://` becomes
/// `postgresql://`), so the Python backend's `DATABASE_URL` works unchanged.
fn normalise_database_url(url: &str) -> String {
    match url.split_once("://") {
        Some((scheme, rest)) => match scheme.split_once('+') {
            Some((base, _driver)) => format!("{base}://{rest}"),
            None => url.to_owned(),
        },
        None => url.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn config(vars: &[(&str, &str)]) -> Result<Config, String> {
        let map: HashMap<String, String> =
            vars.iter().map(|(k, v)| ((*k).to_owned(), (*v).to_owned())).collect();
        Config::from_lookup(|key| map.get(key).cloned())
    }

    #[test]
    fn defaults_match_the_python_backend() {
        let c = config(&[]).unwrap();
        assert_eq!(c.database_url, "postgresql://dna:dna@localhost:5432/driver_dna");
        assert_eq!(c.port, 8001);
        assert_eq!(c.cors_origins, ["http://localhost:3000"]);
        assert_eq!(c.python_backend_url, None);
        assert_eq!(c.api_version, "1.0.0");
    }

    #[test]
    fn accepts_the_python_database_url_and_lists() {
        let c = config(&[
            ("DATABASE_URL", "postgresql+asyncpg://u:p@db:5432/x"),
            ("CORS_ORIGINS", "http://a.dev, http://b.dev,"),
            ("PYTHON_BACKEND_URL", "http://localhost:8000/"),
            ("PORT", "9000"),
        ])
        .unwrap();
        assert_eq!(c.database_url, "postgresql://u:p@db:5432/x");
        assert_eq!(c.cors_origins, ["http://a.dev", "http://b.dev"]);
        assert_eq!(c.python_backend_url.as_deref(), Some("http://localhost:8000"));
        assert_eq!(c.port, 9000);
    }

    #[test]
    fn rejects_a_bad_port() {
        assert!(config(&[("PORT", "http")]).unwrap_err().contains("PORT"));
    }
}
