//! How the client talks HTTP. A trait, so tests can swap in canned responses.

use std::time::Duration;

/// The parts of an HTTP response the client looks at.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    /// HTTP status code, e.g. 200 or 404.
    pub status: u16,
    /// Response body as text.
    pub body: String,
}

/// A request that got no HTTP answer at all (timeout, DNS, refused
/// connection, broken body). The client retries these.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportError(pub String);

impl std::fmt::Display for TransportError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TransportError {}

/// Sends one GET request.
///
/// A *trait* is Rust's interface: anything that implements `get` can be
/// handed to the client. `Send + Sync` (thread-safe) is required so a client
/// can be shared between threads, e.g. by a web server.
pub trait Transport: Send + Sync {
    /// GET `url` with the query parameters in order. Any HTTP status counts as
    /// an answer (`Ok`); only a missing answer is an `Err`.
    ///
    /// # Errors
    ///
    /// [`TransportError`] when no HTTP response arrived.
    fn get(
        &self,
        url: &str,
        query: &[(String, String)],
        timeout: Duration,
    ) -> Result<HttpResponse, TransportError>;
}

/// The real transport, built on the `ureq` HTTP client.
#[derive(Debug, Clone)]
pub struct UreqTransport {
    agent: ureq::Agent,
}

/// Bodies above this size are refused. Full-session `car_data` can be large,
/// so this is well above ureq's 10 MB default.
const MAX_BODY_BYTES: u64 = 512 * 1024 * 1024;

impl UreqTransport {
    /// A transport that reads proxy settings from the usual environment
    /// variables (`HTTPS_PROXY` and friends).
    #[must_use]
    pub fn new() -> Self {
        // By default ureq turns 4xx/5xx into errors; the client wants to see
        // them as ordinary responses and decide itself.
        let config = ureq::Agent::config_builder().http_status_as_error(false).build();
        Self { agent: config.into() }
    }
}

// `Default` lets callers write `UreqTransport::default()`; clippy asks for it
// whenever a type has a no-argument `new`.
impl Default for UreqTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl Transport for UreqTransport {
    fn get(
        &self,
        url: &str,
        query: &[(String, String)],
        timeout: Duration,
    ) -> Result<HttpResponse, TransportError> {
        let mut request = self.agent.get(url);
        for (key, value) in query {
            request = request.query(key, value);
        }
        let mut response = request
            .config()
            .timeout_global(Some(timeout))
            .build()
            .call()
            .map_err(|err| TransportError(err.to_string()))?;
        let status = response.status().as_u16();
        let body = response
            .body_mut()
            .with_config()
            .limit(MAX_BODY_BYTES)
            .read_to_string()
            .map_err(|err| TransportError(err.to_string()))?;
        Ok(HttpResponse { status, body })
    }
}
