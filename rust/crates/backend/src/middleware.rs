//! Request-scoped middleware, matching the Python backend's
//! `app/core/middleware.py`: a request id on every request and response, the
//! `API-Version` header under `/api/vN/`, and one log line per request.

use std::time::Instant;

use axum::extract::Request;
use axum::http::{HeaderName, HeaderValue};
use axum::middleware::Next;
use axum::response::Response;

/// Header carrying the request id, read from the client or minted.
pub const REQUEST_ID: HeaderName = HeaderName::from_static("x-request-id");
/// Header naming which backend produced the response: `rust`, or
/// `python-proxy` when the request was forwarded to the Python backend.
pub const BACKEND: HeaderName = HeaderName::from_static("x-backend");
const API_VERSION: HeaderName = HeaderName::from_static("api-version");

/// The id of the request being served, stored in the request's extensions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RequestId(String);

impl RequestId {
    /// The id as text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Takes `X-Request-ID` from the client or mints a ULID, makes it available
/// to handlers and echoes it on the response.
pub async fn request_id(mut request: Request, next: Next) -> Response {
    let id = request
        .headers()
        .get(&REQUEST_ID)
        .and_then(|v| v.to_str().ok())
        .filter(|v| !v.is_empty())
        .map_or_else(|| ulid::Ulid::generate().to_string(), str::to_owned);
    // Forwarded requests carry the same id to the Python backend.
    if let Ok(value) = HeaderValue::from_str(&id) {
        request.headers_mut().insert(REQUEST_ID, value.clone());
        request.extensions_mut().insert(RequestId(id));
        let mut response = next.run(request).await;
        response.headers_mut().insert(REQUEST_ID, value);
        return response;
    }
    next.run(request).await
}

/// `API-Version: 1` on every response under `/api/v1/`.
pub async fn api_version(request: Request, next: Next) -> Response {
    let version = api_version_of(request.uri().path()).map(str::to_owned);
    let mut response = next.run(request).await;
    if let Some(v) = version.and_then(|v| HeaderValue::from_str(&v).ok()) {
        response.headers_mut().insert(API_VERSION, v);
    }
    response
}

/// `"1"` for `/api/v1/...`; `None` for other paths.
fn api_version_of(path: &str) -> Option<&str> {
    let rest = path.strip_prefix("/api/v")?;
    let version = rest.split('/').next()?;
    (!version.is_empty() && version.bytes().all(|b| b.is_ascii_digit())).then_some(version)
}

/// Marks responses built here with `X-Backend: rust` (the proxy marks its own).
pub async fn backend_marker(request: Request, next: Next) -> Response {
    let mut response = next.run(request).await;
    response.headers_mut().entry(BACKEND).or_insert(HeaderValue::from_static("rust"));
    response
}

/// One log line per request: method, path, status and latency.
pub async fn access_log(request: Request, next: Next) -> Response {
    let start = Instant::now();
    let method = request.method().clone();
    let path = request.uri().path().to_owned();
    let response = next.run(request).await;
    tracing::info!(
        %method,
        path,
        status = response.status().as_u16(),
        latency_ms = start.elapsed().as_secs_f64() * 1000.0,
        "http.request"
    );
    response
}

#[cfg(test)]
mod tests {
    use super::api_version_of;

    #[test]
    fn reads_the_version_from_the_path() {
        assert_eq!(api_version_of("/api/v1/_ping"), Some("1"));
        assert_eq!(api_version_of("/api/v12"), Some("12"));
        assert_eq!(api_version_of("/api/vx/a"), None);
        assert_eq!(api_version_of("/healthz"), None);
    }
}
