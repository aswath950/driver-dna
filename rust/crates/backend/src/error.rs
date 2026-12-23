//! Errors as RFC 7807 "problem details", the same envelope the Python backend
//! returns (`app/core/errors.py`):
//!
//! ```json
//! {"type": "https://driver-dna.dev/errors/not_found", "title": "Resource not found",
//!  "status": 404, "detail": "session 99 not found", "instance": "/api/v1/sessions/99/...",
//!  "request_id": "01HW6ABCDEF"}
//! ```
//!
//! A handler returns an [`ApiError`]. Turning it into a response can't see the
//! request, so it only attaches a [`Problem`] to the response; the
//! [`problem_envelope`] middleware, which does see the request, then writes the
//! JSON body with the request's path and id.

use axum::Json;
use axum::extract::{Request, rejection::QueryRejection};
use axum::http::{HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde::Serialize;

use crate::middleware::RequestId;

const ERROR_BASE_URI: &str = "https://driver-dna.dev/errors";

/// The errors handlers can return, one per Python exception class used here.
#[derive(Debug)]
pub enum ApiError {
    /// 404: `NotFoundError(resource, identifier)`.
    NotFound(String),
    /// 400: `BadRequestError`.
    BadRequest(String),
    /// 422: a path or query parameter failed validation.
    Validation(String),
    /// 503: `UpstreamError`, e.g. a session whose laps aren't loaded yet.
    Upstream(String),
    /// 500: anything unexpected (database down, corrupt row...).
    Internal(String),
}

impl ApiError {
    /// `NotFoundError(resource, identifier)` with an integer identifier, which
    /// Python's `repr` prints bare: `session 99 not found`.
    #[must_use]
    pub fn not_found_id(resource: &str, id: i64) -> Self {
        Self::NotFound(format!("{resource} {id} not found"))
    }

    /// `NotFoundError(resource, identifier)` with a string identifier, which
    /// Python's `repr` quotes: `session_driver 'session=1 driver=2' not found`.
    #[must_use]
    pub fn not_found_str(resource: &str, id: &str) -> Self {
        Self::NotFound(format!("{resource} '{id}' not found"))
    }

    fn parts(&self) -> (StatusCode, &'static str, &'static str, &str) {
        match self {
            Self::NotFound(d) => (StatusCode::NOT_FOUND, "not_found", "Resource not found", d),
            Self::BadRequest(d) => (StatusCode::BAD_REQUEST, "bad_request", "Bad request", d),
            Self::Validation(d) => {
                (StatusCode::UNPROCESSABLE_ENTITY, "validation_error", "Request validation failed", d)
            }
            Self::Upstream(d) => {
                (StatusCode::SERVICE_UNAVAILABLE, "upstream_error", "Upstream service unavailable", d)
            }
            Self::Internal(d) => (StatusCode::INTERNAL_SERVER_ERROR, "internal", "Internal server error", d),
        }
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (status, kind, _, detail) = self.parts();
        write!(f, "{} {kind}: {detail}", status.as_u16())
    }
}

impl std::error::Error for ApiError {}

/// Database errors are unexpected here: report them as a 500 and log them.
impl From<sqlx::Error> for ApiError {
    fn from(err: sqlx::Error) -> Self {
        tracing::error!(error = %err, "database error");
        Self::Internal("database error".to_owned())
    }
}

/// A bad query string (missing `driver_a`, `window=abc`...) is a 422, as
/// FastAPI makes it.
impl From<QueryRejection> for ApiError {
    fn from(rejection: QueryRejection) -> Self {
        Self::Validation(rejection.body_text())
    }
}

/// The parts of an envelope known before the request is in view.
#[derive(Debug, Clone)]
pub struct Problem {
    kind: &'static str,
    title: &'static str,
    detail: Option<String>,
}

impl Problem {
    /// A 404 for a path no route matches, worded like Starlette's.
    #[must_use]
    pub fn route_not_found() -> Self {
        Self { kind: "not_found", title: "Resource not found", detail: Some("Not Found".to_owned()) }
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, kind, title, detail) = self.parts();
        let problem = Problem { kind, title, detail: Some(detail.to_owned()) };
        problem_response(status, problem)
    }
}

/// An empty response carrying `problem`, for [`problem_envelope`] to fill in.
#[must_use]
pub fn problem_response(status: StatusCode, problem: Problem) -> Response {
    let mut response = status.into_response();
    response.extensions_mut().insert(problem);
    response
}

#[derive(Serialize)]
struct Envelope<'a> {
    #[serde(rename = "type")]
    kind: String,
    title: &'a str,
    status: u16,
    #[serde(skip_serializing_if = "Option::is_none")]
    detail: Option<&'a str>,
    instance: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    request_id: Option<&'a str>,
}

/// Middleware that writes the JSON body of every [`Problem`] response, with
/// `application/problem+json` as its content type.
pub async fn problem_envelope(request: Request, next: Next) -> Response {
    let path = request.uri().path().to_owned();
    let request_id = request.extensions().get::<RequestId>().cloned();
    let response = next.run(request).await;
    let Some(problem) = response.extensions().get::<Problem>().cloned() else {
        return response;
    };
    let status = response.status();
    let envelope = Envelope {
        kind: format!("{ERROR_BASE_URI}/{}", problem.kind),
        title: problem.title,
        status: status.as_u16(),
        detail: problem.detail.as_deref(),
        instance: &path,
        request_id: request_id.as_ref().map(RequestId::as_str),
    };
    let (mut parts, _) = response.into_parts();
    let mut out = (status, Json(envelope)).into_response();
    // Keep headers set on the error response (none today), then fix the type.
    for (name, value) in parts.headers.drain().filter_map(|(n, v)| n.map(|n| (n, v))) {
        if name != header::CONTENT_TYPE && name != header::CONTENT_LENGTH {
            out.headers_mut().insert(name, value);
        }
    }
    out.headers_mut().insert(header::CONTENT_TYPE, HeaderValue::from_static("application/problem+json"));
    out
}
