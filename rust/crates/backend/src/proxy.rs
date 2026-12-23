//! Forwarding to the Python backend.
//!
//! This backend serves the routes it has ported and forwards everything else
//! (sessions, drivers, AI chat, the other charts...) to the Python backend
//! unchanged. The Next.js app can then point its one API base URL at this
//! server and keep working. Responses stream through, so the AI chat's
//! server-sent events still arrive as they are written.

use axum::body::Body;
use axum::extract::Request;
use axum::http::{HeaderMap, HeaderName, HeaderValue, header};
use axum::response::{IntoResponse, Response};

use crate::error::{ApiError, Problem, problem_response};
use crate::middleware::BACKEND;

/// Headers that describe one connection, not the message, so they are not
/// passed on (RFC 9110 section 7.6.1).
const HOP_BY_HOP: [HeaderName; 7] = [
    header::CONNECTION,
    HeaderName::from_static("keep-alive"),
    header::PROXY_AUTHENTICATE,
    header::PROXY_AUTHORIZATION,
    header::TE,
    header::TRAILER,
    header::TRANSFER_ENCODING,
];

/// Forwards `request` to the Python backend at `base` (for example
/// `http://localhost:8000`) and returns its response, marked
/// `X-Backend: python-proxy`. Without a `base` the route doesn't exist here:
/// 404, as for any unknown path.
pub async fn forward(client: &reqwest::Client, base: Option<&str>, request: Request) -> Response {
    let Some(base) = base else {
        return problem_response(axum::http::StatusCode::NOT_FOUND, Problem::route_not_found());
    };
    match send(client, base, request).await {
        Ok(response) => response,
        Err(err) => {
            tracing::warn!(error = %err, base, "python backend unreachable");
            ApiError::Upstream(format!("the Python backend at {base} could not be reached")).into_response()
        }
    }
}

async fn send(client: &reqwest::Client, base: &str, request: Request) -> Result<Response, reqwest::Error> {
    let (parts, body) = request.into_parts();
    let path = parts.uri.path_and_query().map_or("/", |pq| pq.as_str());
    let mut headers = parts.headers;
    strip(&mut headers);
    headers.remove(header::HOST);

    let upstream = client
        .request(parts.method, format!("{base}{path}"))
        .headers(headers)
        .body(reqwest::Body::wrap_stream(body.into_data_stream()))
        .send()
        .await?;

    let status = upstream.status();
    let mut headers = upstream.headers().clone();
    strip(&mut headers);
    // This server's CORS layer answers for both backends; the Python
    // backend's own CORS headers would be duplicates.
    let cors: Vec<HeaderName> =
        headers.keys().filter(|name| name.as_str().starts_with("access-control-")).cloned().collect();
    for name in cors {
        headers.remove(name);
    }
    headers.insert(BACKEND, HeaderValue::from_static("python-proxy"));

    let mut response = Response::new(Body::from_stream(upstream.bytes_stream()));
    *response.status_mut() = status;
    *response.headers_mut() = headers;
    Ok(response)
}

fn strip(headers: &mut HeaderMap) {
    for name in &HOP_BY_HOP {
        headers.remove(name);
    }
}
