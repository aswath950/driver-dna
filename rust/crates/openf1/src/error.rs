//! The errors the client can return.

/// Why an OpenF1 call failed.
///
/// Python uses two exception classes; Rust puts both cases in one enum, and
/// callers `match` on the variant they care about.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OpenF1Error {
    /// OpenF1 answered 401 Unauthorized. Raised on the first 401, never
    /// retried, strict or not.
    ///
    /// `message` carries OpenF1's own explanation when it gave one, so callers
    /// can tell "a live session is in progress, retry later" from "the API now
    /// requires a key". `detail` holds just that explanation.
    Auth {
        /// Full message, e.g. `OpenF1 API returned 401 Unauthorized: <detail>`.
        message: String,
        /// OpenF1's JSON `detail`, else up to 200 characters of the body.
        detail: Option<String>,
    },
    /// A strict client's request failed after every retry (429, 5xx, timeout,
    /// unreadable body). Distinct from an empty result: OpenF1 never answered,
    /// so this is *not* "no such data". Lenient clients return an empty `Vec`
    /// instead.
    Unavailable(String),
}

impl std::fmt::Display for OpenF1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            // One arm with `|` matches either variant and binds `message` in both.
            Self::Auth { message, .. } | Self::Unavailable(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for OpenF1Error {}

const AUTH_GENERIC_MSG: &str =
    "OpenF1 API returned 401 Unauthorized. The API may now require authentication.";
const AUTH_BODY_MAX_CHARS: usize = 200;

/// Build the 401 error from the response body, surfacing OpenF1's reason.
pub(crate) fn auth_error(body: &str) -> OpenF1Error {
    let mut detail = None;
    // `if let Ok(..) = ..` ignores a body that isn't JSON, like Python's
    // `except ValueError`.
    if let Ok(serde_json::Value::Object(map)) = serde_json::from_str::<serde_json::Value>(body) {
        if let Some(value) = map.get("detail").filter(|v| crate::rows::py_truthy(v)) {
            let text = match value {
                serde_json::Value::String(s) => s.trim().to_owned(),
                other => other.to_string(),
            };
            detail = Some(text).filter(|t| !t.is_empty());
        }
    }
    if detail.is_none() {
        let text = body.trim();
        if !text.is_empty() {
            // Count characters, not bytes, like Python's `text[:200]`.
            detail = Some(text.chars().take(AUTH_BODY_MAX_CHARS).collect());
        }
    }
    match detail {
        None => OpenF1Error::Auth { message: AUTH_GENERIC_MSG.to_owned(), detail: None },
        Some(detail) => OpenF1Error::Auth {
            message: format!("OpenF1 API returned 401 Unauthorized: {detail}"),
            detail: Some(detail),
        },
    }
}
