//! The client itself: requests, retries, and one method per endpoint.

use std::fmt;
use std::time::Duration;

use log::warn;
use serde_json::{Map, Value};

use crate::BASE_URL;
use crate::error::{OpenF1Error, auth_error};
use crate::rows::{
    CarSample, Driver, Lap, LocationSample, PositionSample, Row, Session, SessionResult, Stint, py_truthy,
};
use crate::transport::{Transport, UreqTransport};

/// Which session a query targets: a numeric key, or `latest` (the session
/// running now, or the most recent one).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionKey {
    /// A specific session.
    Number(u32),
    /// OpenF1's `session_key=latest`.
    Latest,
}

// `From` conversions let callers pass a plain `9161` wherever a method takes
// `impl Into<SessionKey>`.
impl From<u32> for SessionKey {
    fn from(key: u32) -> Self {
        Self::Number(key)
    }
}

impl fmt::Display for SessionKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Number(key) => write!(f, "{key}"),
            Self::Latest => f.write_str("latest"),
        }
    }
}

/// Result of [`OpenF1Client::session_status`]: does OpenF1 know this session?
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionStatus {
    /// OpenF1 returned the session; the key is valid.
    Exists,
    /// OpenF1 answered definitively that there is no such session (404, or an
    /// empty result). A genuinely stale key.
    NotFound,
    /// The check couldn't be completed (timeout, 429/5xx after retries). Not
    /// proof the key is stale.
    Unknown,
}

/// Marker type for a client that queries past sessions. A *zero-sized type*:
/// it holds no data and costs nothing; it only exists to pick which methods
/// the client has.
#[derive(Debug, Clone, Copy, Default)]
pub struct Historical;

/// State for a live client: the newest timestamp seen per endpoint, so each
/// poll asks only for newer rows (Python's `_last_*_ts` attributes).
#[derive(Debug, Clone, Default)]
pub struct Live {
    laps: Option<String>,
    stints: Option<String>,
    positions: Option<String>,
}

type SleepFn = Box<dyn Fn(Duration) + Send + Sync>;

/// Client for the OpenF1 REST API.
///
/// `M` is [`Historical`] or [`Live`]. Both have every historical method; only
/// a live client has the `get_live_*` polling methods.
///
/// **Lenient or strict.** By default a request that fails every retry returns
/// an empty `Vec`, so interactive callers degrade gracefully. With
/// [`strict(true)`](Self::strict) it returns [`OpenF1Error::Unavailable`]
/// instead: batch jobs want that, because an empty result is otherwise
/// indistinguishable from "this race has no data".
pub struct OpenF1Client<M = Historical> {
    transport: Box<dyn Transport>,
    timeout: Duration,
    strict: bool,
    retries: u32,
    backoff: f64,
    sleep: SleepFn,
    mode: M,
}

// `dyn Transport` and the sleep closure can't be printed, so `Debug` is written
// by hand instead of derived.
impl<M: fmt::Debug> fmt::Debug for OpenF1Client<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpenF1Client")
            .field("timeout", &self.timeout)
            .field("strict", &self.strict)
            .field("retries", &self.retries)
            .field("backoff", &self.backoff)
            .field("mode", &self.mode)
            .finish_non_exhaustive()
    }
}

impl OpenF1Client<Historical> {
    /// A client for past sessions: lenient, 10 s timeout, 3 tries with
    /// 2 s / 4 s backoff, real HTTP.
    #[must_use]
    pub fn historical() -> Self {
        Self::with_mode(Historical)
    }
}

impl Default for OpenF1Client<Historical> {
    fn default() -> Self {
        Self::historical()
    }
}

// Methods in an `impl<M>` block exist for every mode.
impl<M> OpenF1Client<M> {
    fn with_mode(mode: M) -> Self {
        Self {
            transport: Box::new(UreqTransport::new()),
            timeout: Duration::from_secs(10),
            strict: false,
            retries: 3,
            backoff: 2.0,
            sleep: Box::new(std::thread::sleep),
            mode,
        }
    }

    /// Return [`OpenF1Error::Unavailable`] instead of an empty `Vec` when a
    /// request fails every retry. A *builder* method: it takes the client by
    /// value and hands it back, so calls chain.
    #[must_use]
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// HTTP timeout per request (default 10 s).
    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Attempts per request and the backoff base: after attempt `n` fails the
    /// client waits `backoff^n` seconds (defaults 3 and 2.0, as in Python).
    #[must_use]
    pub fn retries(mut self, retries: u32, backoff: f64) -> Self {
        self.retries = retries;
        self.backoff = backoff;
        self
    }

    /// Use another [`Transport`], e.g. canned responses in tests.
    #[must_use]
    pub fn with_transport(mut self, transport: impl Transport + 'static) -> Self {
        self.transport = Box::new(transport);
        self
    }

    /// Replace the backoff sleep (default `std::thread::sleep`), e.g. with a
    /// no-op in tests.
    #[must_use]
    pub fn with_sleep(mut self, sleep: impl Fn(Duration) + Send + Sync + 'static) -> Self {
        self.sleep = Box::new(sleep);
        self
    }

    /// Whether exhausted retries are an error (see [`strict`](Self::strict)).
    #[must_use]
    pub fn is_strict(&self) -> bool {
        self.strict
    }

    // ------------------------------------------------------------------
    // Internal helpers
    // ------------------------------------------------------------------

    /// Wait before retry number `attempt + 1`, or log the final failure.
    fn backoff_after(&self, what: &str, attempt: u32, error: &str) {
        if attempt < self.retries {
            let delay = self.backoff.powi(i32::try_from(attempt).unwrap_or(i32::MAX));
            warn!(
                "OpenF1 {what} attempt {attempt}/{} failed ({error}), retrying in {delay:.1}s",
                self.retries
            );
            (self.sleep)(Duration::from_secs_f64(delay));
        } else {
            warn!("OpenF1 {what} failed after {} attempts: {error}", self.retries);
        }
    }

    /// GET an endpoint and return its rows as raw JSON objects.
    ///
    /// `Ok(vec![])` means OpenF1 answered with no rows (or 404), a definitive
    /// "no such data". When every attempt fails, a lenient client also returns
    /// `Ok(vec![])` while a strict one returns [`OpenF1Error::Unavailable`].
    fn get_raw(
        &self,
        endpoint: &str,
        params: &[(&str, String)],
    ) -> Result<Vec<Map<String, Value>>, OpenF1Error> {
        let url = format!("{BASE_URL}/{endpoint}");
        let query: Vec<(String, String)> = params.iter().map(|(k, v)| ((*k).to_owned(), v.clone())).collect();
        let mut last_error = String::from("no attempt made");
        for attempt in 1..=self.retries {
            // Each arm either returns for good or yields the error text for
            // this attempt; `match` is an expression, so its value lands in
            // `failure`.
            let failure = match self.transport.get(&url, &query, self.timeout) {
                Err(err) => err.to_string(),
                Ok(resp) if resp.status == 401 => return Err(auth_error(&resp.body)),
                // 404 is a definitive "no such resource" (OpenF1 answers an
                // unknown meeting_name this way): retrying can't change it.
                Ok(resp) if resp.status == 404 => return Ok(Vec::new()),
                Ok(resp) if resp.status >= 400 => format!("HTTP {} for url: {url}", resp.status),
                Ok(resp) => match decode_rows(&resp.body) {
                    Ok(rows) => return Ok(rows),
                    Err(err) => err,
                },
            };
            self.backoff_after(endpoint, attempt, &failure);
            last_error = failure;
        }
        if self.strict {
            return Err(OpenF1Error::Unavailable(format!(
                "OpenF1 /{endpoint} failed after {} attempts: {last_error}",
                self.retries
            )));
        }
        Ok(Vec::new())
    }

    /// [`get_raw`](Self::get_raw), then each row into its typed struct.
    ///
    /// (Python also runs `validate_dataframe`, but after `_clean` has already
    /// added every missing column, so its warning can never fire; there is
    /// nothing to port.)
    fn get_rows<T: Row>(&self, endpoint: &str, params: &[(&str, String)]) -> Result<Vec<T>, OpenF1Error> {
        Ok(typed(self.get_raw(endpoint, params)?))
    }

    // ------------------------------------------------------------------
    // Historical queries (available in both modes)
    // ------------------------------------------------------------------

    /// The sessions of one race weekend, e.g. `get_sessions(2024, "Italian Grand Prix")`.
    ///
    /// `/v1/sessions` can't filter by meeting name, so this first finds the
    /// `meeting_key` via `/v1/meetings`. A rescheduled race appears twice under
    /// the same name (the original, flagged `is_cancelled`, and the one that
    /// ran), so cancelled meetings are skipped and the latest remaining one is
    /// used.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_sessions(&self, year: i32, grand_prix: &str) -> Result<Vec<Session>, OpenF1Error> {
        let meetings =
            self.get_raw("meetings", &[("year", year.to_string()), ("meeting_name", grand_prix.to_owned())])?;
        if !has_column(&meetings, "meeting_key") {
            warn!("OpenF1: no meeting found for '{grand_prix}' {year}");
            return Ok(Vec::new());
        }

        // `Vec<&Map>` borrows the rows instead of copying them.
        let mut meetings: Vec<&Map<String, Value>> = meetings.iter().collect();
        if has_column_refs(&meetings, "is_cancelled") {
            meetings.retain(|m| !m.get("is_cancelled").is_some_and(py_truthy));
            if meetings.is_empty() {
                warn!("OpenF1: '{grand_prix}' {year} was cancelled");
                return Ok(Vec::new());
            }
        }
        // Sort by start date, rows without one last (as pandas does with NaN).
        // `sort_by_key` is stable, so equal keys keep their order.
        meetings.sort_by_key(|m| match m.get("date_start") {
            Some(Value::String(s)) => (0, s.clone()),
            _ => (1, String::new()),
        });

        // `let ... else` binds the pattern or runs the `else` block, which must
        // leave the function. (It can't happen: `meetings` isn't empty here.)
        let Some(last) = meetings.last() else { return Ok(Vec::new()) };
        // Python's `int(...)` would raise on a missing key; Rust logs and
        // returns no sessions instead of crashing.
        let Some(meeting_key) = last.get("meeting_key").and_then(whole_number) else {
            warn!("OpenF1: meeting for '{grand_prix}' {year} has no meeting_key");
            return Ok(Vec::new());
        };
        self.get_rows("sessions", &[("meeting_key", meeting_key.to_string())])
    }

    /// Whether OpenF1 still recognises `session_key`, with three answers so a
    /// failed check isn't mistaken for a stale key.
    ///
    /// Only transient failures are retried; a 404 answers at once.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error::Auth`] on a 401.
    pub fn session_status(&self, session_key: u32) -> Result<SessionStatus, OpenF1Error> {
        let url = format!("{BASE_URL}/sessions");
        let query = [("session_key".to_owned(), session_key.to_string())];
        for attempt in 1..=self.retries {
            let failure = match self.transport.get(&url, &query, self.timeout) {
                Err(err) => err.to_string(),
                Ok(resp) if resp.status == 401 => return Err(auth_error(&resp.body)),
                Ok(resp) if resp.status == 404 => return Ok(SessionStatus::NotFound),
                Ok(resp) if resp.status >= 400 => format!("HTTP {} for url: {url}", resp.status),
                Ok(resp) => match serde_json::from_str::<Value>(&resp.body) {
                    Ok(data) if py_truthy(&data) => return Ok(SessionStatus::Exists),
                    Ok(_) => return Ok(SessionStatus::NotFound),
                    Err(err) => err.to_string(),
                },
            };
            self.backoff_after("session_status", attempt, &failure);
        }
        Ok(SessionStatus::Unknown)
    }

    /// `true` only when OpenF1 definitively still knows `session_key`. Both
    /// "not found" and "couldn't check" give `false`; use
    /// [`session_status`](Self::session_status) to tell them apart.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error::Auth`] on a 401.
    pub fn session_exists(&self, session_key: u32) -> Result<bool, OpenF1Error> {
        Ok(self.session_status(session_key)? == SessionStatus::Exists)
    }

    /// Driver entries (number, acronym, name, team, colour) for a session.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_drivers(&self, session_key: impl Into<SessionKey>) -> Result<Vec<Driver>, OpenF1Error> {
        self.get_rows("drivers", &[("session_key", session_key.into().to_string())])
    }

    /// Every lap of a session.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_laps(&self, session_key: impl Into<SessionKey>) -> Result<Vec<Lap>, OpenF1Error> {
        self.get_rows("laps", &[("session_key", session_key.into().to_string())])
    }

    /// Tyre stints per driver for a session.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_stints(&self, session_key: impl Into<SessionKey>) -> Result<Vec<Stint>, OpenF1Error> {
        self.get_rows("stints", &[("session_key", session_key.into().to_string())])
    }

    /// High-frequency telemetry. `/v1/car_data` can't filter by lap, so pass a
    /// driver and a time window (ISO 8601 text) to keep the response small.
    ///
    /// `since` and `until` are Python's `date_gte` and `date_lte`. They are sent
    /// as `date>` and `date<` (strictly after and before), as the Python client
    /// does.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_car_data(
        &self,
        session_key: impl Into<SessionKey>,
        driver_number: Option<u32>,
        since: Option<&str>,
        until: Option<&str>,
    ) -> Result<Vec<CarSample>, OpenF1Error> {
        self.get_rows("car_data", &window_params(session_key.into(), driver_number, since, until))
    }

    /// Running-position changes for a session.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_position(
        &self,
        session_key: impl Into<SessionKey>,
    ) -> Result<Vec<PositionSample>, OpenF1Error> {
        self.get_rows("position", &[("session_key", session_key.into().to_string())])
    }

    /// The official classification (after penalties), with DNF/DNS/DSQ flags.
    /// Empty when OpenF1 has none for the session.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_session_result(
        &self,
        session_key: impl Into<SessionKey>,
    ) -> Result<Vec<SessionResult>, OpenF1Error> {
        self.get_rows("session_result", &[("session_key", session_key.into().to_string())])
    }

    /// Car coordinates on track (x/y/z), optionally for one driver and a time
    /// window, sent like [`get_car_data`](Self::get_car_data)'s.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_location(
        &self,
        session_key: impl Into<SessionKey>,
        driver_number: Option<u32>,
        since: Option<&str>,
        until: Option<&str>,
    ) -> Result<Vec<LocationSample>, OpenF1Error> {
        self.get_rows("location", &window_params(session_key.into(), driver_number, since, until))
    }
}

impl OpenF1Client<Live> {
    /// A client for polling the running session (`session_key=latest`).
    #[must_use]
    pub fn live() -> Self {
        Self::with_mode(Live::default())
    }

    /// The `date` watermark sent with the next lap poll, if any.
    #[must_use]
    pub fn lap_watermark(&self) -> Option<&str> {
        self.mode.laps.as_deref()
    }

    /// The `date` watermark sent with the next stint poll, if any.
    #[must_use]
    pub fn stint_watermark(&self) -> Option<&str> {
        self.mode.stints.as_deref()
    }

    /// The `date` watermark sent with the next position poll, if any.
    #[must_use]
    pub fn position_watermark(&self) -> Option<&str> {
        self.mode.positions.as_deref()
    }

    /// Drivers of the current session.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_live_drivers(&self) -> Result<Vec<Driver>, OpenF1Error> {
        self.get_drivers(SessionKey::Latest)
    }

    /// Laps of the current session newer than the last poll.
    ///
    /// Takes `&mut self` because it moves the watermark forward. Like the
    /// Python client, the watermark comes from a `date` field and is sent as
    /// `date_gt`. (OpenF1's laps carry `date_start`, not `date`, so in practice
    /// every poll returns every lap; the port keeps that behaviour.)
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_live_laps(&mut self) -> Result<Vec<Lap>, OpenF1Error> {
        let raw = self.get_raw("laps", &live_params(self.mode.laps.as_deref()))?;
        if let Some(newest) = max_raw_date(&raw) {
            self.mode.laps = Some(newest);
        }
        Ok(typed(raw))
    }

    /// Stints of the current session newer than the last poll (same watermark
    /// caveat as [`get_live_laps`](Self::get_live_laps)).
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_live_stints(&mut self) -> Result<Vec<Stint>, OpenF1Error> {
        let raw = self.get_raw("stints", &live_params(self.mode.stints.as_deref()))?;
        if let Some(newest) = max_raw_date(&raw) {
            self.mode.stints = Some(newest);
        }
        Ok(typed(raw))
    }

    /// Telemetry of the current session (no watermark: the whole session).
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_live_car_data(&self) -> Result<Vec<CarSample>, OpenF1Error> {
        self.get_rows("car_data", &[("session_key", SessionKey::Latest.to_string())])
    }

    /// Position changes of the current session newer than the last poll.
    ///
    /// The watermark is the newest parsed `date`, written the way
    /// `str(pd.Timestamp)` writes it, since that is what Python sends.
    ///
    /// # Errors
    ///
    /// [`OpenF1Error`] on a 401, or when a strict client gets no answer.
    pub fn get_live_position(&mut self) -> Result<Vec<PositionSample>, OpenF1Error> {
        let rows: Vec<PositionSample> =
            self.get_rows("position", &live_params(self.mode.positions.as_deref()))?;
        // `filter_map` keeps the `Some` dates; `max` of an empty iterator is `None`.
        if let Some(newest) = rows.iter().filter_map(|row| row.date).max() {
            self.mode.positions = Some(newest.to_pandas_string());
        }
        Ok(rows)
    }
}

// ---------------------------------------------------------------------------
// Free helper functions
// ---------------------------------------------------------------------------

/// Turn a response body into rows, the way `pd.DataFrame(resp.json())` does.
///
/// `null`, `[]`, `{}`, `0` and `""` mean "no rows". A list gives one row per
/// item. Anything else can't become a table (pandas raises `ValueError`), so it
/// counts as a failed attempt and is retried.
fn decode_rows(body: &str) -> Result<Vec<Map<String, Value>>, String> {
    let data: Value = serde_json::from_str(body).map_err(|err| err.to_string())?;
    if !py_truthy(&data) {
        return Ok(Vec::new());
    }
    match data {
        Value::Array(items) => Ok(items
            .into_iter()
            .map(|item| match item {
                Value::Object(map) => map,
                _ => Map::new(), // pandas would give a row with no usable columns
            })
            .collect()),
        other => Err(format!("cannot build rows from a JSON {}", json_kind(&other))),
    }
}

fn json_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// Raw JSON rows into typed rows. Lenient fields mean a JSON object always
/// deserialises; `filter_map` + `ok()` just keeps the types honest.
fn typed<T: Row>(raw: Vec<Map<String, Value>>) -> Vec<T> {
    raw.into_iter().filter_map(|row| serde_json::from_value(Value::Object(row)).ok()).collect()
}

/// A column exists in a pandas frame built from records when any row has it.
fn has_column(rows: &[Map<String, Value>], column: &str) -> bool {
    rows.iter().any(|row| row.contains_key(column))
}

fn has_column_refs(rows: &[&Map<String, Value>], column: &str) -> bool {
    rows.iter().any(|row| row.contains_key(column))
}

/// `int(value)` for a JSON number that is a whole number.
fn whole_number(value: &Value) -> Option<i64> {
    value
        .as_i64()
        .or_else(|| value.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9.0e15).map(|f| f as i64))
}

/// The newest raw `date` text across rows (string comparison, as pandas does
/// for a text column), if any.
fn max_raw_date(rows: &[Map<String, Value>]) -> Option<String> {
    rows.iter().filter_map(|row| row.get("date").and_then(Value::as_str)).max().map(str::to_owned)
}

fn live_params(watermark: Option<&str>) -> Vec<(&'static str, String)> {
    let mut params = vec![("session_key", SessionKey::Latest.to_string())];
    // Python checks the watermark's truthiness, so an empty string is skipped.
    if let Some(ts) = watermark.filter(|ts| !ts.is_empty()) {
        params.push(("date_gt", ts.to_owned()));
    }
    params
}

fn window_params(
    session_key: SessionKey,
    driver_number: Option<u32>,
    since: Option<&str>,
    until: Option<&str>,
) -> Vec<(&'static str, String)> {
    let mut params = vec![("session_key", session_key.to_string())];
    if let Some(driver) = driver_number {
        params.push(("driver_number", driver.to_string()));
    }
    if let Some(from) = since {
        params.push(("date>", from.to_owned()));
    }
    if let Some(to) = until {
        params.push(("date<", to.to_owned()));
    }
    params
}
