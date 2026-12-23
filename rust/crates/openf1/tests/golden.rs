//! Golden tests: the Rust client must behave like the Python `src/openf1.py`
//! when both get the same HTTP responses.
//!
//! `rust/scripts/golden_openf1.py` queues made-up OpenF1 responses (and
//! timeouts), runs a list of client calls through the Python client and saves
//! what happened. Each test here replays those responses through the Rust
//! client with a fake [`Transport`] and checks, call by call:
//!
//! * the same requests: endpoint and query parameters, in order;
//! * the same backoff sleeps;
//! * the same result: rows (field by field), session status, or error;
//! * for live clients, the same watermarks afterwards.
//!
//! The responses are **not recordings of the live API**: the cloud sessions
//! this was built in can't reach api.openf1.org. They follow OpenF1's
//! documented shapes, but nothing here proves the real API still sends them.
//!
//! The one place Rust deliberately differs is listed per call under
//! `known_differences` (see the generator): dates pandas turns into NaT
//! because they are written without a fraction of a second. There Rust must
//! return the correctly parsed date instead.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use openf1::{
    BASE_URL, Historical, HttpResponse, Live, OpenF1Client, OpenF1Error, SessionKey, SessionStatus,
    Transport, TransportError,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};

#[derive(Deserialize)]
struct Fixture {
    scenarios: Vec<Scenario>,
}

#[derive(Deserialize)]
struct Scenario {
    name: String,
    mode: String,
    strict: bool,
    responses: Vec<ResponseSpec>,
    calls: Vec<Call>,
}

#[derive(Deserialize, Clone)]
struct ResponseSpec {
    status: Option<u16>,
    body: Option<String>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct Call {
    method: String,
    args: Map<String, Value>,
    requests: Vec<Request>,
    sleeps: Vec<f64>,
    result: Value,
    known_differences: Vec<KnownDifference>,
    watermarks: Option<BTreeMap<String, Option<String>>>,
}

#[derive(Deserialize, Debug, PartialEq, Eq)]
struct Request {
    endpoint: String,
    params: Vec<(String, String)>,
}

#[derive(Deserialize)]
struct KnownDifference {
    row: usize,
    field: String,
    rust: i64,
}

static FIXTURE: LazyLock<Fixture> = LazyLock::new(|| {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/golden/openf1.json");
    let text =
        std::fs::read_to_string(path).expect("golden fixture missing: run rust/scripts/golden_openf1.py");
    serde_json::from_str(&text).expect("golden fixture is not valid")
});

// ---------------------------------------------------------------------------
// A fake transport: hands out the queued responses and logs each request.
// `Arc<Mutex<..>>` is shared ownership plus a lock, so the test keeps a handle
// to the log while the client owns the transport.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct FakeState {
    queue: VecDeque<ResponseSpec>,
    log: Vec<Request>,
}

#[derive(Clone, Default)]
struct FakeTransport(Arc<Mutex<FakeState>>);

impl Transport for FakeTransport {
    fn get(
        &self,
        url: &str,
        query: &[(String, String)],
        _timeout: Duration,
    ) -> Result<HttpResponse, TransportError> {
        let mut state = self.0.lock().unwrap();
        let endpoint =
            url.strip_prefix(BASE_URL).and_then(|rest| rest.strip_prefix('/')).expect("unexpected url");
        state.log.push(Request { endpoint: endpoint.to_owned(), params: query.to_vec() });
        let spec = state.queue.pop_front().expect("client made more requests than Python did");
        match spec.error.as_deref() {
            Some(kind) => Err(TransportError(format!("fake {kind}"))),
            None => Ok(HttpResponse { status: spec.status.unwrap(), body: spec.body.unwrap_or_default() }),
        }
    }
}

/// A historical or a live client. The two are different types in Rust, so a
/// test that handles both needs an enum.
enum AnyClient {
    Historical(OpenF1Client<Historical>),
    Live(OpenF1Client<Live>),
}

fn session_key(args: &Map<String, Value>) -> SessionKey {
    match &args["session_key"] {
        Value::String(s) if s == "latest" => SessionKey::Latest,
        v => SessionKey::Number(u32::try_from(v.as_u64().unwrap()).unwrap()),
    }
}

fn opt_u32(args: &Map<String, Value>, key: &str) -> Option<u32> {
    args.get(key).and_then(Value::as_u64).map(|v| u32::try_from(v).unwrap())
}

fn opt_str<'a>(args: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

/// Rows as JSON records with null fields dropped (as the fixture stores them).
fn rows<T: serde::Serialize>(result: Result<Vec<T>, OpenF1Error>) -> Value {
    match result {
        Ok(rows) => {
            let records = rows
                .iter()
                .map(|row| {
                    let Value::Object(map) = serde_json::to_value(row).unwrap() else { unreachable!() };
                    Value::Object(map.into_iter().filter(|(_, v)| !v.is_null()).collect())
                })
                .collect();
            json!({ "rows": Value::Array(records) })
        }
        Err(err) => error_json(&err),
    }
}

fn error_json(err: &OpenF1Error) -> Value {
    match err {
        OpenF1Error::Auth { message, detail } => {
            json!({"error": "auth", "message": message, "detail": detail})
        }
        OpenF1Error::Unavailable(_) => json!({"error": "unavailable"}),
    }
}

/// Calls available on both kinds of client. `<M>` makes this one function work
/// for `OpenF1Client<Historical>` and `OpenF1Client<Live>` alike.
fn call_historical<M>(client: &OpenF1Client<M>, method: &str, args: &Map<String, Value>) -> Option<Value> {
    Some(match method {
        "get_laps" => rows(client.get_laps(session_key(args))),
        "get_stints" => rows(client.get_stints(session_key(args))),
        "get_position" => rows(client.get_position(session_key(args))),
        "get_session_result" => rows(client.get_session_result(session_key(args))),
        "get_drivers" => rows(client.get_drivers(session_key(args))),
        "get_car_data" => rows(client.get_car_data(
            session_key(args),
            opt_u32(args, "driver_number"),
            opt_str(args, "date_gte"),
            opt_str(args, "date_lte"),
        )),
        "get_location" => rows(client.get_location(
            session_key(args),
            opt_u32(args, "driver_number"),
            opt_str(args, "date_gte"),
            opt_str(args, "date_lte"),
        )),
        "get_sessions" => rows(client.get_sessions(
            i32::try_from(args["year"].as_i64().unwrap()).unwrap(),
            args["grand_prix"].as_str().unwrap(),
        )),
        "session_status" => match client.session_status(opt_u32(args, "session_key").unwrap()) {
            Ok(status) => json!({"status": match status {
                SessionStatus::Exists => "exists",
                SessionStatus::NotFound => "not_found",
                SessionStatus::Unknown => "unknown",
            }}),
            Err(err) => error_json(&err),
        },
        "session_exists" => match client.session_exists(opt_u32(args, "session_key").unwrap()) {
            Ok(exists) => json!({ "exists": exists }),
            Err(err) => error_json(&err),
        },
        _ => return None,
    })
}

fn call(client: &mut AnyClient, method: &str, args: &Map<String, Value>) -> Value {
    match client {
        AnyClient::Historical(c) => {
            call_historical(c, method, args).unwrap_or_else(|| panic!("unknown method {method}"))
        }
        AnyClient::Live(c) => {
            if let Some(result) = call_historical(c, method, args) {
                return result;
            }
            match method {
                "get_live_laps" => rows(c.get_live_laps()),
                "get_live_stints" => rows(c.get_live_stints()),
                "get_live_position" => rows(c.get_live_position()),
                "get_live_car_data" => rows(c.get_live_car_data()),
                "get_live_drivers" => rows(c.get_live_drivers()),
                _ => panic!("unknown method {method}"),
            }
        }
    }
}

/// JSON equality where numbers compare by value, so Python's `44.0` (pandas
/// turns an integer column with gaps into floats) equals Rust's `44`.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => x.len() == y.len() && x.iter().zip(y).all(|(p, q)| same(p, q)),
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| same(v, w)))
        }
        _ => a == b,
    }
}

#[test]
fn rust_client_matches_python_client() {
    let mut calls_checked = 0;
    let mut differences_checked = 0;
    for scenario in &FIXTURE.scenarios {
        let transport = FakeTransport::default();
        transport.0.lock().unwrap().queue = scenario.responses.iter().cloned().collect();
        let sleeps = Arc::new(Mutex::new(Vec::<f64>::new()));
        let recorder = Arc::clone(&sleeps);
        let sleep = move |d: Duration| recorder.lock().unwrap().push(d.as_secs_f64());

        let mut client = match scenario.mode.as_str() {
            "historical" => AnyClient::Historical(
                OpenF1Client::historical()
                    .strict(scenario.strict)
                    .with_transport(transport.clone())
                    .with_sleep(sleep),
            ),
            _ => AnyClient::Live(
                OpenF1Client::live()
                    .strict(scenario.strict)
                    .with_transport(transport.clone())
                    .with_sleep(sleep),
            ),
        };

        for (i, expected) in scenario.calls.iter().enumerate() {
            let what = format!("{} call {i} ({})", scenario.name, expected.method);
            transport.0.lock().unwrap().log.clear();
            sleeps.lock().unwrap().clear();

            let got = call(&mut client, &expected.method, &expected.args);

            assert_eq!(transport.0.lock().unwrap().log, expected.requests, "{what}: requests differ");
            assert_eq!(*sleeps.lock().unwrap(), expected.sleeps, "{what}: backoff sleeps differ");

            let mut want = expected.result.clone();
            for diff in &expected.known_differences {
                want["rows"][diff.row][&diff.field] = json!(diff.rust);
                differences_checked += 1;
            }
            assert!(same(&got, &want), "{what}: result differs\n rust:   {got}\n python: {want}");

            if let (Some(watermarks), AnyClient::Live(c)) = (&expected.watermarks, &client) {
                assert_eq!(c.lap_watermark(), watermarks["laps"].as_deref(), "{what}: lap watermark");
                assert_eq!(c.stint_watermark(), watermarks["stints"].as_deref(), "{what}: stint watermark");
                assert_eq!(
                    c.position_watermark(),
                    watermarks["positions"].as_deref(),
                    "{what}: position watermark"
                );
            }
            calls_checked += 1;
        }
        assert!(
            transport.0.lock().unwrap().queue.is_empty(),
            "{}: Rust made fewer requests than Python",
            scenario.name
        );
    }
    println!(
        "{} scenarios, {calls_checked} calls match Python; {differences_checked} dates Rust parses where pandas gives NaT",
        FIXTURE.scenarios.len()
    );
}
