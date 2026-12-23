//! Client for the [OpenF1](https://openf1.org) REST API: historical sessions
//! and live polling, returning typed rows.
//!
//! A Rust port of `src/openf1.py`. Where the Python client returns pandas
//! DataFrames, this one returns `Vec`s of typed structs ([`Lap`], [`Stint`],
//! [`CarSample`], ...). Every field OpenF1 may leave out is an `Option`, and
//! fields this crate doesn't name are kept in each row's `extra` map, so
//! nothing the API sends is lost.
//!
//! The behaviour follows the Python client step by step: the same requests,
//! the same retries with exponential backoff, a 404 read as "no data", a 401
//! raised with OpenF1's own explanation, and a *strict* mode that turns
//! exhausted retries into an error instead of an empty result. The golden
//! tests in `tests/golden.rs` replay the same recorded responses through both
//! clients and check they make the same requests and return the same rows.
//!
//! # Historical and live clients
//!
//! Python picks the mode with a string and checks it at run time
//! (`get_live_laps` raises `RuntimeError` on a historical client). Here the
//! mode is a *type parameter*: [`OpenF1Client<Historical>`] simply has no
//! `get_live_*` methods, so calling one on the wrong client doesn't compile.
//!
//! ```no_run
//! use openf1::{OpenF1Client, SessionKey};
//!
//! # fn main() -> Result<(), openf1::OpenF1Error> {
//! let client = OpenF1Client::historical().strict(true);
//! let sessions = client.get_sessions(2024, "Italian Grand Prix")?;
//! let race = sessions.iter().find(|s| s.session_name.as_deref() == Some("Race")).unwrap();
//! let laps = client.get_laps(race.session_key.unwrap())?;
//! println!("{} laps", laps.len());
//!
//! let mut live = OpenF1Client::live();
//! let new_positions = live.get_live_position()?; // only rows since the last poll
//! # let _ = (SessionKey::Latest, new_positions);
//! # Ok(())
//! # }
//! ```
//!
//! # Testing without the network
//!
//! HTTP goes through the [`Transport`] trait. The default, [`UreqTransport`],
//! makes real requests; tests plug in a fake that returns canned responses
//! (see [`OpenF1Client::with_transport`]), and swap the backoff sleep for a
//! no-op with [`OpenF1Client::with_sleep`].

mod client;
mod error;
mod rows;
mod transport;

pub use client::{Historical, Live, OpenF1Client, SessionKey, SessionStatus};
pub use error::OpenF1Error;
pub use rows::{CarSample, Driver, Lap, LocationSample, PositionSample, Row, Session, SessionResult, Stint};
pub use transport::{HttpResponse, Transport, TransportError, UreqTransport};

/// Base URL of the OpenF1 API, version 1.
pub const BASE_URL: &str = "https://api.openf1.org/v1";
