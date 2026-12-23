//! Typed rows for each OpenF1 endpoint.
//!
//! Each struct names the fields Driver DNA uses (the Python client's required
//! columns plus a few useful extras). Every named field is an `Option`: OpenF1
//! leaves fields out or sends `null`, and the Python client fills a missing
//! column with NaN, which is `None` here. Fields not named are kept in `extra`.
//!
//! Deserialising is *lenient*: a value of the wrong type (say a string where a
//! number belongs) becomes `None` instead of failing the whole response, the
//! way pandas would keep going with a mixed column.

use f1_time::Timestamp;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

/// A row type for one OpenF1 endpoint.
///
/// The `const` is an *associated constant*: each row type says which columns
/// the Python client requires, so the client can warn when a response has
/// none of them, as Python's `validate_dataframe` does.
pub trait Row: DeserializeOwned {
    /// Columns the Python client requires for this endpoint.
    const REQUIRED: &'static [&'static str];
}

// `macro_rules!` writes repetitive code for us. Every row struct gets the same
// derive list and an `extra` map; the macro saves repeating that eight times.
macro_rules! row_struct {
    (
        $(#[$meta:meta])*
        $name:ident, required = [$($req:literal),* $(,)?], {
            $( $(#[$fmeta:meta])* $field:ident : $ty:ty = $how:literal ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
        pub struct $name {
            $(
                $(#[$fmeta])*
                #[serde(default, deserialize_with = $how)]
                pub $field: $ty,
            )*
            /// Every other field OpenF1 sent, unchanged.
            #[serde(flatten)]
            pub extra: Map<String, Value>,
        }

        impl Row for $name {
            const REQUIRED: &'static [&'static str] = &[$($req),*];
        }
    };
}

row_struct! {
    /// A session (practice, qualifying, sprint, race) from `/v1/sessions`.
    Session, required = [], {
        /// Unique session id, the key for every other endpoint.
        session_key: Option<u32> = "whole",
        /// The race weekend this session belongs to.
        meeting_key: Option<u32> = "whole",
        /// e.g. "Race", "Qualifying", "Practice 1".
        session_name: Option<String> = "text",
        /// e.g. "Race", "Qualifying", "Practice".
        session_type: Option<String> = "text",
        /// Scheduled start.
        #[serde(serialize_with = "micros")]
        date_start: Option<Timestamp> = "timestamp",
        /// Scheduled end.
        #[serde(serialize_with = "micros")]
        date_end: Option<Timestamp> = "timestamp",
        /// F1 live-timing venue key (see the `circuit_venues` crate).
        circuit_key: Option<i64> = "whole",
        /// Season.
        year: Option<i32> = "whole",
    }
}

row_struct! {
    /// A driver entry from `/v1/drivers`.
    Driver, required = [], {
        /// Car number.
        driver_number: Option<u32> = "whole",
        /// Three-letter code, e.g. "VER".
        name_acronym: Option<String> = "text",
        /// e.g. "Max VERSTAPPEN".
        full_name: Option<String> = "text",
        /// e.g. "Red Bull Racing".
        team_name: Option<String> = "text",
        /// Hex colour without `#`, e.g. "3671C6".
        team_colour: Option<String> = "text",
        /// Session this entry belongs to.
        session_key: Option<u32> = "whole",
    }
}

row_struct! {
    /// One lap from `/v1/laps`.
    Lap, required = ["driver_number", "lap_number", "lap_duration", "is_pit_out_lap", "st_speed", "session_key", "date_start"], {
        /// Car number.
        driver_number: Option<u32> = "whole",
        /// Lap number, from 1.
        lap_number: Option<u32> = "whole",
        /// Lap time in seconds; OpenF1 leaves it out for lap 1 and some pit laps.
        lap_duration: Option<f64> = "float",
        /// The lap starting from the pit exit.
        is_pit_out_lap: Option<bool> = "boolean",
        /// Speed trap, km/h.
        st_speed: Option<f64> = "float",
        /// Session.
        session_key: Option<u32> = "whole",
        /// When the lap started. The Python client keeps this as text; the Rust
        /// one parses it (an unparsable value becomes `None`).
        #[serde(serialize_with = "micros")]
        date_start: Option<Timestamp> = "timestamp",
        /// Sector 1 time, seconds.
        duration_sector_1: Option<f64> = "float",
        /// Sector 2 time, seconds.
        duration_sector_2: Option<f64> = "float",
        /// Sector 3 time, seconds.
        duration_sector_3: Option<f64> = "float",
    }
}

row_struct! {
    /// One tyre stint from `/v1/stints`.
    Stint, required = ["driver_number", "stint_number", "compound", "tyre_age_at_start", "lap_start", "lap_end", "session_key"], {
        /// Car number.
        driver_number: Option<u32> = "whole",
        /// 1 for the first stint, then +1 per pit stop.
        stint_number: Option<u32> = "whole",
        /// e.g. "SOFT", "MEDIUM", "HARD".
        compound: Option<String> = "text",
        /// Laps already on the tyres at the start of the stint.
        tyre_age_at_start: Option<u32> = "whole",
        /// First lap of the stint.
        lap_start: Option<u32> = "whole",
        /// Last lap of the stint.
        lap_end: Option<u32> = "whole",
        /// Session.
        session_key: Option<u32> = "whole",
    }
}

row_struct! {
    /// One telemetry sample from `/v1/car_data` (~3.7 Hz).
    CarSample, required = ["driver_number", "date", "speed", "throttle", "brake", "n_gear", "rpm", "session_key"], {
        /// Car number.
        driver_number: Option<u32> = "whole",
        /// Sample time.
        #[serde(serialize_with = "micros")]
        date: Option<Timestamp> = "timestamp",
        /// km/h.
        speed: Option<f64> = "float",
        /// Percent.
        throttle: Option<f64> = "float",
        /// 0 or 100.
        brake: Option<f64> = "float",
        /// Gear, 0 for neutral.
        n_gear: Option<f64> = "float",
        /// Engine revolutions per minute.
        rpm: Option<f64> = "float",
        /// DRS status code.
        drs: Option<f64> = "float",
        /// Session.
        session_key: Option<u32> = "whole",
    }
}

row_struct! {
    /// A change of running position from `/v1/position`.
    PositionSample, required = ["driver_number", "position", "date", "session_key", "x", "y"], {
        /// Car number.
        driver_number: Option<u32> = "whole",
        /// Running position, from 1.
        position: Option<u32> = "whole",
        /// When the driver took this position.
        #[serde(serialize_with = "micros")]
        date: Option<Timestamp> = "timestamp",
        /// Session.
        session_key: Option<u32> = "whole",
        /// Listed among the Python client's required columns, though OpenF1's
        /// `/position` doesn't send it.
        x: Option<f64> = "float",
        /// As `x`.
        y: Option<f64> = "float",
    }
}

row_struct! {
    /// A driver's official classification from `/v1/session_result`.
    SessionResult, required = ["driver_number", "position", "dnf", "dns", "dsq", "number_of_laps", "session_key"], {
        /// Car number.
        driver_number: Option<u32> = "whole",
        /// Classified position; `None` when not classified.
        position: Option<u32> = "whole",
        /// Did not finish.
        dnf: Option<bool> = "boolean",
        /// Did not start (qualifying and races only).
        dns: Option<bool> = "boolean",
        /// Disqualified.
        dsq: Option<bool> = "boolean",
        /// Laps completed.
        number_of_laps: Option<u32> = "whole",
        /// Session.
        session_key: Option<u32> = "whole",
    }
}

row_struct! {
    /// A car position on track from `/v1/location` (~3.7 Hz).
    LocationSample, required = ["driver_number", "date", "x", "y", "z", "session_key"], {
        /// Car number.
        driver_number: Option<u32> = "whole",
        /// Sample time.
        #[serde(serialize_with = "micros")]
        date: Option<Timestamp> = "timestamp",
        /// Track coordinates (arbitrary units).
        x: Option<f64> = "float",
        /// As `x`.
        y: Option<f64> = "float",
        /// As `x`.
        z: Option<f64> = "float",
        /// Session.
        session_key: Option<u32> = "whole",
    }
}

// ---------------------------------------------------------------------------
// Lenient field readers, named in `deserialize_with = "..."` above. Each reads
// whatever JSON value is there and keeps it only if it has the right shape.
// ---------------------------------------------------------------------------

/// An integer, also from a whole float such as `44.0` (pandas turns an integer
/// column with gaps into floats).
fn whole<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: TryFrom<i64>,
{
    Ok(match Value::deserialize(deserializer)? {
        Value::Number(n) => n
            .as_i64()
            .or_else(|| n.as_f64().filter(|f| f.fract() == 0.0 && f.abs() < 9.0e15).map(|f| f as i64))
            .and_then(|i| T::try_from(i).ok()),
        _ => None,
    })
}

fn float<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<f64>, D::Error> {
    Ok(Value::deserialize(deserializer)?.as_f64())
}

fn boolean<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<bool>, D::Error> {
    Ok(Value::deserialize(deserializer)?.as_bool())
}

fn text<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    Ok(match Value::deserialize(deserializer)? {
        Value::String(s) => Some(s),
        _ => None,
    })
}

/// An ISO 8601 string, like pandas' `to_datetime(..., errors="coerce")`:
/// anything unparsable becomes `None` (pandas' NaT).
fn timestamp<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Timestamp>, D::Error> {
    Ok(match Value::deserialize(deserializer)? {
        Value::String(s) => Timestamp::parse_iso8601(&s).ok(),
        _ => None,
    })
}

/// Timestamps serialise as integer microseconds since 1970.
#[allow(clippy::ref_option)] // serde hands `serialize_with` a reference to the field
fn micros<S: Serializer>(value: &Option<Timestamp>, serializer: S) -> Result<S::Ok, S::Error> {
    value.map(Timestamp::as_micros).serialize(serializer)
}

/// Python's truthiness for a JSON value: `null`, `false`, `0`, `""`, `[]` and
/// `{}` are false, everything else true.
pub(crate) fn py_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn lenient_fields_keep_going_on_bad_values() {
        let lap: Lap = serde_json::from_value(json!({
            "driver_number": 44.0,
            "lap_number": "three",
            "lap_duration": 91.25,
            "date_start": "not a date",
            "segments_sector_1": [2049, 2051],
        }))
        .unwrap();
        assert_eq!(lap.driver_number, Some(44));
        assert_eq!(lap.lap_number, None);
        assert_eq!(lap.lap_duration, Some(91.25));
        assert_eq!(lap.date_start, None);
        assert_eq!(lap.extra["segments_sector_1"], json!([2049, 2051]));
    }

    #[test]
    fn truthiness_matches_python() {
        for (value, truthy) in [
            (json!(null), false),
            (json!(0), false),
            (json!(0.0), false),
            (json!(""), false),
            (json!([]), false),
            (json!({}), false),
            (json!("no"), true),
            (json!(-1), true),
            (json!([0]), true),
        ] {
            assert_eq!(py_truthy(&value), truthy, "{value}");
        }
    }
}
