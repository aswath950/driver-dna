//! Resolve a session to a circuit entry in `data/circuits.json` by venue.
//!
//! A Rust port of `src/circuit_venues.py`; the golden tests in
//! `tests/golden.rs` check both give the same answers on the same inputs.
//!
//! GP names stopped identifying venues in 2026 (the "Spanish Grand Prix" moved
//! from Barcelona-Catalunya to the Madring in Madrid, and the "Bahrain Grand
//! Prix" ran at Kuala Lumpur), so entries carry the F1 live-timing
//! `circuit_key` (the OpenF1 `/sessions` and `/meetings` field, stable per
//! venue) and the `locations` spellings F1 uses for the venue. Resolve by key
//! first and fall back to the meeting name only when no key is available or it
//! matches nothing.
//!
//! # Quick start
//!
//! ```
//! use circuit_venues::{Circuit, Circuits, resolve_circuit_name};
//!
//! let mut circuits = Circuits::new();
//! circuits.insert("Spanish Grand Prix".into(), Circuit { circuit_key: Some(15), ..Circuit::default() });
//! circuits.insert("Madring".into(), Circuit { circuit_key: Some(153), ..Circuit::default() });
//!
//! // The key wins over the GP name...
//! assert_eq!(resolve_circuit_name(&circuits, Some(153), Some("Spanish Grand Prix")).as_deref(), Some("Madring"));
//! // ...and OpenF1's "Barcelona Grand Prix" is an alias for the Spanish GP entry.
//! assert_eq!(resolve_circuit_name(&circuits, None, Some("Barcelona Grand Prix")).as_deref(), Some("Spanish Grand Prix"));
//! ```

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

/// One entry of `data/circuits.json`.
///
/// Only the fields this crate reads have names; anything else in the file is
/// kept in `extra` (`#[serde(flatten)]` collects the leftover keys), so a
/// load-and-save round trip loses nothing.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Circuit {
    /// F1 live-timing circuit key, stable per venue. `None` for entries added
    /// before the key was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circuit_key: Option<i64>,
    /// The location spellings F1 uses for this venue (e.g. "Monte Carlo").
    #[serde(default)]
    pub locations: Vec<String>,
    /// Where sector 1 and sector 2 end, as fractions of the lap.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sector_fractions: Option<[f64; 2]>,
    /// Track outline x coordinates.
    #[serde(default)]
    pub x: Vec<f64>,
    /// Track outline y coordinates.
    #[serde(default)]
    pub y: Vec<f64>,
    /// Any other fields in the file, untouched.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

/// All circuits, keyed by the name used in `data/circuits.json`, in file order.
///
/// A type alias is just a shorter name for an existing type. `IndexMap` is a
/// hash map that also remembers insertion order, which is how Python dicts
/// behave.
pub type Circuits = IndexMap<String, Circuit>;

/// OpenF1 occasionally labels a meeting differently from the name used as the
/// key in `data/circuits.json`. These map those OpenF1 meeting names
/// (lower-cased) to the circuits.json keys.
///
/// A `const` slice of pairs is enough for a handful of entries and needs no
/// allocation; a lookup is a linear scan.
pub const CIRCUIT_NAME_ALIASES: &[(&str, &str)] = &[("barcelona grand prix", "Spanish Grand Prix")];

/// Path of `data/circuits.json` in this repository.
///
/// `env!("CARGO_MANIFEST_DIR")` is filled in at compile time with this crate's
/// folder (`rust/crates/circuit_venues`), three levels below the repo root.
/// Like the Python `CIRCUITS_PATH`, it is only right when running from a
/// checkout of the repository.
#[must_use]
pub fn default_circuits_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../data/circuits.json")
}

/// Why [`load_circuits`] failed.
///
/// An enum with one variant per failure, each carrying its cause. Python just
/// lets the `OSError` or `JSONDecodeError` propagate; Rust makes the caller
/// handle both explicitly.
#[derive(Debug)]
pub enum LoadError {
    /// The file exists but could not be read.
    Io(std::io::Error),
    /// The file is not valid circuits JSON.
    Json(serde_json::Error),
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(err) => write!(f, "cannot read circuits file: {err}"),
            Self::Json(err) => write!(f, "invalid circuits file: {err}"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Json(err) => Some(err),
        }
    }
}

/// Load `data/circuits.json` (or `path`). A missing file gives an empty map,
/// as in Python.
///
/// # Errors
///
/// [`LoadError`] when the file exists but can't be read or parsed.
pub fn load_circuits(path: Option<&Path>) -> Result<Circuits, LoadError> {
    // `Option<&Path>` -> an owned `PathBuf` either way, so both branches have one type.
    let path = path.map_or_else(default_circuits_path, Path::to_path_buf);
    if !path.exists() {
        return Ok(Circuits::new());
    }
    let text = std::fs::read_to_string(&path).map_err(LoadError::Io)?;
    serde_json::from_str(&text).map_err(LoadError::Json)
}

/// Normalise an OpenF1 `circuit_key` value to an integer, the way Python's
/// `int(value)` would, or `None` when that would fail.
///
/// Takes a JSON value because that is what arrives from OpenF1 or a database
/// row: an integer, a float (truncated towards zero, like `int(9.7)`), a
/// numeric string (`" 12 "`, `"+12"`, `"1_000"`), a bool (`true` is 1, as in
/// Python), or `null`. Anything else, and floats too large for an `i64`, give
/// `None`. (JSON has no NaN; a NaN cell reaches Rust as `null`.)
#[must_use]
pub fn coerce_circuit_key(value: &serde_json::Value) -> Option<i64> {
    use serde_json::Value;
    match value {
        Value::Null | Value::Array(_) | Value::Object(_) => None,
        Value::Bool(b) => Some(i64::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Some(i)
            } else {
                // Floats, and integers too big for i64. `trunc` rounds towards
                // zero like `int()`; the range check stands in for Python's
                // unbounded ints, which an i64 can't hold.
                let f = n.as_f64()?.trunc();
                (-9.223_372_036_854_776e18..9.223_372_036_854_776e18).contains(&f)
                    .then_some(f as i64)
            }
        }
        Value::String(s) => parse_python_int(s),
    }
}

/// `int(text)` for a base-10 string: surrounding whitespace, one sign, and
/// single underscores between digits are allowed.
fn parse_python_int(text: &str) -> Option<i64> {
    let text = text.trim();
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
        || !digits.bytes().all(|b| b.is_ascii_digit() || b == b'_')
    {
        return None;
    }
    let cleaned: String = digits.chars().filter(|&c| c != '_').collect();
    // Parse with the sign attached so i64::MIN still fits.
    let signed = if negative { format!("-{cleaned}") } else { cleaned };
    signed.parse().ok()
}

/// Map an OpenF1 meeting name to its circuits.json name: the alias target when
/// one applies, otherwise `name` itself.
///
/// The result borrows from either `name` or the `'static` alias table. The
/// elided lifetime ties it to `name`; a `'static` string fits anywhere.
#[must_use]
pub fn canonical_circuit_name(name: Option<&str>) -> Option<&str> {
    let name = name?;
    let key = name.trim().to_lowercase();
    let alias = CIRCUIT_NAME_ALIASES.iter().find(|(from, _)| *from == key).map(|&(_, to)| to);
    Some(alias.unwrap_or(name))
}

/// The `circuits` key for a session's venue, or `None` for a venue we hold no
/// entry for.
///
/// 1. A `circuit_key` that matches an entry's `circuit_key` wins over the name
///    (the first such entry, in file order).
/// 2. Otherwise the aliased meeting name is looked up. If `circuits` has that
///    name but for a different `circuit_key`, this is a venue we hold no entry
///    for, racing under a GP name we hold for another venue: return `None`
///    rather than borrow that venue's geometry.
/// 3. Otherwise return the aliased name, which may not be in `circuits`
///    (callers keep their own handling for that case).
///
/// Pass raw OpenF1 values through [`coerce_circuit_key`] first.
#[must_use]
pub fn resolve_circuit_name(
    circuits: &Circuits,
    circuit_key: Option<i64>,
    meeting_name: Option<&str>,
) -> Option<String> {
    if let Some(key) = circuit_key {
        // `find` stops at the first match, like Python's early `return`.
        if let Some((name, _)) = circuits.iter().find(|(_, body)| body.circuit_key == Some(key)) {
            return Some(name.clone());
        }
    }
    let canonical = canonical_circuit_name(meeting_name).filter(|name| !name.is_empty())?;
    // `if let` with a tuple pattern only runs the body when both are `Some`.
    if let (Some(entry), Some(key)) = (circuits.get(canonical), circuit_key) {
        if entry.circuit_key.is_some_and(|held| held != key) {
            return None;
        }
    }
    Some(canonical.to_owned())
}

/// The casefolded F1 location spellings for an entry; empty when the name is
/// unknown.
///
/// Returns a `BTreeSet` (sorted, so the order is stable) where Python returns a
/// `frozenset`.
#[must_use]
pub fn circuit_locations(circuits: &Circuits, name: Option<&str>) -> BTreeSet<String> {
    name.and_then(|name| circuits.get(name))
        .map(|entry| entry.locations.iter().map(|loc| casefold(loc)).collect())
        .unwrap_or_default()
}

/// Python's `str.casefold`, close enough for place names.
///
/// Rust's `to_lowercase` matches `casefold` except for a few letters that
/// casefold expands or merges further; the two that can appear in a European
/// place name are handled here.
fn casefold(text: &str) -> String {
    text.to_lowercase().replace('ß', "ss").replace('ς', "σ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn entry(key: Option<i64>) -> Circuit {
        Circuit { circuit_key: key, ..Circuit::default() }
    }

    #[test]
    fn name_conflict_returns_none() {
        // Key 12 is Kuala Lumpur; we only hold Sakhir under the Bahrain name.
        let circuits: Circuits = [("Bahrain Grand Prix".to_owned(), entry(Some(63)))].into_iter().collect();
        assert_eq!(resolve_circuit_name(&circuits, Some(12), Some("Bahrain Grand Prix")), None);
        // Without a key the name still resolves.
        assert_eq!(
            resolve_circuit_name(&circuits, None, Some("Bahrain Grand Prix")).as_deref(),
            Some("Bahrain Grand Prix")
        );
    }

    #[test]
    fn coerces_like_python_int() {
        assert_eq!(coerce_circuit_key(&json!(9)), Some(9));
        assert_eq!(coerce_circuit_key(&json!(-9.7)), Some(-9));
        assert_eq!(coerce_circuit_key(&json!(" +1_000 ")), Some(1000));
        assert_eq!(coerce_circuit_key(&json!("1__0")), None);
        assert_eq!(coerce_circuit_key(&json!("9.0")), None);
        assert_eq!(coerce_circuit_key(&json!(true)), Some(1));
        assert_eq!(coerce_circuit_key(&json!(1e300)), None);
        assert_eq!(coerce_circuit_key(&serde_json::Value::from(f64::NAN)), None);
    }

    #[test]
    fn casefold_handles_sharp_s() {
        assert_eq!(casefold("Straße"), "strasse");
    }
}
