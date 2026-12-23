//! A small UTC timestamp type, so the crate needs no date library.

/// A moment in time, stored as whole microseconds since the Unix epoch (UTC).
///
/// OpenF1 timestamps have microsecond precision, so an `i64` of microseconds
/// holds them exactly, while `f64` seconds since 1970 would not (an `f64` has
/// only ~16 significant digits). Every time difference is computed on the
/// integers first and only then turned into `f64` seconds, the same way pandas
/// does it.
///
/// This is a *newtype*: a one-field tuple struct around `i64`. It costs nothing
/// at run time, but the compiler now refuses to mix a timestamp up with any
/// other number. The `derive` line asks the compiler to write the obvious
/// implementations of comparison, hashing, copying and debug printing for us.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Timestamp(i64);

impl Timestamp {
    /// A timestamp `micros` microseconds after 1970-01-01T00:00:00Z.
    ///
    /// `const fn` means it can also run at compile time, for constants.
    #[must_use]
    pub const fn from_micros(micros: i64) -> Self {
        Self(micros)
    }

    /// Microseconds since 1970-01-01T00:00:00Z.
    #[must_use]
    pub const fn as_micros(self) -> i64 {
        self.0
    }

    /// Seconds from `earlier` to `self` (negative when `self` is earlier).
    ///
    /// Matches pandas' `Timedelta.total_seconds()`: an exact integer
    /// difference, then one division.
    #[must_use]
    pub fn seconds_since(self, earlier: Self) -> f64 {
        (self.0 - earlier.0) as f64 / 1e6
    }

    /// This timestamp moved by `seconds`, rounded to the nearest microsecond
    /// (ties to even, like pandas' `Timedelta.round("us")`).
    #[must_use]
    pub fn offset_by_seconds(self, seconds: f64) -> Self {
        Self(self.0 + (seconds * 1e6).round_ties_even() as i64)
    }
}
