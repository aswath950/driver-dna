//! A small UTC timestamp type shared by every crate in the workspace, so none
//! of them needs a date library.
//!
//! It started life inside `lap_alignment` and moved here once the OpenF1
//! client and the race engine needed it too: one type for "a moment in time"
//! means data can flow from the client into the analysis code unchanged.
//!
//! Besides the arithmetic, it reads the ISO 8601 strings OpenF1 sends
//! ([`Timestamp::parse_iso8601`]) and writes them back
//! ([`Timestamp::to_iso8601`], [`Timestamp::to_pandas_string`]).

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

/// Why [`Timestamp::parse_iso8601`] rejected a string.
///
/// A unit struct is enough here: callers only need to know that parsing
/// failed (pandas' `errors="coerce"` turns every failure into NaT anyway).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParseError;

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("not an ISO 8601 date-time")
    }
}

// Implementing `std::error::Error` lets `ParseError` work with `?` and
// `Box<dyn Error>` like any other error type.
impl std::error::Error for ParseError {}

const MICROS_PER_SECOND: i64 = 1_000_000;
const SECONDS_PER_DAY: i64 = 86_400;

impl Timestamp {
    /// Parse an ISO 8601 date-time the way OpenF1 writes them, e.g.
    /// `2023-09-16T13:01:57.380000+00:00`.
    ///
    /// Accepted, as pandas' `to_datetime` accepts them:
    ///
    /// * a date alone (`2023-09-16`, read as midnight UTC);
    /// * `T` or a space between date and time;
    /// * seconds and a fraction of up to 9 digits, both optional (digits past
    ///   the microsecond are dropped: OpenF1 never sends them);
    /// * a `Z`, `+HH:MM`, `+HHMM` or `+HH` offset, or none (read as UTC).
    ///
    /// # Errors
    ///
    /// [`ParseError`] for anything else, including impossible dates such as
    /// February 30th.
    pub fn parse_iso8601(text: &str) -> Result<Self, ParseError> {
        // A tiny hand-written parser: `Cursor` walks the bytes and each helper
        // either consumes what it expects or reports failure with `?`.
        let mut c = Cursor { bytes: text.trim().as_bytes(), pos: 0 };

        let year = c.digits(4)?;
        c.expect(b'-')?;
        let month = c.digits(2)?;
        c.expect(b'-')?;
        let day = c.digits(2)?;
        if !(1..=12).contains(&month) || day < 1 || day > days_in_month(year, month) {
            return Err(ParseError);
        }

        let (mut hour, mut minute, mut second, mut micros) = (0, 0, 0, 0);
        if c.eat(b'T') || c.eat(b't') || c.eat(b' ') {
            hour = c.digits(2)?;
            c.expect(b':')?;
            minute = c.digits(2)?;
            if c.eat(b':') {
                second = c.digits(2)?;
                if c.eat(b'.') || c.eat(b',') {
                    micros = c.fraction_as_micros()?;
                }
            }
            if hour > 23 || minute > 59 || second > 59 {
                return Err(ParseError);
            }
        }

        let offset_seconds = c.offset()?;
        if !c.at_end() {
            return Err(ParseError);
        }

        let days = days_from_civil(year, month, day);
        let seconds = days * SECONDS_PER_DAY + hour * 3600 + minute * 60 + second - offset_seconds;
        Ok(Self(seconds * MICROS_PER_SECOND + micros))
    }

    /// Split into a calendar date and a time of day, in UTC.
    fn to_parts(self) -> (i64, i64, i64, i64, i64, i64, i64) {
        // `div_euclid` / `rem_euclid` round towards negative infinity, so times
        // before 1970 still give a remainder in 0..86_400 seconds.
        let seconds = self.0.div_euclid(MICROS_PER_SECOND);
        let micros = self.0.rem_euclid(MICROS_PER_SECOND);
        let days = seconds.div_euclid(SECONDS_PER_DAY);
        let in_day = seconds.rem_euclid(SECONDS_PER_DAY);
        let (year, month, day) = civil_from_days(days);
        (year, month, day, in_day / 3600, in_day / 60 % 60, in_day % 60, micros)
    }

    /// ISO 8601 in UTC, as OpenF1 writes it: `2023-09-16T13:01:57.380000+00:00`
    /// (the fraction is left out when it is zero).
    #[must_use]
    pub fn to_iso8601(self) -> String {
        self.format('T')
    }

    /// The text `str(pd.Timestamp)` gives for a UTC timestamp:
    /// `2023-09-16 13:01:57.380000+00:00`.
    ///
    /// The Python OpenF1 client sends this text back to OpenF1 as its live
    /// polling watermark, so the Rust client does the same.
    #[must_use]
    pub fn to_pandas_string(self) -> String {
        self.format(' ')
    }

    fn format(self, separator: char) -> String {
        let (year, month, day, hour, minute, second, micros) = self.to_parts();
        // `{:02}` pads with zeros to two digits; `{:06}` to six.
        let fraction = if micros == 0 { String::new() } else { format!(".{micros:06}") };
        format!("{year:04}-{month:02}-{day:02}{separator}{hour:02}:{minute:02}:{second:02}{fraction}+00:00")
    }
}

/// `Display` is what `format!("{}", ts)` and `.to_string()` use.
impl std::fmt::Display for Timestamp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_iso8601())
    }
}

/// `FromStr` lets callers write `"2023-09-16T13:01:57Z".parse::<Timestamp>()`.
impl std::str::FromStr for Timestamp {
    type Err = ParseError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse_iso8601(s)
    }
}

/// Reads the input one byte at a time. ISO 8601 is pure ASCII, so working on
/// bytes rather than `char`s is both simpler and correct.
struct Cursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl Cursor<'_> {
    fn at_end(&self) -> bool {
        self.pos == self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    /// Consume `byte` if it is next; report whether it was.
    fn eat(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), ParseError> {
        if self.eat(byte) { Ok(()) } else { Err(ParseError) }
    }

    /// Exactly `n` ASCII digits, as a number.
    fn digits(&mut self, n: usize) -> Result<i64, ParseError> {
        let mut value = 0;
        for _ in 0..n {
            let byte = self.peek().filter(u8::is_ascii_digit).ok_or(ParseError)?;
            value = value * 10 + i64::from(byte - b'0');
            self.pos += 1;
        }
        Ok(value)
    }

    /// 1 to 9 fraction digits, scaled to microseconds (extra digits dropped).
    fn fraction_as_micros(&mut self) -> Result<i64, ParseError> {
        let start = self.pos;
        let mut micros = 0;
        while let Some(byte) = self.peek().filter(u8::is_ascii_digit) {
            let index = self.pos - start;
            if index < 6 {
                micros = micros * 10 + i64::from(byte - b'0');
            }
            self.pos += 1;
        }
        let count = self.pos - start;
        if count == 0 || count > 9 {
            return Err(ParseError);
        }
        for _ in count..6 {
            micros *= 10;
        }
        Ok(micros)
    }

    /// The UTC offset in seconds: `Z`, `+HH:MM`, `+HHMM`, `+HH`, or nothing.
    fn offset(&mut self) -> Result<i64, ParseError> {
        if self.eat(b'Z') || self.eat(b'z') || self.at_end() {
            return Ok(0);
        }
        let sign = if self.eat(b'+') {
            1
        } else if self.eat(b'-') {
            -1
        } else {
            return Err(ParseError);
        };
        let hours = self.digits(2)?;
        let minutes = if self.at_end() {
            0
        } else {
            self.eat(b':');
            self.digits(2)?
        };
        if hours > 23 || minutes > 59 {
            return Err(ParseError);
        }
        Ok(sign * (hours * 3600 + minutes * 60))
    }
}

fn is_leap_year(year: i64) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn days_in_month(year: i64, month: i64) -> i64 {
    match month {
        2 if is_leap_year(year) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days since 1970-01-01 for a calendar date (Howard Hinnant's algorithm,
/// <https://howardhinnant.github.io/date_algorithms.html>).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (month + 9) % 12; // March = 0 ... February = 11
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The inverse of [`days_from_civil`].
fn civil_from_days(days: i64) -> (i64, i64, i64) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_openf1_style_strings() {
        let ts = Timestamp::parse_iso8601("2023-09-16T13:01:57.380000+00:00").unwrap();
        // python: pd.Timestamp("2023-09-16T13:01:57.380000+00:00").value // 1000
        assert_eq!(ts.as_micros(), 1_694_869_317_380_000);
        assert_eq!(ts.to_iso8601(), "2023-09-16T13:01:57.380000+00:00");
        assert_eq!(ts.to_pandas_string(), "2023-09-16 13:01:57.380000+00:00");
    }

    #[test]
    fn accepts_the_common_variants() {
        let want = Timestamp::parse_iso8601("2024-03-02T15:00:00+00:00").unwrap();
        for text in [
            "2024-03-02T15:00:00Z",
            "2024-03-02 15:00:00",
            "2024-03-02T15:00",
            "2024-03-02T18:00:00+03:00",
            "2024-03-02T10:30:00-0430",
            "2024-03-02T16:00:00+01",
            "2024-03-02T15:00:00.000000000Z",
        ] {
            assert_eq!(Timestamp::parse_iso8601(text), Ok(want), "{text}");
        }
        assert_eq!(
            Timestamp::parse_iso8601("2024-03-02").unwrap().to_pandas_string(),
            "2024-03-02 00:00:00+00:00"
        );
    }

    #[test]
    fn rejects_garbage_and_impossible_dates() {
        for text in
            ["", "abc", "2023-02-29T00:00:00", "2024-13-01", "2024-01-01T24:00", "2024-01-01T10:00:00+"]
        {
            assert_eq!(Timestamp::parse_iso8601(text), Err(ParseError), "{text}");
        }
        assert!(Timestamp::parse_iso8601("2024-02-29").is_ok(), "leap day");
    }

    #[test]
    fn round_trips_through_text_including_before_1970() {
        for micros in [0, 1, -1, 1_694_869_317_380_001, -86_400_000_001, 4_102_444_800_000_000] {
            let ts = Timestamp::from_micros(micros);
            assert_eq!(ts.to_iso8601().parse::<Timestamp>(), Ok(ts));
        }
    }
}
