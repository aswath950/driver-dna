//! Place a lap's `car_data` samples along the lap, so two laps can be compared
//! at the same point on track (the Lap Time Delta and every per-distance trace).
//!
//! This crate is a Rust port of `src/lap_alignment.py`. It follows the Python
//! version step by step, and the golden tests in `tests/golden.rs` check that
//! both give the same numbers on the same inputs.
//!
//! OpenF1 gives speed at ~3.7 Hz, with gaps of up to ~1.2 s, and no position
//! that is reliable enough to use, so each sample's place on the lap is
//! integrated from speed. Three things decide whether two laps line up:
//!
//! * **Lap edges.** Time and distance run from the timing line, with a sample
//!   interpolated on the line at both ends.
//! * **Integration.** The trapezoid rule. A one-sided sum gains or loses up to
//!   ~10 m through every heavy braking zone with a sample gap.
//! * **Sector anchoring.** With official sector times, the distance covered
//!   when each sector time has elapsed is pinned to that sector line's
//!   fraction of the lap, so integration drift resets at every sector. Two laps
//!   are only comparable when both are anchored or neither is
//!   ([`resample_laps`]).
//!
//! # Quick start
//!
//! ```
//! use lap_alignment::{CarData, LapTiming, Timestamp, resample_lap};
//!
//! // Four samples, 0.27 s apart, starting on the line at a steady 180 km/h.
//! let t0 = Timestamp::from_micros(1_772_863_200_000_000);
//! let dates: Vec<Option<Timestamp>> =
//!     (0..4).map(|i| Some(t0.offset_by_seconds(0.27 * f64::from(i)))).collect();
//! let car = CarData::new(dates, vec![180.0; 4]).unwrap();
//!
//! let timing = LapTiming { lap_start: Some(t0), ..LapTiming::new(0.9) };
//! let lap = resample_lap(&car, 5, &["speed"], &timing, None).unwrap();
//!
//! assert_eq!(lap.cumtime.first(), Some(&0.0));
//! assert_eq!(lap.cumtime.last(), Some(&0.9));
//! assert!(!lap.sector_anchored);
//! ```

// `mod` declares a module that lives in a file of the same name (`src/time.rs`
// and so on). Modules are private by default; the `pub use` lines below pick
// what the outside world sees, so the file layout can change freely.
mod numeric;
mod positions;
mod refine;
mod resample;

pub use positions::{LapPositions, LapTiming, lap_positions};
pub use refine::{LapRecord, refine_lap_start};
pub use resample::{CarData, LapInput, LengthMismatch, ResampledLap, resample_lap, resample_laps};
// `Timestamp` now lives in the shared `f1_time` crate, so the OpenF1 client and
// the race engine use the same type. Re-exporting it keeps this crate's API as it was.
pub use f1_time::Timestamp;

/// Consecutive laps run back to back when the next lap starts within this many
/// seconds of the previous lap's start plus its official duration.
///
/// OpenF1's start times trail the line by up to ~0.25 s (more in races), while
/// pit stops and garage visits leave gaps of many seconds, so this keeps the
/// first and breaks the second.
pub const MAX_LINK_GAP_S: f64 = 0.5;

/// Official sector times must add up to the lap time within this many seconds
/// (OpenF1 rounds to the millisecond).
pub const SECTOR_SUM_TOLERANCE_S: f64 = 0.01;

/// Anchoring may stretch or shrink a sector's integrated length by at most this
/// factor (real laps stay within ~5%). Beyond it the sector fractions don't
/// describe this lap (wrong circuit data or broken telemetry), so anchoring is
/// skipped.
pub const MAX_SECTOR_STRETCH: f64 = 1.1;
