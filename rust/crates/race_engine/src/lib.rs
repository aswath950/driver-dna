//! Race pace analysis, undercut detection and finishing-order projection.
//!
//! A Rust port of `src/race_engine.py`. It consumes laps, stints and positions
//! (as the OpenF1 client returns them) and computes:
//!
//! * per-driver pace statistics ([`compute_pace_summary`], rolling averages);
//! * gaps to the leader on a shared clock ([`lap_end_times`]);
//! * stint degradation rates ([`stint_degradation`]);
//! * undercut and overcut events ([`RaceAnalyser::detect_undercuts`]) and
//!   undercut windows ([`detect_undercut_windows`]);
//! * projected finishing orders.
//!
//! The golden tests in `tests/golden.rs` run a synthetic race through both
//! versions and check every number matches. To get the *same bits*, not just
//! close numbers, the arithmetic copies the order NumPy and pandas use
//! (pairwise sums, Kahan-compensated means, Welford's variance, and two
//! different kinds of rounding); see `src/numeric.rs`.
//!
//! # Inputs
//!
//! Where Python takes DataFrames, Rust takes slices of small structs
//! ([`Lap`], [`Stint`], [`PositionSample`]). A missing cell is `None` (or NaN
//! for a duration). A column "exists" when at least one row has a value, which
//! is how a DataFrame built from OpenF1 records behaves.
//!
//! ```
//! use race_engine::{Lap, compute_pace_summary};
//!
//! let lap = |driver, number, seconds| Lap {
//!     driver_number: Some(driver),
//!     lap_number: Some(number),
//!     lap_duration: Some(seconds),
//!     ..Lap::default()
//! };
//! let laps = [lap(1, 1, 90.0), lap(1, 2, 91.0), lap(44, 1, 89.5), lap(44, 2, 89.7)];
//! let summary = compute_pace_summary(&laps);
//! assert_eq!(summary[0].driver_number, 44); // sorted by median pace
//! assert_eq!(summary[1].median_pace, 90.5);
//! ```

mod analyser;
mod grid;
mod numeric;
mod standalone;

pub use analyser::{PositionSwap, Projection, RaceAnalyser, RunningStatus, SwapKind};
pub use f1_time::Timestamp;
pub use grid::{LapGrid, lap_end_times};
pub use standalone::{
    PaceSummary, RollingLap, SimpleProjection, StintDegradation, UndercutWindow, compute_pace_summary,
    detect_undercut_windows, project_finishing_order, rolling_pace, stint_degradation,
};

/// Extra seconds per lap for every lap a tyre has done beyond
/// [`DEG_THRESHOLD_LAPS`].
pub const DEG_FACTOR: f64 = 0.07;
/// Laps on a compound before degradation kicks in.
pub const DEG_THRESHOLD_LAPS: i64 = 20;
/// Laps slower than 110% of the median are treated as safety-car laps.
pub const SC_THRESHOLD: f64 = 1.10;

/// One lap of one driver (a row of OpenF1's `/laps`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Lap {
    /// Car number.
    pub driver_number: Option<u32>,
    /// Lap number, from 1.
    pub lap_number: Option<u32>,
    /// Lap time in seconds; `None` or NaN when OpenF1 has none.
    pub lap_duration: Option<f64>,
    /// The lap starting from the pit exit.
    pub is_pit_out_lap: Option<bool>,
    /// When the lap started (OpenF1's `date_start`).
    pub date_start: Option<Timestamp>,
    /// When the lap was completed. OpenF1's laps don't carry this; when present
    /// it lets time-stamped positions be mapped to laps.
    pub date: Option<Timestamp>,
    /// Tyre age on this lap. Only [`detect_undercut_windows`] reads it, and,
    /// as in Python, it finds no windows unless the laps carry it.
    pub tyre_age: Option<f64>,
}

impl Lap {
    /// The duration if it is a number (`None` and NaN both mean missing).
    #[must_use]
    pub fn duration(&self) -> Option<f64> {
        self.lap_duration.filter(|d| !d.is_nan())
    }
}

/// One tyre stint (a row of OpenF1's `/stints`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Stint {
    /// Car number.
    pub driver_number: Option<u32>,
    /// 1 for the first stint, then +1 per pit stop.
    pub stint_number: Option<u32>,
    /// e.g. "SOFT".
    pub compound: Option<String>,
    /// Laps already on the tyres at the start of the stint.
    pub tyre_age_at_start: Option<u32>,
    /// First lap of the stint.
    pub lap_start: Option<u32>,
    /// Last lap of the stint.
    pub lap_end: Option<u32>,
}

/// A running-position report (a row of OpenF1's `/position`, or one row per
/// completed lap when `lap_number` is set).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PositionSample {
    /// Car number.
    pub driver_number: Option<u32>,
    /// Running position, from 1.
    pub position: Option<u32>,
    /// When the driver took this position.
    pub date: Option<Timestamp>,
    /// The lap this position applies to, when known.
    pub lap_number: Option<u32>,
}

/// Sort key that puts `None` after every `Some`, as pandas puts NaN last.
fn none_last<T: Ord + Copy>(value: Option<T>) -> (bool, Option<T>) {
    (value.is_none(), value)
}
