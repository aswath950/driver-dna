//! Resampling laps onto a common grid of lap fractions.

use std::collections::BTreeMap;
use std::fmt;

use crate::Timestamp;
use crate::numeric::{cmp_finite, interp, linspace_unit, unique_first};
use crate::positions::{LapTiming, lap_positions};

/// One lap's `car_data`: sample timestamps plus numeric columns.
///
/// This stands in for the pandas DataFrame the Python version takes. Every
/// column has one value per timestamp, which the constructors check, so the
/// fields are private: nobody can build a `CarData` with ragged columns.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CarData {
    dates: Vec<Option<Timestamp>>,
    // A BTreeMap keeps columns sorted by name, so output order is stable.
    // "speed" (km/h) is always present.
    columns: BTreeMap<String, Vec<f64>>,
}

/// A column did not have one value per timestamp.
///
/// Returned by [`CarData::new`] and [`CarData::with_channel`]. Implementing
/// [`std::error::Error`] lets callers use `?` with it in their own functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LengthMismatch {
    /// Name of the offending column.
    pub column: String,
    /// Number of timestamps.
    pub expected: usize,
    /// Number of values the column had.
    pub found: usize,
}

impl fmt::Display for LengthMismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "column {:?} has {} values but there are {} timestamps",
            self.column, self.found, self.expected
        )
    }
}

impl std::error::Error for LengthMismatch {}

impl CarData {
    /// Car data with timestamps and speeds in km/h (`None` / NaN when missing).
    ///
    /// # Errors
    ///
    /// [`LengthMismatch`] when there is not one speed per timestamp.
    pub fn new(dates: Vec<Option<Timestamp>>, speed_kmh: Vec<f64>) -> Result<Self, LengthMismatch> {
        Self { dates, columns: BTreeMap::new() }.with_channel("speed", speed_kmh)
    }

    /// Adds (or replaces) a numeric column such as `"throttle"` or `"rpm"`.
    /// Use NaN for missing values.
    ///
    /// Takes `self` by value and gives it back, so calls chain:
    /// `CarData::new(d, s)?.with_channel("throttle", t)?`.
    ///
    /// # Errors
    ///
    /// [`LengthMismatch`] when there is not one value per timestamp.
    pub fn with_channel(mut self, name: impl Into<String>, values: Vec<f64>) -> Result<Self, LengthMismatch> {
        let column = name.into();
        if values.len() != self.dates.len() {
            return Err(LengthMismatch { column, expected: self.dates.len(), found: values.len() });
        }
        self.columns.insert(column, values);
        Ok(self)
    }

    /// Number of samples.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dates.len()
    }

    /// True when there are no samples.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }

    /// Sample timestamps.
    #[must_use]
    pub fn dates(&self) -> &[Option<Timestamp>] {
        &self.dates
    }

    /// Speeds in km/h.
    #[must_use]
    pub fn speed_kmh(&self) -> &[f64] {
        self.columns.get("speed").map_or(&[], Vec::as_slice)
    }

    /// A numeric column by name (`"speed"` included), if present.
    #[must_use]
    pub fn channel(&self, name: &str) -> Option<&[f64]> {
        self.columns.get(name).map(Vec::as_slice)
    }
}

/// One lap resampled onto evenly spaced lap fractions.
#[derive(Debug, Clone, PartialEq)]
pub struct ResampledLap {
    /// Seconds since the start line at each point: exactly 0 at the first point
    /// and `lap_duration` at the last.
    pub cumtime: Vec<f64>,
    /// Each requested channel at each point (all NaN when the column is missing).
    pub channels: BTreeMap<String, Vec<f64>>,
    /// Whether sector anchoring was applied.
    pub sector_anchored: bool,
}

/// Resample one lap's car data onto `n_points` evenly spaced lap fractions.
///
/// Returns every channel in `channels` (all NaN when the column is missing),
/// the cumulative time and whether the lap was sector anchored. The remaining
/// arguments are as for [`lap_positions`]. `None` when the lap has no usable
/// telemetry.
#[must_use]
pub fn resample_lap(
    car: &CarData,
    n_points: usize,
    channels: &[&str],
    timing: &LapTiming,
    sector_fractions: Option<[f64; 2]>,
) -> Option<ResampledLap> {
    if car.is_empty() {
        return None;
    }
    let pos = lap_positions(car.dates(), car.speed_kmh(), timing, sector_fractions)?;
    let grid = linspace_unit(n_points);

    // Zero-speed stretches give repeated fractions; keep the first time at each
    // so interpolation gets an increasing x and cumtime cannot spike backwards.
    let (knot_frac, first) = unique_first(&pos.knot_frac);
    let knot_time: Vec<f64> = first.iter().map(|&i| pos.knot_time[i]).collect();
    let cumtime = grid.iter().map(|&g| interp(g, &knot_frac, &knot_time)).collect();

    // On-lap samples ordered by lap fraction (stable, so ties keep input order).
    let mut order: Vec<usize> = (0..car.len()).filter(|&i| pos.sample_frac[i].is_finite()).collect();
    order.sort_by(|&a, &b| cmp_finite(pos.sample_frac[a], pos.sample_frac[b]));
    let frac: Vec<f64> = order.iter().map(|&i| pos.sample_frac[i]).collect();

    let mut out = BTreeMap::new();
    for &name in channels {
        let resampled = match car.channel(name) {
            Some(values) => {
                let values: Vec<f64> = order.iter().map(|&i| values[i]).collect();
                grid.iter().map(|&g| interp(g, &frac, &values)).collect()
            }
            None => vec![f64::NAN; n_points],
        };
        out.insert(name.to_owned(), resampled);
    }
    Some(ResampledLap { cumtime, channels: out, sector_anchored: pos.sector_anchored })
}

/// One lap to compare: a borrowed view of its car data plus its timing.
///
/// The `'a` is a *lifetime*: it tells the compiler this struct borrows a
/// `CarData` that must outlive it, so laps can be compared without copying
/// their telemetry.
#[derive(Debug, Clone, Copy)]
pub struct LapInput<'a> {
    /// The lap's car data.
    pub car: &'a CarData,
    /// The lap's official timing.
    pub timing: LapTiming,
}

/// [`resample_lap`] for laps that will be compared with each other.
///
/// Anchoring puts a lap on the circuit's sector fractions, while an unanchored
/// lap stays on its own integrated distance; the two scales differ by ~10 m at
/// Albert Park, enough for a 0.3 s phantom gap at a slow corner. So either
/// every lap is anchored or none is: if only some could be, all are redone
/// without anchoring.
#[must_use]
pub fn resample_laps(
    laps: &[LapInput<'_>],
    n_points: usize,
    channels: &[&str],
    sector_fractions: Option<[f64; 2]>,
) -> Vec<Option<ResampledLap>> {
    let run = |fractions: Option<[f64; 2]>| -> Vec<Option<ResampledLap>> {
        laps.iter().map(|lap| resample_lap(lap.car, n_points, channels, &lap.timing, fractions)).collect()
    };

    let out = run(sector_fractions);
    // `.flatten()` skips the laps that could not be resampled at all.
    let anchored: Vec<bool> = out.iter().flatten().map(|lap| lap.sector_anchored).collect();
    let mixed = anchored.contains(&true) && anchored.contains(&false);
    if mixed { run(None) } else { out }
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: Timestamp = Timestamp::from_micros(1_772_863_200_000_000);

    fn steady_lap(n: u32, step: f64) -> CarData {
        let dates = (0..n).map(|i| Some(T0.offset_by_seconds(step * f64::from(i)))).collect();
        let throttle = (0..n).map(f64::from).collect();
        CarData::new(dates, vec![180.0; n as usize]).unwrap().with_channel("throttle", throttle).unwrap()
    }

    #[test]
    fn rejects_ragged_columns() {
        let err = CarData::new(vec![None; 3], vec![1.0; 2]).unwrap_err();
        assert_eq!(err.found, 2);
        assert_eq!(err.to_string(), "column \"speed\" has 2 values but there are 3 timestamps");
    }

    #[test]
    fn cumtime_spans_the_lap_and_missing_channels_are_nan() {
        let car = steady_lap(40, 0.25);
        let timing = LapTiming { lap_start: Some(T0), ..LapTiming::new(9.0) };
        let lap = resample_lap(&car, 11, &["throttle", "brake"], &timing, None).unwrap();
        assert_eq!(lap.cumtime[0], 0.0);
        assert_eq!(lap.cumtime[10], 9.0);
        assert!((lap.cumtime[5] - 4.5).abs() < 1e-12);
        assert!(lap.channels["brake"].iter().all(|v| v.is_nan()));
        assert!((lap.channels["throttle"][5] - 18.0).abs() < 1e-9);
    }

    #[test]
    fn empty_car_data_gives_none() {
        let car = CarData::default();
        assert!(resample_lap(&car, 10, &[], &LapTiming::new(80.0), None).is_none());
    }

    #[test]
    fn mixed_anchoring_falls_back_to_none() {
        let car = steady_lap(40, 0.25);
        let base = LapTiming { lap_start: Some(T0), ..LapTiming::new(9.0) };
        let anchored = LapTiming { sector_times: Some([3.0, 3.0, 3.0]), ..base };
        let fractions = Some([1.0 / 3.0, 2.0 / 3.0]);
        let both = resample_laps(
            &[LapInput { car: &car, timing: anchored }, LapInput { car: &car, timing: anchored }],
            5,
            &[],
            fractions,
        );
        assert!(both.iter().all(|lap| lap.as_ref().unwrap().sector_anchored));
        let mixed = resample_laps(
            &[LapInput { car: &car, timing: anchored }, LapInput { car: &car, timing: base }],
            5,
            &[],
            fractions,
        );
        assert!(mixed.iter().all(|lap| !lap.as_ref().unwrap().sector_anchored));
    }
}
