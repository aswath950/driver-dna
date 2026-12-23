//! A laps x drivers table of numbers, and `lap_end_times`, which builds one.

use std::collections::{BTreeMap, BTreeSet};

use f1_time::Timestamp;

use crate::Lap;
use crate::numeric::median;

/// One usable lap row: driver, lap number, duration (NaN if missing), start.
type LapRow = (u32, u32, f64, Option<Timestamp>);

/// A table with one row per lap and one column per driver, like the
/// DataFrames the Python methods return with `lap_number` as the index and
/// one column per `driver_number`.
///
/// Values are stored row by row in one `Vec` (row-major), which is how
/// numeric tables are usually laid out in Rust. A missing value is NaN, as in
/// pandas.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LapGrid {
    /// Row labels, ascending.
    pub laps: Vec<u32>,
    /// Column labels, ascending.
    pub drivers: Vec<u32>,
    /// `laps.len() * drivers.len()` values, row by row.
    pub values: Vec<f64>,
}

impl LapGrid {
    /// A grid of NaN.
    fn nan(laps: Vec<u32>, drivers: Vec<u32>) -> Self {
        let values = vec![f64::NAN; laps.len() * drivers.len()];
        Self { laps, drivers, values }
    }

    /// No rows and no columns (Python's empty DataFrame).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.laps.is_empty() || self.drivers.is_empty()
    }

    /// The value for `driver` on `lap`: `None` when the grid has no such row
    /// or column, `Some(NaN)` when it has both but no value.
    #[must_use]
    pub fn get(&self, lap: u32, driver: u32) -> Option<f64> {
        // `binary_search` works because both label lists are sorted.
        let row = self.laps.binary_search(&lap).ok()?;
        let col = self.drivers.binary_search(&driver).ok()?;
        Some(self.values[row * self.drivers.len() + col])
    }

    /// One lap's values, in `drivers` order.
    #[must_use]
    pub fn row(&self, index: usize) -> &[f64] {
        let width = self.drivers.len();
        &self.values[index * width..(index + 1) * width]
    }

    fn at(&mut self, row: usize, col: usize) -> &mut f64 {
        let width = self.drivers.len();
        &mut self.values[row * width + col]
    }

    /// Drop rows, then columns, that hold only NaN (`dropna(how="all")` on
    /// both axes).
    fn drop_empty(self) -> Self {
        let width = self.drivers.len();
        let keep_rows: Vec<usize> =
            (0..self.laps.len()).filter(|&r| self.row(r).iter().any(|v| !v.is_nan())).collect();
        let keep_cols: Vec<usize> =
            (0..width).filter(|&c| keep_rows.iter().any(|&r| !self.values[r * width + c].is_nan())).collect();
        let mut values = Vec::with_capacity(keep_rows.len() * keep_cols.len());
        for &r in &keep_rows {
            for &c in &keep_cols {
                values.push(self.values[r * width + c]);
            }
        }
        Self {
            laps: keep_rows.iter().map(|&r| self.laps[r]).collect(),
            drivers: keep_cols.iter().map(|&c| self.drivers[c]).collect(),
            values,
        }
    }

    /// Build a grid from labelled columns (driver -> lap -> value), filling
    /// gaps with NaN: what `pd.DataFrame(dict_of_series)` does.
    pub(crate) fn from_columns(columns: &BTreeMap<u32, Vec<(u32, f64)>>) -> Self {
        let laps: BTreeSet<u32> = columns.values().flatten().map(|&(lap, _)| lap).collect();
        let mut grid = Self::nan(laps.into_iter().collect(), columns.keys().copied().collect());
        for (col, series) in columns.values().enumerate() {
            for &(lap, value) in series {
                let row = grid.laps.binary_search(&lap).expect("lap is in the union");
                *grid.at(row, col) = value;
            }
        }
        grid
    }
}

/// When each driver completed each lap, on a clock shared by every driver.
///
/// Summing each driver's own `lap_duration` values is not enough: OpenF1
/// leaves some laps without a duration (lap 1, some pit laps) or out
/// altogether, and a driver missing one lap ends up a whole lap time ahead.
///
/// With `date_start` timestamps, a lap ends at `date_start + lap_duration`,
/// else when the driver's next lap starts, else `lap_duration` after the
/// previous lap ended. These are real line-crossing times, so they also
/// capture the spread from laps nobody has a duration for.
///
/// Without timestamps, durations are summed after filling a driver's missing
/// lap with the median of the other drivers' times on that lap. A lap with no
/// times at all adds nothing for anyone and gets no value.
///
/// Values are seconds since a common origin (only differences between drivers
/// on the same lap mean anything). NaN where the driver has no completion time
/// for that lap, including laps after their last timed lap.
#[must_use]
pub fn lap_end_times(laps: &[Lap]) -> LapGrid {
    // Rows with a driver and a lap number above 0. A duration that isn't a
    // positive number counts as missing.
    let rows: Vec<LapRow> = laps
        .iter()
        .filter_map(|lap| {
            let (driver, number) = (lap.driver_number?, lap.lap_number?);
            let duration = lap.duration().filter(|d| *d > 0.0).unwrap_or(f64::NAN);
            (number > 0).then_some((driver, number, duration, lap.date_start))
        })
        .collect();
    if rows.iter().all(|r| r.2.is_nan()) {
        return LapGrid::default();
    }

    let max_lap = rows.iter().map(|r| r.1).max().unwrap_or(0);
    let lap_labels: Vec<u32> = (1..=max_lap).collect();
    let drivers: Vec<u32> = rows.iter().map(|r| r.0).collect::<BTreeSet<_>>().into_iter().collect();

    // `groupby([lap, driver]).last()`: the last non-NaN value per cell, so a
    // duplicated row can't blank a value.
    let grid_of = |value: &dyn Fn(&LapRow) -> f64| {
        let mut grid = LapGrid::nan(lap_labels.clone(), drivers.clone());
        for row in &rows {
            let v = value(row);
            // `binary_search` can't fail here (every row's driver is listed),
            // but `if let` keeps the function free of panics.
            if let (false, Ok(col)) = (v.is_nan(), drivers.binary_search(&row.0)) {
                *grid.at((row.1 - 1) as usize, col) = v;
            }
        }
        grid
    };
    let durations = grid_of(&|r| r.2);

    // Seconds since the earliest start time, if there are any start times.
    let first_start = rows.iter().filter_map(|r| r.3).min();
    let ends = if let Some(origin) = first_start {
        let starts = grid_of(&|r| r.3.map_or(f64::NAN, |ts| ts.seconds_since(origin)));
        let mut ends = LapGrid::nan(lap_labels.clone(), drivers.clone());
        let n_laps = lap_labels.len();
        for col in 0..drivers.len() {
            for row in 0..n_laps {
                let idx = row * drivers.len() + col;
                let mut end = starts.values[idx] + durations.values[idx];
                if end.is_nan() && row + 1 < n_laps {
                    end = starts.values[idx + drivers.len()]; // the next lap's start
                }
                if end.is_nan() && row > 0 {
                    end = ends.values[idx - drivers.len()] + durations.values[idx];
                }
                ends.values[idx] = end;
            }
        }
        ends
    } else {
        // No timestamps: fill each gap with the field's median for that lap.
        let field: Vec<f64> = (0..lap_labels.len()).map(|r| median(durations.row(r))).collect();
        let mut ends = LapGrid::nan(lap_labels.clone(), drivers.clone());
        for col in 0..drivers.len() {
            // The last lap with a time: later laps stay NaN (retired, or the
            // untimed final lap OpenF1 often leaves).
            let last_timed = (0..lap_labels.len()).rev().find(|&r| !durations.row(r)[col].is_nan());
            let mut running = 0.0;
            for (row, &field_time) in field.iter().enumerate() {
                let d = durations.row(row)[col];
                running += if d.is_nan() { if field_time.is_nan() { 0.0 } else { field_time } } else { d };
                let timed = last_timed.is_some_and(|last| row <= last);
                if !field_time.is_nan() && timed {
                    *ends.at(row, col) = running;
                }
            }
        }
        ends
    };
    ends.drop_empty()
}
