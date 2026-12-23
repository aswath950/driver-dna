//! The module-level functions of `race_engine.py` (the ones that don't need a
//! `RaceAnalyser`).

use std::collections::BTreeMap;

use crate::numeric::{
    kahan_mean, mean, median, pairwise_sum, polyfit_slope, py_round, rolling_mean, welford_std,
};
use crate::{Lap, Stint, none_last};

/// Pace statistics for one driver ([`compute_pace_summary`]).
#[derive(Debug, Clone, PartialEq)]
pub struct PaceSummary {
    /// Car number.
    pub driver_number: u32,
    /// Mean lap time, seconds.
    pub mean_pace: f64,
    /// Median lap time, seconds.
    pub median_pace: f64,
    /// Sample standard deviation; NaN with a single lap.
    pub std_pace: f64,
    /// Best lap, seconds.
    pub fastest_lap: f64,
    /// Laps counted.
    pub lap_count: usize,
}

/// A lap with its rolling-average pace ([`rolling_pace`]).
#[derive(Debug, Clone, PartialEq)]
pub struct RollingLap {
    /// The input lap, unchanged.
    pub lap: Lap,
    /// Mean of this lap and the `window - 1` before it; NaN for a driver's
    /// first `window - 1` laps.
    pub rolling_pace: f64,
}

/// Degradation of one stint ([`stint_degradation`]).
#[derive(Debug, Clone, PartialEq)]
pub struct StintDegradation {
    /// Car number.
    pub driver_number: u32,
    /// Stint number.
    pub stint_number: u32,
    /// Tyre compound, if known.
    pub compound: Option<String>,
    /// Laps used for the fit.
    pub laps_in_stint: usize,
    /// Seconds lost per lap (slope of lap time against lap number), 4 decimals.
    pub deg_per_lap: f64,
    /// Mean lap time in the stint, 3 decimals.
    pub mean_pace: f64,
}

/// A lap where a driver could undercut the car ahead ([`detect_undercut_windows`]).
#[derive(Debug, Clone, PartialEq)]
pub struct UndercutWindow {
    /// The car that could pit first.
    pub driver_number: u32,
    /// The car just ahead on pace.
    pub target_driver: u32,
    /// Lap number.
    pub lap_number: u32,
    /// How much slower the attacker's lap was, seconds (3 decimals).
    pub pace_delta: f64,
    /// How many laps older the target's tyres are.
    pub tyre_age_delta: i64,
}

/// One driver's projection from [`project_finishing_order`].
#[derive(Debug, Clone, PartialEq)]
pub struct SimpleProjection {
    /// Car number.
    pub driver_number: u32,
    /// Highest lap number completed.
    pub laps_completed: u32,
    /// Mean of the most recent laps, 3 decimals.
    pub recent_pace: f64,
    /// `recent_pace` x laps left, 3 decimals.
    pub projected_remaining: f64,
    /// Time so far + `projected_remaining`, 3 decimals.
    pub projected_total: f64,
    /// 1 for the fastest projected total.
    pub projected_position: usize,
}

/// Group values by driver in first-seen row order. A `BTreeMap` keeps the
/// drivers sorted, like pandas' `groupby`, and rows without a driver are
/// dropped, as `groupby` drops NaN keys.
fn by_driver<'a>(laps: impl IntoIterator<Item = &'a Lap>) -> BTreeMap<u32, Vec<&'a Lap>> {
    let mut groups: BTreeMap<u32, Vec<&Lap>> = BTreeMap::new();
    for lap in laps {
        if let Some(driver) = lap.driver_number {
            // `entry().or_default()` creates the group the first time.
            groups.entry(driver).or_default().push(lap);
        }
    }
    groups
}

/// Laps with a usable time: a positive duration and not a pit-out lap.
fn timed_laps(laps: &[Lap]) -> impl Iterator<Item = &Lap> {
    laps.iter().filter(|lap| lap.duration().is_some_and(|d| d > 0.0) && lap.is_pit_out_lap != Some(true))
}

/// Per-driver pace from laps with a positive time that aren't pit-out laps,
/// sorted by median pace (fastest first).
#[must_use]
pub fn compute_pace_summary(laps: &[Lap]) -> Vec<PaceSummary> {
    let mut summary: Vec<PaceSummary> = by_driver(timed_laps(laps))
        .into_iter()
        .map(|(driver, group)| {
            let times: Vec<f64> = group.iter().filter_map(|lap| lap.duration()).collect();
            PaceSummary {
                driver_number: driver,
                mean_pace: kahan_mean(&times),
                median_pace: median(&times),
                std_pace: welford_std(&times),
                fastest_lap: times.iter().copied().fold(f64::INFINITY, f64::min),
                lap_count: times.len(),
            }
        })
        .collect();
    // Stable sort; Python's sort isn't, so tied medians may come out in either order there.
    summary.sort_by(|a, b| a.median_pace.total_cmp(&b.median_pace));
    summary
}

/// Every lap with a duration, sorted by driver then lap, with a rolling
/// average over each driver's last `window` laps (NaN until a driver has
/// `window` laps).
#[must_use]
pub fn rolling_pace(laps: &[Lap], window: usize) -> Vec<RollingLap> {
    let mut valid: Vec<&Lap> = laps.iter().filter(|lap| lap.duration().is_some()).collect();
    valid.sort_by_key(|lap| (none_last(lap.driver_number), none_last(lap.lap_number)));

    let mut out: Vec<RollingLap> = Vec::with_capacity(valid.len());
    // Rows are sorted, so each driver's laps are one contiguous run.
    // `chunk_by` (stable since Rust 1.77) splits the slice wherever the
    // driver changes.
    for run in valid.chunk_by(|a, b| a.driver_number == b.driver_number) {
        let rolled = if run[0].driver_number.is_some() {
            let times: Vec<f64> = run.iter().filter_map(|lap| lap.duration()).collect();
            rolling_mean(&times, window, window.max(1))
        } else {
            vec![f64::NAN; run.len()] // no driver: pandas' groupby leaves NaN
        };
        out.extend(
            run.iter()
                .zip(rolled)
                .map(|(lap, rolling_pace)| RollingLap { lap: (*lap).clone(), rolling_pace }),
        );
    }
    out
}

/// The laps that fall inside each stint, tagged with the stint, in stint
/// order then lap order (pandas' `_merge_stint_info`). A lap can appear twice
/// if two stints overlap.
fn merge_stint_info<'a>(laps: &'a [Lap], stints: &'a [Stint]) -> Vec<(&'a Lap, &'a Stint)> {
    let mut merged = Vec::new();
    for stint in stints {
        let (Some(start), Some(end)) = (stint.lap_start, stint.lap_end) else { continue };
        for lap in laps {
            let same_driver = lap.driver_number.is_some() && lap.driver_number == stint.driver_number;
            if same_driver && lap.lap_number.is_some_and(|n| (start..=end).contains(&n)) {
                merged.push((lap, stint));
            }
        }
    }
    merged
}

/// Tyre degradation per stint: the slope of a straight line through lap time
/// against lap number (stints with at least 3 timed laps).
#[must_use]
pub fn stint_degradation(laps: &[Lap], stints: &[Stint]) -> Vec<StintDegradation> {
    let mut groups: BTreeMap<(u32, u32), Vec<(&Lap, &Stint)>> = BTreeMap::new();
    for (lap, stint) in merge_stint_info(laps, stints) {
        if let (Some(driver), Some(stint_no)) = (lap.driver_number, stint.stint_number) {
            groups.entry((driver, stint_no)).or_default().push((lap, stint));
        }
    }
    let mut out = Vec::new();
    for ((driver, stint_number), mut group) in groups {
        group.retain(|(lap, _)| lap.duration().is_some());
        group.sort_by_key(|(lap, _)| none_last(lap.lap_number));
        if group.len() < 3 {
            continue;
        }
        let x: Vec<f64> = group.iter().map(|(lap, _)| f64::from(lap.lap_number.unwrap_or(0))).collect();
        let y: Vec<f64> = group.iter().filter_map(|(lap, _)| lap.duration()).collect();
        out.push(StintDegradation {
            driver_number: driver,
            stint_number,
            compound: group[0].1.compound.clone(),
            laps_in_stint: group.len(),
            deg_per_lap: py_round(polyfit_slope(&x, &y), 4),
            mean_pace: py_round(mean(&y), 3),
        });
    }
    out
}

/// Laps where a driver is within `threshold_seconds` of the car ahead on pace
/// while that car is on older tyres: a chance to undercut.
///
/// Like the Python version this reads tyre age from the laps
/// ([`Lap::tyre_age`]), not from the stints, so laps without it give no
/// windows.
#[must_use]
pub fn detect_undercut_windows(
    laps: &[Lap],
    stints: &[Stint],
    threshold_seconds: f64,
) -> Vec<UndercutWindow> {
    let mut merged: Vec<(&Lap, f64)> = merge_stint_info(laps, stints)
        .into_iter()
        .filter_map(|(lap, _)| Some((lap, lap.duration()?)))
        .collect();
    // By lap, then fastest first. Stable; Python's isn't, so equal lap times
    // may pair up differently there.
    merged.sort_by(|a, b| a.0.lap_number.cmp(&b.0.lap_number).then(a.1.total_cmp(&b.1)));

    let mut windows = Vec::new();
    for group in merged.chunk_by(|a, b| a.0.lap_number == b.0.lap_number) {
        let Some(lap_number) = group[0].0.lap_number else { continue };
        // `windows(2)` yields every overlapping pair: (ahead, behind).
        for pair in group.windows(2) {
            let ((ahead, ahead_time), (behind, behind_time)) = (pair[0], pair[1]);
            let pace_delta = behind_time - ahead_time;
            // A missing tyre age is NaN, which fails every comparison below,
            // just as in Python.
            let tyre_age_delta = ahead.tyre_age.unwrap_or(f64::NAN) - behind.tyre_age.unwrap_or(f64::NAN);
            if pace_delta.abs() <= threshold_seconds && tyre_age_delta > 0.0 {
                windows.push(UndercutWindow {
                    driver_number: behind.driver_number.unwrap_or_default(),
                    target_driver: ahead.driver_number.unwrap_or_default(),
                    lap_number,
                    pace_delta: py_round(pace_delta, 3),
                    tyre_age_delta: tyre_age_delta as i64,
                });
            }
        }
    }
    windows
}

/// A simple projection of the final order: each driver's mean over their last
/// `recent_window` laps, times the laps left, added to the time so far.
///
/// (The Python function also takes a `position` frame, which it never reads,
/// so the Rust one leaves it out.)
#[must_use]
pub fn project_finishing_order(laps: &[Lap], total_laps: u32, recent_window: usize) -> Vec<SimpleProjection> {
    let mut valid: Vec<&Lap> = laps.iter().filter(|lap| lap.duration().is_some_and(|d| d > 0.0)).collect();
    valid.sort_by_key(|lap| (none_last(lap.driver_number), none_last(lap.lap_number)));

    let mut out: Vec<SimpleProjection> = by_driver(valid)
        .into_iter()
        .map(|(driver, group)| {
            let completed = group.iter().filter_map(|lap| lap.lap_number).max().unwrap_or(0);
            let remaining = total_laps.saturating_sub(completed);
            let times: Vec<f64> = group.iter().filter_map(|lap| lap.duration()).collect();
            let recent = &times[times.len().saturating_sub(recent_window)..];
            let recent_pace = if recent.is_empty() { f64::INFINITY } else { mean(recent) };
            let elapsed = pairwise_sum(&times);
            let projected_remaining = recent_pace * f64::from(remaining);
            SimpleProjection {
                driver_number: driver,
                laps_completed: completed,
                recent_pace: py_round(recent_pace, 3),
                projected_remaining: py_round(projected_remaining, 3),
                projected_total: py_round(elapsed + projected_remaining, 3),
                projected_position: 0,
            }
        })
        .collect();
    out.sort_by(|a, b| a.projected_total.total_cmp(&b.projected_total));
    for (i, p) in out.iter_mut().enumerate() {
        p.projected_position = i + 1;
    }
    out
}
