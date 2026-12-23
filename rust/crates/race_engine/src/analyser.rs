//! `RaceAnalyser`: the stateful analysis over one race's laps, stints and
//! positions.

use std::collections::{BTreeMap, BTreeSet, HashSet};

use crate::grid::{LapGrid, lap_end_times};
use crate::numeric::{mean, median, np_round, pairwise_sum, py_round, rolling_mean};
use crate::standalone::{PaceSummary, StintDegradation, compute_pace_summary, stint_degradation};
use crate::{DEG_FACTOR, DEG_THRESHOLD_LAPS, Lap, PositionSample, SC_THRESHOLD, Stint, none_last};

/// Whether a position change came from pitting first or staying out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapKind {
    /// The driver who pitted first came out ahead.
    Undercut,
    /// The driver who stayed out came out ahead.
    Overcut,
}

/// An undercut or overcut found by [`RaceAnalyser::detect_undercuts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PositionSwap {
    /// The lap the first driver pitted on.
    pub lap: u32,
    /// The driver who gained the place.
    pub attacking_driver: u32,
    /// The driver who lost it.
    pub defending_driver: u32,
    /// Undercut or overcut.
    pub kind: SwapKind,
}

/// Still racing, or out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RunningStatus {
    /// Completed a lap in the last three laps of the session.
    Running,
    /// Stopped before that: did not finish.
    Dnf,
}

/// One driver's line in [`RaceAnalyser::project_finishing_order`].
#[derive(Debug, Clone, PartialEq)]
pub struct Projection {
    /// Car number.
    pub driver: u32,
    /// Seconds at the finish on the shared clock, 3 decimals; infinite for a DNF.
    pub projected_total_time: f64,
    /// Position at the driver's latest lap, if known.
    pub current_position: Option<i64>,
    /// 1 for the projected winner; DNFs follow the running cars.
    pub projected_position: usize,
    /// Places gained (positive) or lost; `None` for a DNF or an unknown position.
    pub position_change: Option<i64>,
    /// Running or DNF.
    pub status: RunningStatus,
}

/// Wraps one race's laps, stints and positions and answers questions about
/// it, like the Python class of the same name.
///
/// Construction does the expensive preparation once: the "clean" laps (no
/// pit-out laps, no safety-car laps, positive times) and a position for every
/// driver on every lap.
#[derive(Debug, Clone)]
pub struct RaceAnalyser {
    laps: Vec<Lap>,
    stints: Vec<Stint>,
    clean: Vec<Lap>,
    /// (driver, lap) -> position. NaN where a row exists but no position is
    /// known yet, as in the Python frame (it matters: NaN compares false).
    lap_positions: BTreeMap<(u32, u32), f64>,
}

impl RaceAnalyser {
    /// Prepare the analysis. Takes ownership of `laps` and `stints` (the
    /// Python class copies its inputs; Rust can simply move them in).
    #[must_use]
    pub fn new(laps: Vec<Lap>, stints: Vec<Stint>, position: &[PositionSample]) -> Self {
        let clean = build_clean_laps(&laps);
        let lap_positions = build_lap_positions(&laps, position);
        Self { laps, stints, clean, lap_positions }
    }

    /// The laps every pace figure uses: positive times, no pit-out laps, none
    /// slower than 110% of the median (safety car), sorted by driver and lap.
    #[must_use]
    pub fn clean_laps(&self) -> &[Lap] {
        &self.clean
    }

    /// Track position of `driver` at the end of `lap`: `None` when unknown,
    /// possibly NaN (see the field docs).
    fn position_at(&self, driver: u32, lap: u32) -> Option<f64> {
        self.lap_positions.get(&(driver, lap)).copied()
    }

    /// Tyre age of `driver` on `lap`, from the last stint covering that lap.
    fn tyre_age(&self, driver: u32, lap: u32) -> Option<i64> {
        let stint = self.stints.iter().rev().find(|s| {
            s.driver_number == Some(driver)
                && s.lap_start.is_some_and(|start| start <= lap)
                && s.lap_end.is_some_and(|end| end >= lap)
        })?;
        let start = i64::from(stint.lap_start.unwrap_or(lap));
        // Python raises when tyre_age_at_start is NaN; Rust counts it as 0.
        Some(i64::from(lap) - start + i64::from(stint.tyre_age_at_start.unwrap_or(0)))
    }

    /// Laps on which `driver` pitted: the first lap of every stint but the first.
    fn pit_laps(&self, driver: u32) -> Vec<u32> {
        let mut stints: Vec<&Stint> =
            self.stints.iter().filter(|s| s.driver_number == Some(driver)).collect();
        stints.sort_by_key(|s| none_last(s.stint_number));
        stints.iter().skip(1).filter_map(|s| s.lap_start).collect()
    }

    /// Rolling mean of clean lap times per driver over `window` laps (using
    /// whatever laps there are at the start).
    #[must_use]
    pub fn rolling_pace(&self, window: usize) -> LapGrid {
        let mut columns: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
        let mut series: BTreeMap<u32, (Vec<u32>, Vec<f64>)> = BTreeMap::new();
        for lap in &self.clean {
            if let (Some(driver), Some(number), Some(time)) =
                (lap.driver_number, lap.lap_number, lap.duration())
            {
                let (laps, times) = series.entry(driver).or_default();
                laps.push(number);
                times.push(time);
            }
        }
        for (driver, (laps, times)) in series {
            let rolled = rolling_mean(&times, window, 1);
            columns.insert(driver, laps.into_iter().zip(rolled).collect());
        }
        LapGrid::from_columns(&columns)
    }

    /// Seconds behind whoever completed each lap first (built on
    /// [`lap_end_times`], so missing lap times don't skew it), 3 decimals.
    #[must_use]
    pub fn gap_to_leader(&self) -> LapGrid {
        let mut ends = lap_end_times(&self.laps);
        let width = ends.drivers.len();
        for row in 0..ends.laps.len() {
            let leader = ends.row(row).iter().copied().filter(|v| !v.is_nan()).fold(f64::INFINITY, f64::min);
            for v in &mut ends.values[row * width..(row + 1) * width] {
                *v = np_round(*v - leader, 3);
            }
        }
        ends
    }

    /// Undercuts and overcuts around pit stops.
    ///
    /// An **undercut**: driver A pits on lap N while B stays out; before the
    /// stop A was behind B, and within `lookahead` laps A is ahead. An
    /// **overcut**: A was ahead before pitting and B is ahead afterwards.
    #[must_use]
    pub fn detect_undercuts(&self, lookahead: u32) -> Vec<PositionSwap> {
        if self.stints.is_empty() || self.lap_positions.is_empty() {
            return Vec::new();
        }
        // Drivers in order of first appearance, like `Series.unique()`.
        let mut drivers: Vec<u32> = Vec::new();
        for driver in self.stints.iter().filter_map(|s| s.driver_number) {
            if !drivers.contains(&driver) {
                drivers.push(driver);
            }
        }

        let mut events = Vec::new();
        let mut seen: HashSet<(u32, u32, u32)> = HashSet::new();
        for &a in &drivers {
            for pit_lap in self.pit_laps(a) {
                let Some(before) = pit_lap.checked_sub(1) else { continue };
                let Some(a_pos_then) = self.position_at(a, before) else { continue };
                for &b in &drivers {
                    if b == a {
                        continue;
                    }
                    let Some(b_pos_then) = self.position_at(b, before) else { continue };
                    if self.pit_laps(b).contains(&pit_lap) {
                        continue; // both pitted on the same lap
                    }
                    let a_was_behind = a_pos_then > b_pos_then;
                    for check in pit_lap + 1..=pit_lap + lookahead {
                        let (Some(pos_a), Some(pos_b)) =
                            (self.position_at(a, check), self.position_at(b, check))
                        else {
                            continue;
                        };
                        let a_now_ahead = pos_a < pos_b;
                        let key = (pit_lap, a, b);
                        if seen.contains(&key) {
                            break;
                        }
                        let swap = if a_was_behind && a_now_ahead {
                            Some((a, b, SwapKind::Undercut))
                        } else if !a_was_behind && !a_now_ahead {
                            Some((b, a, SwapKind::Overcut))
                        } else {
                            None
                        };
                        if let Some((attacking_driver, defending_driver, kind)) = swap {
                            events.push(PositionSwap {
                                lap: pit_lap,
                                attacking_driver,
                                defending_driver,
                                kind,
                            });
                            seen.insert(key);
                            break;
                        }
                    }
                }
            }
        }
        events
    }

    /// Project the final order from each driver's time so far, recent clean
    /// pace (`window` laps) and tyre wear: +0.07 s per lap for every lap past
    /// 20 on the same tyres.
    ///
    /// Drivers with no lap in the session's last three laps are DNFs and go to
    /// the bottom, in car-number order.
    #[must_use]
    pub fn project_finishing_order(&self, laps_remaining: u32, window: usize) -> Vec<Projection> {
        let mut all_laps: Vec<&Lap> =
            self.laps.iter().filter(|lap| lap.duration().is_some_and(|d| d > 0.0)).collect();
        if all_laps.is_empty() {
            return Vec::new();
        }
        let session_max_lap = all_laps.iter().filter_map(|lap| lap.lap_number).max().unwrap_or(0);
        let dnf_cutoff = session_max_lap.saturating_sub(2).max(1);
        let ends = lap_end_times(&self.laps);

        all_laps.sort_by_key(|lap| none_last(lap.lap_number));
        let mut by_driver: BTreeMap<u32, Vec<&Lap>> = BTreeMap::new();
        for lap in all_laps {
            if let Some(driver) = lap.driver_number {
                by_driver.entry(driver).or_default().push(lap);
            }
        }

        let mut running = Vec::new();
        let mut retired = Vec::new();
        for (driver, group) in by_driver {
            let current_lap = group.iter().filter_map(|lap| lap.lap_number).max().unwrap_or(0);
            // Python's `int(pos) if pos else None`: 0 and NaN don't count.
            let current_position =
                self.position_at(driver, current_lap).filter(|p| *p != 0.0 && !p.is_nan()).map(|p| p as i64);

            if current_lap < dnf_cutoff {
                retired.push(Projection {
                    driver,
                    projected_total_time: f64::INFINITY,
                    current_position,
                    projected_position: 0,
                    position_change: None,
                    status: RunningStatus::Dnf,
                });
                continue;
            }

            // Time on the shared clock at the end of the current lap, else
            // (no time stamps for this driver) the sum of their own laps.
            let elapsed = match ends.get(current_lap, driver) {
                Some(t) if !t.is_nan() => t,
                _ => pairwise_sum(&group.iter().filter_map(|lap| lap.duration()).collect::<Vec<_>>()),
            };

            let recent: Vec<f64> = {
                let mut clean: Vec<&Lap> =
                    self.clean.iter().filter(|lap| lap.driver_number == Some(driver)).collect();
                clean.sort_by_key(|lap| none_last(lap.lap_number));
                let times: Vec<f64> = clean.iter().filter_map(|lap| lap.duration()).collect();
                times[times.len().saturating_sub(window)..].to_vec()
            };
            let base_pace = if recent.is_empty() { f64::INFINITY } else { mean(&recent) };

            let tyre_age = self.tyre_age(driver, current_lap).unwrap_or(0);
            let mut projected_remaining = 0.0;
            for i in 1..=i64::from(laps_remaining) {
                let age = tyre_age + i;
                let deg = if age > DEG_THRESHOLD_LAPS {
                    DEG_FACTOR * (age - DEG_THRESHOLD_LAPS) as f64
                } else {
                    0.0
                };
                projected_remaining += base_pace + deg;
            }

            running.push(Projection {
                driver,
                projected_total_time: py_round(elapsed + projected_remaining, 3),
                current_position,
                projected_position: 0,
                position_change: None,
                status: RunningStatus::Running,
            });
        }

        running.sort_by(|a, b| a.projected_total_time.total_cmp(&b.projected_total_time));
        for (i, p) in running.iter_mut().enumerate() {
            p.projected_position = i + 1;
            let place = i64::try_from(i + 1).unwrap_or(i64::MAX);
            p.position_change = p.current_position.map(|c| c - place);
        }
        let first_retired = running.len() + 1;
        for (i, p) in retired.iter_mut().enumerate() {
            p.projected_position = first_retired + i;
        }
        running.extend(retired);
        running
    }

    /// Degradation per driver and stint, from clean laps.
    #[must_use]
    pub fn tyre_degradation(&self) -> Vec<StintDegradation> {
        stint_degradation(&self.clean, &self.stints)
    }

    /// Pace statistics per driver, from clean laps.
    #[must_use]
    pub fn pace_summary(&self) -> Vec<PaceSummary> {
        compute_pace_summary(&self.clean)
    }
}

/// Remove pit-out laps, missing or non-positive times and safety-car laps.
fn build_clean_laps(laps: &[Lap]) -> Vec<Lap> {
    let timed: Vec<&Lap> = laps
        .iter()
        .filter(|lap| lap.duration().is_some_and(|d| d > 0.0) && lap.is_pit_out_lap != Some(true))
        .collect();
    let median_pace = median(&timed.iter().filter_map(|lap| lap.duration()).collect::<Vec<_>>());
    // Python skips the filter when the median is NaN (no laps) or not positive.
    let filter_slow = median_pace > 0.0;
    let mut clean: Vec<Lap> = timed
        .into_iter()
        .filter(|lap| !filter_slow || lap.duration().is_some_and(|d| d <= median_pace * SC_THRESHOLD))
        .cloned()
        .collect();
    clean.sort_by_key(|lap| (none_last(lap.driver_number), none_last(lap.lap_number)));
    clean
}

/// A position for each (driver, lap).
///
/// * Positions that carry `lap_number` (one per completed lap) are used as
///   they are: the latest report per driver and lap.
/// * Time-stamped positions are matched to the lap the driver was on, using
///   lap completion times ([`Lap::date`]); gaps are filled forward from the
///   last known position.
/// * Otherwise there is nothing to match on, and the map is empty.
fn build_lap_positions(laps: &[Lap], position: &[PositionSample]) -> BTreeMap<(u32, u32), f64> {
    let mut result = BTreeMap::new();
    if position.is_empty() {
        return result;
    }

    if position.iter().any(|p| p.lap_number.is_some()) {
        let mut rows: Vec<&PositionSample> = position
            .iter()
            .filter(|p| p.driver_number.is_some() && p.lap_number.is_some() && p.position.is_some())
            .collect();
        rows.sort_by_key(|p| none_last(p.date));
        // No forward fill here: a driver without a row hasn't completed that
        // lap (retired or lapped), and carrying a position forward would rank
        // them against cars still running.
        for p in rows {
            if let (Some(driver), Some(lap), Some(pos)) = (p.driver_number, p.lap_number, p.position) {
                result.insert((driver, lap), f64::from(pos)); // later rows overwrite earlier ones
            }
        }
        return result;
    }

    if !(position.iter().any(|p| p.date.is_some()) && laps.iter().any(|l| l.date.is_some())) {
        return result;
    }

    // Lap completions per driver, sorted by time (duplicates removed).
    let mut completions: BTreeMap<u32, Vec<(f1_time::Timestamp, u32)>> = BTreeMap::new();
    let mut unique = BTreeSet::new();
    for lap in laps {
        if let (Some(driver), Some(number), Some(date)) = (lap.driver_number, lap.lap_number, lap.date) {
            if unique.insert((driver, number, date)) {
                completions.entry(driver).or_default().push((date, number));
            }
        }
    }
    for list in completions.values_mut() {
        list.sort_by_key(|&(date, _)| date); // stable: equal times keep their order
    }

    // Each position report belongs to the last lap completed at or before it.
    // (pandas' `merge_asof(direction="backward")`; it refuses missing dates,
    // so Rust skips those rows.)
    let mut reports: Vec<&PositionSample> = position.iter().filter(|p| p.date.is_some()).collect();
    reports.sort_by_key(|p| p.date);
    let mut matched: BTreeMap<(u32, u32), f64> = BTreeMap::new();
    for p in reports {
        let (Some(driver), Some(date)) = (p.driver_number, p.date) else { continue };
        let Some(list) = completions.get(&driver) else { continue };
        let done = list.partition_point(|&(completed, _)| completed <= date);
        let Some(&(_, lap)) = done.checked_sub(1).and_then(|i| list.get(i)) else { continue };
        // The latest non-missing position wins; a group with none stays NaN.
        let slot = matched.entry((driver, lap)).or_insert(f64::NAN);
        if let Some(pos) = p.position {
            *slot = f64::from(pos);
        }
    }

    // Forward-fill over every lap number in the race, per driver.
    let all_laps: BTreeSet<u32> = laps.iter().filter_map(|l| l.lap_number).collect();
    let drivers: BTreeSet<u32> = matched.keys().map(|&(driver, _)| driver).collect();
    for driver in drivers {
        let mut last = f64::NAN;
        for &lap in &all_laps {
            if let Some(&pos) = matched.get(&(driver, lap)) {
                if !pos.is_nan() {
                    last = pos;
                }
            }
            result.insert((driver, lap), last);
        }
    }
    result
}
