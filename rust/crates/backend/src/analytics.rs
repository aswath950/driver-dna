//! Race analysis: database rows in, [`RaceAnalyser`] answers out. A port of
//! the Python backend's `app/services/analytics_service.py`.
//!
//! The database keeps lap aggregates only, so two of the analyser's three
//! inputs are rebuilt from the laps, as in Python:
//!
//! * **Stints** from runs of the same compound in each driver's laps.
//! * **Positions** from lap completion times: whoever completed lap N first
//!   was P1 on lap N, and so on.
//!
//! Every function here is pure (no database, no HTTP), so it is tested on its
//! own; the handlers in [`crate::routes`] only fetch rows and call it.

use std::collections::HashMap;

use f1_time::Timestamp;
use race_engine::{Lap, PositionSample, RaceAnalyser, Stint, SwapKind, lap_end_times};
use serde::Serialize;

use crate::db::SessionLapRow;

/// Used when a session has no start time, as in Python.
pub const DEFAULT_SESSION_START: Timestamp = Timestamp::from_micros(1_704_067_200_000_000); // 2024-01-01T00:00:00Z

/// Driver id <-> car number for one session.
#[derive(Debug, Clone, Default)]
pub struct CarNumbers {
    by_driver: HashMap<i32, u32>,
    by_number: HashMap<u32, i32>,
}

impl CarNumbers {
    /// From `(driver_id, car_number)` rows. When two drivers share a number,
    /// the later row wins the reverse lookup, as with Python's dict inversion.
    #[must_use]
    pub fn new(rows: &[(i32, u32)]) -> Self {
        let mut map = Self::default();
        for &(driver, number) in rows {
            map.by_driver.insert(driver, number);
            map.by_number.insert(number, driver);
        }
        map
    }

    /// The car number of `driver_id`.
    #[must_use]
    pub fn number(&self, driver_id: i32) -> Option<u32> {
        self.by_driver.get(&driver_id).copied()
    }

    /// The driver id behind car `number`.
    #[must_use]
    pub fn driver(&self, number: u32) -> Option<i32> {
        self.by_number.get(&number).copied()
    }
}

/// One lap, keyed by car number, with the fields the analysis uses.
#[derive(Debug, Clone, PartialEq)]
pub struct AnalysisLap {
    /// Car number.
    pub driver_number: u32,
    /// Lap number.
    pub lap_number: u32,
    /// Seconds; NaN when not timed.
    pub lap_duration: f64,
    /// Started from the pit exit.
    pub is_pit_out_lap: bool,
    /// Compound text. A missing compound reads `"None"`, because Python turns
    /// it into a string with `str(None)`.
    pub compound: String,
    /// Tyre age in laps.
    pub tyre_life: Option<i32>,
    /// When the lap started. The race engine uses it to put every driver's
    /// lap ends on one clock.
    pub date_start: Option<Timestamp>,
}

/// The session's laps keyed by car number, sorted by car then lap. Laps of
/// drivers without a car number are dropped. (Python's `_load_laps_df`.)
#[must_use]
pub fn analysis_laps(rows: &[SessionLapRow], cars: &CarNumbers) -> Vec<AnalysisLap> {
    let mut laps: Vec<AnalysisLap> = rows
        .iter()
        .filter_map(|row| {
            Some(AnalysisLap {
                driver_number: cars.number(row.driver_id)?,
                lap_number: u32::try_from(row.lap_number).ok()?,
                lap_duration: row.lap_time_ms.map_or(f64::NAN, |ms| f64::from(ms) / 1000.0),
                is_pit_out_lap: row.is_pit_out,
                compound: row.compound.clone().unwrap_or_else(|| "None".to_owned()),
                tyre_life: row.tyre_life,
                date_start: row.date_start_us.map(Timestamp::from_micros),
            })
        })
        .collect();
    laps.sort_by_key(|lap| (lap.driver_number, lap.lap_number));
    laps
}

/// Stints rebuilt from runs of the same compound in each driver's laps.
/// (Python's `_build_stints_df`.) `laps` must be sorted as
/// [`analysis_laps`] sorts them.
#[must_use]
pub fn build_stints(laps: &[AnalysisLap]) -> Vec<Stint> {
    let mut stints = Vec::new();
    // `chunk_by` splits the sorted laps into one slice per driver.
    for driver_laps in laps.chunk_by(|a, b| a.driver_number == b.driver_number) {
        let (Some(mut start), Some(last)) = (driver_laps.first(), driver_laps.last()) else { continue };
        let mut number = 1;
        for (prev, lap) in driver_laps.iter().zip(&driver_laps[1..]) {
            if lap.compound != start.compound {
                stints.push(stint(start, prev, number));
                number += 1;
                start = lap;
            }
        }
        stints.push(stint(start, last, number));
    }
    stints
}

fn stint(first: &AnalysisLap, last: &AnalysisLap, number: u32) -> Stint {
    Stint {
        driver_number: Some(first.driver_number),
        stint_number: Some(number),
        compound: Some(first.compound.clone()),
        // Python: `fillna(0).astype(int)`.
        tyre_age_at_start: Some(first.tyre_life.map_or(0, |age| u32::try_from(age).unwrap_or(0))),
        lap_start: Some(first.lap_number),
        lap_end: Some(last.lap_number),
    }
}

/// The laps as the race engine takes them.
#[must_use]
pub fn engine_laps(laps: &[AnalysisLap]) -> Vec<Lap> {
    laps.iter()
        .map(|lap| Lap {
            driver_number: Some(lap.driver_number),
            lap_number: Some(lap.lap_number),
            lap_duration: Some(lap.lap_duration),
            is_pit_out_lap: Some(lap.is_pit_out_lap),
            date_start: lap.date_start,
            ..Lap::default()
        })
        .collect()
}

/// A position per driver per lap, from lap completion times: the driver who
/// completed lap N first is P1 on lap N. (Python's `_synthesise_position_df`.)
///
/// Drivers who completed a lap at the same instant keep car-number order;
/// Python's sort leaves such ties in no promised order.
#[must_use]
pub fn synthesise_positions(laps: &[Lap], session_start: Timestamp) -> Vec<PositionSample> {
    let ends = lap_end_times(laps);
    let mut out = Vec::new();
    for (row, &lap) in ends.laps.iter().enumerate() {
        let mut finished: Vec<(u32, f64)> = ends
            .drivers
            .iter()
            .zip(ends.row(row))
            .filter(|(_, t)| !t.is_nan())
            .map(|(&d, &t)| (d, t))
            .collect();
        finished.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (position, (driver, seconds)) in (1..).zip(finished) {
            out.push(PositionSample {
                driver_number: Some(driver),
                position: Some(position),
                date: Some(session_start.offset_by_seconds(seconds)),
                lap_number: Some(lap),
            });
        }
    }
    out
}

/// The analyser for one session, or `None` when it has no laps to analyse.
#[must_use]
pub fn build_analyser(
    rows: &[SessionLapRow],
    cars: &CarNumbers,
    session_start: Timestamp,
) -> Option<RaceAnalyser> {
    let laps = analysis_laps(rows, cars);
    if laps.is_empty() {
        return None;
    }
    let stints = build_stints(&laps);
    let engine = engine_laps(&laps);
    let positions = synthesise_positions(&engine, session_start);
    Some(RaceAnalyser::new(engine, stints, &positions))
}

/// `GET .../analytics/rolling-pace` row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RollingPaceRow {
    /// Internal driver id.
    pub driver_id: i32,
    /// Lap number.
    pub lap: u32,
    /// Rolling mean lap time in seconds.
    pub rolling_sec: f64,
}

/// `GET .../analytics/gap-to-leader` row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GapRow {
    /// Internal driver id.
    pub driver_id: i32,
    /// Lap number.
    pub lap: u32,
    /// Seconds behind the leader.
    pub gap_sec: f64,
}

/// `GET .../analytics/undercuts` row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UndercutEvent {
    /// Lap the first driver pitted on.
    pub lap: u32,
    /// Driver id who gained the place.
    pub attacker_id: i32,
    /// Driver id who lost it.
    pub victim_id: i32,
    /// `"undercut"` or `"overcut"`.
    #[serde(rename = "type")]
    pub kind: &'static str,
}

/// `GET .../analytics/tyre-degradation` row.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DegradationRow {
    /// Internal driver id.
    pub driver_id: i32,
    /// Stint number.
    pub stint: u32,
    /// Tyre compound.
    pub compound: String,
    /// Laps used for the fit.
    pub laps_in_stint: usize,
    /// Seconds lost per lap.
    pub deg_sec_per_lap: f64,
    /// Mean lap time in seconds.
    pub mean_pace_sec: f64,
}

/// Every known value of a laps x drivers grid, lap by lap, as
/// `(driver_id, lap, value)`. Cars with no driver id are skipped.
fn grid_cells(grid: &race_engine::LapGrid, cars: &CarNumbers) -> Vec<(i32, u32, f64)> {
    let mut out = Vec::new();
    for (row, &lap) in grid.laps.iter().enumerate() {
        for (&number, &value) in grid.drivers.iter().zip(grid.row(row)) {
            if let (false, Some(driver)) = (value.is_nan(), cars.driver(number)) {
                out.push((driver, lap, value));
            }
        }
    }
    out
}

/// Rolling pace rows. (Python's `rolling_pace_rows`.)
#[must_use]
pub fn rolling_pace_rows(analyser: &RaceAnalyser, window: usize, cars: &CarNumbers) -> Vec<RollingPaceRow> {
    grid_cells(&analyser.rolling_pace(window), cars)
        .into_iter()
        .map(|(driver_id, lap, rolling_sec)| RollingPaceRow { driver_id, lap, rolling_sec })
        .collect()
}

/// Gap-to-leader rows. (Python's `gap_to_leader_rows`.)
#[must_use]
pub fn gap_to_leader_rows(analyser: &RaceAnalyser, cars: &CarNumbers) -> Vec<GapRow> {
    grid_cells(&analyser.gap_to_leader(), cars)
        .into_iter()
        .map(|(driver_id, lap, gap_sec)| GapRow { driver_id, lap, gap_sec })
        .collect()
}

/// Undercut and overcut events. (Python's `undercut_events`, with the
/// analyser's default 3-lap lookahead.)
#[must_use]
pub fn undercut_events(analyser: &RaceAnalyser, cars: &CarNumbers) -> Vec<UndercutEvent> {
    analyser
        .detect_undercuts(3)
        .into_iter()
        .filter_map(|swap| {
            Some(UndercutEvent {
                lap: swap.lap,
                attacker_id: cars.driver(swap.attacking_driver)?,
                victim_id: cars.driver(swap.defending_driver)?,
                kind: match swap.kind {
                    SwapKind::Undercut => "undercut",
                    SwapKind::Overcut => "overcut",
                },
            })
        })
        .collect()
}

/// Tyre degradation rows; a missing slope or pace reads 0.0, as in Python.
/// (Python's `degradation_rows`.)
#[must_use]
pub fn degradation_rows(analyser: &RaceAnalyser, cars: &CarNumbers) -> Vec<DegradationRow> {
    let zero_if_nan = |v: f64| if v.is_nan() { 0.0 } else { v };
    analyser
        .tyre_degradation()
        .into_iter()
        .filter_map(|stint| {
            Some(DegradationRow {
                driver_id: cars.driver(stint.driver_number)?,
                stint: stint.stint_number,
                compound: stint.compound.unwrap_or_else(|| "None".to_owned()),
                laps_in_stint: stint.laps_in_stint,
                deg_sec_per_lap: zero_if_nan(stint.deg_per_lap),
                mean_pace_sec: zero_if_nan(stint.mean_pace),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(
        driver_id: i32,
        lap_number: i32,
        ms: Option<i32>,
        compound: Option<&str>,
        tyre_life: i32,
    ) -> SessionLapRow {
        SessionLapRow {
            driver_id,
            lap_number,
            lap_time_ms: ms,
            is_pit_out: false,
            compound: compound.map(str::to_owned),
            tyre_life: Some(tyre_life),
            date_start_us: None,
        }
    }

    fn cars() -> CarNumbers {
        CarNumbers::new(&[(10, 44), (20, 1)])
    }

    #[test]
    fn laps_are_keyed_by_car_number_and_sorted() {
        let rows = [
            row(10, 2, Some(91_000), Some("SOFT"), 2),
            row(20, 1, None, Some("SOFT"), 1),
            row(10, 1, Some(90_500), None, 1),
            row(99, 1, Some(90_000), Some("SOFT"), 1), // no car number: dropped
        ];
        let laps = analysis_laps(&rows, &cars());
        let keys: Vec<(u32, u32)> = laps.iter().map(|l| (l.driver_number, l.lap_number)).collect();
        assert_eq!(keys, [(1, 1), (44, 1), (44, 2)]);
        assert!(laps[0].lap_duration.is_nan());
        assert_eq!(laps[1].lap_duration, 90.5);
        assert_eq!(laps[1].compound, "None");
    }

    #[test]
    fn stints_split_on_compound_changes() {
        let rows = [
            row(10, 1, Some(90_000), Some("SOFT"), 3),
            row(10, 2, Some(90_000), Some("SOFT"), 4),
            row(10, 3, Some(90_000), Some("HARD"), 0),
            row(10, 4, Some(90_000), Some("HARD"), 1),
            row(10, 5, Some(90_000), Some("SOFT"), 7),
            row(20, 1, Some(90_000), Some("MEDIUM"), 0),
        ];
        let stints = build_stints(&analysis_laps(&rows, &cars()));
        let summary: Vec<(u32, u32, &str, u32, u32, u32)> = stints
            .iter()
            .map(|s| {
                (
                    s.driver_number.unwrap(),
                    s.stint_number.unwrap(),
                    s.compound.as_deref().unwrap(),
                    s.tyre_age_at_start.unwrap(),
                    s.lap_start.unwrap(),
                    s.lap_end.unwrap(),
                )
            })
            .collect();
        assert_eq!(
            summary,
            [
                (1, 1, "MEDIUM", 0, 1, 1),
                (44, 1, "SOFT", 3, 1, 2),
                (44, 2, "HARD", 0, 3, 4),
                (44, 3, "SOFT", 7, 5, 5)
            ]
        );
    }

    #[test]
    fn positions_follow_lap_completion_order() {
        let rows = [
            row(10, 1, Some(91_000), Some("SOFT"), 1),
            row(10, 2, Some(90_000), Some("SOFT"), 2),
            row(20, 1, Some(90_000), Some("SOFT"), 1),
            row(20, 2, Some(92_000), Some("SOFT"), 2),
        ];
        let laps = engine_laps(&analysis_laps(&rows, &cars()));
        let positions = synthesise_positions(&laps, DEFAULT_SESSION_START);
        let order: Vec<(u32, u32, u32)> = positions
            .iter()
            .map(|p| (p.lap_number.unwrap(), p.position.unwrap(), p.driver_number.unwrap()))
            .collect();
        // Lap 1: car 1 (90 s) ahead of car 44 (91 s). Lap 2 ends at 182 s vs 181 s.
        assert_eq!(order, [(1, 1, 1), (1, 2, 44), (2, 1, 44), (2, 2, 1)]);
        assert_eq!(positions[0].date, Some(DEFAULT_SESSION_START.offset_by_seconds(90.0)));
    }

    #[test]
    fn no_laps_means_no_analyser() {
        assert!(build_analyser(&[], &cars(), DEFAULT_SESSION_START).is_none());
        let orphan = [row(99, 1, Some(90_000), Some("SOFT"), 1)];
        assert!(build_analyser(&orphan, &cars(), DEFAULT_SESSION_START).is_none());
    }
}
