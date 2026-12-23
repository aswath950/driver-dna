//! Better lap start times from back-to-back neighbours.

use std::collections::HashSet;

use crate::{MAX_LINK_GAP_S, Timestamp};

/// One row of a driver's laps, as OpenF1's `laps` endpoint gives them.
///
/// Missing values are `None` instead of NaN/NaT. A `lap_duration` that is
/// `Some` but not finite is treated as missing too.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LapRecord {
    /// Lap number, counting from 1.
    pub lap_number: u32,
    /// When OpenF1 says the lap started.
    pub date_start: Option<Timestamp>,
    /// Official lap time in seconds.
    pub lap_duration: Option<f64>,
}

/// Best estimate of when `lap_number` started, from one driver's laps.
///
/// OpenF1's `date_start` trails the real line crossing by a different amount
/// every lap (0-0.24 s in AUS 2026 qualifying). Lap durations are exact, so
/// every back-to-back neighbour gives another estimate of the same crossing:
/// its `date_start` minus (or plus) the official durations in between. An
/// estimate can only be late, never early, so the earliest is the closest.
///
/// Returns the lap's own `date_start` when no neighbour links up, and `None`
/// when the lap is missing or has no `date_start`. Duplicate lap numbers keep
/// their first row, as in the Python version.
///
/// (The Python version also returns None when the `laps` table lacks a
/// column; with a typed struct that case cannot happen.)
#[must_use]
pub fn refine_lap_start(laps: &[LapRecord], lap_number: u32) -> Option<Timestamp> {
    // Keep the first row per lap number, then sort by lap number. `insert`
    // returns false for a number already seen, which drops the repeat.
    let mut seen = HashSet::new();
    let mut laps: Vec<&LapRecord> = laps.iter().filter(|lap| seen.insert(lap.lap_number)).collect();
    laps.sort_by_key(|lap| lap.lap_number);

    // `?` on an Option returns None from the whole function when it is None.
    let i = laps.iter().position(|lap| lap.lap_number == lap_number)?;
    let own_start = laps[i].date_start?;

    // Every start in seconds relative to this lap's own start.
    let rel: Vec<Option<f64>> =
        laps.iter().map(|lap| lap.date_start.map(|start| start.seconds_since(own_start))).collect();

    // When lap j runs straight into lap j + 1: lap j's duration and both laps'
    // starts. A closure: an inline function that can read `laps` and `rel`.
    let link = |j: usize| -> Option<Link> {
        let (this, next) = (laps[j], laps[j + 1]);
        let duration = this.lap_duration.filter(|d| d.is_finite())?;
        let (rel_this, rel_next) = (rel[j]?, rel[j + 1]?);
        let consecutive = next.lap_number == this.lap_number + 1;
        let on_time = (rel_next - rel_this - duration).abs() <= MAX_LINK_GAP_S;
        // `then_some` turns `true` into `Some(..)` and `false` into None.
        (consecutive && on_time).then_some(Link { duration, rel_this, rel_next })
    };

    let mut best = 0.0_f64;

    // Later laps: their start minus the laps in between.
    let mut elapsed = 0.0;
    let mut j = i;
    while j + 1 < laps.len() {
        // `let ... else` destructures the Some or runs the else block.
        let Some(Link { duration, rel_next, .. }) = link(j) else { break };
        elapsed += duration;
        best = best.min(rel_next - elapsed);
        j += 1;
    }

    // Earlier laps: their start plus the laps in between.
    let mut elapsed = 0.0;
    let mut j = i;
    while j > 0 {
        let Some(Link { duration, rel_this, .. }) = link(j - 1) else { break };
        elapsed += duration;
        best = best.min(rel_this + elapsed);
        j -= 1;
    }

    // Rounded to the microsecond: the inputs are whole milliseconds, so this
    // only drops float noise.
    Some(own_start.offset_by_seconds(best.max(-MAX_LINK_GAP_S)))
}

/// Two back-to-back laps, as seen from the lap being refined.
struct Link {
    /// Official duration of the earlier lap.
    duration: f64,
    /// Start of the earlier lap, in seconds relative to the refined lap's start.
    rel_this: f64,
    /// Start of the later lap, likewise.
    rel_next: f64,
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: Timestamp = Timestamp::from_micros(1_772_863_200_000_000);

    fn laps(starts: &[f64], durations: &[f64]) -> Vec<LapRecord> {
        starts
            .iter()
            .zip(durations)
            .zip(1..)
            .map(|((&s, &d), n)| LapRecord {
                lap_number: n,
                date_start: Some(T0.offset_by_seconds(s)),
                lap_duration: Some(d),
            })
            .collect()
    }

    // True crossings at 0, 80, 160.5 and 241 s, reported late by 0.20, 0.15,
    // 0.03 and 0.10 s.
    const STARTS: [f64; 4] = [0.20, 80.15, 160.53, 241.10];
    const DURATIONS: [f64; 4] = [80.0, 80.5, 80.5, 81.0];

    #[test]
    fn takes_earliest_back_to_back_estimate() {
        let laps = laps(&STARTS, &DURATIONS);
        assert_eq!(refine_lap_start(&laps, 2), Some(T0.offset_by_seconds(80.03)));
        assert_eq!(refine_lap_start(&laps, 1), Some(T0.offset_by_seconds(0.03)));
        assert_eq!(refine_lap_start(&laps, 4), Some(T0.offset_by_seconds(241.03)));
    }

    #[test]
    fn does_not_link_across_a_pit_stop() {
        let mut starts = STARTS;
        starts[2] += 25.0;
        let laps = laps(&starts, &DURATIONS);
        assert_eq!(refine_lap_start(&laps, 2), Some(T0.offset_by_seconds(80.15)));
    }

    #[test]
    fn unknown_lap_or_start() {
        let mut laps = laps(&STARTS, &DURATIONS);
        assert_eq!(refine_lap_start(&laps, 9), None);
        laps[1].date_start = None;
        assert_eq!(refine_lap_start(&laps, 2), None);
        assert_eq!(refine_lap_start(&[], 1), None);
    }
}
