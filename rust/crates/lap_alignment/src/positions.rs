//! Integrating one lap's speed samples into positions along the lap.

use crate::numeric::{cmp_finite, interp};
use crate::{MAX_SECTOR_STRETCH, SECTOR_SUM_TOLERANCE_S, Timestamp};

/// The official timing of one lap: the keyword arguments of the Python
/// `lap_positions` that belong to the lap rather than the circuit.
///
/// Build one with [`LapTiming::new`] and Rust's struct update syntax:
///
/// ```
/// # use lap_alignment::LapTiming;
/// let timing = LapTiming { sector_times: Some([27.1, 18.9, 33.0]), ..LapTiming::new(79.0) };
/// assert_eq!(timing.lap_start, None);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LapTiming {
    /// Official lap time in seconds.
    pub lap_duration: f64,
    /// When the lap crossed the line (see [`refine_lap_start`](crate::refine_lap_start)).
    /// Without it the earliest sample stands in for it.
    pub lap_start: Option<Timestamp>,
    /// Official S1, S2 and S3 times in seconds; turns on sector anchoring
    /// together with the circuit's sector fractions.
    ///
    /// A fixed-size array `[f64; 3]` says "exactly three" in the type, so the
    /// shape check the Python version does at run time is done by the compiler.
    pub sector_times: Option<[f64; 3]>,
}

impl LapTiming {
    /// Timing with only the lap duration known.
    #[must_use]
    pub const fn new(lap_duration: f64) -> Self {
        Self { lap_duration, lap_start: None, sector_times: None }
    }
}

/// Where a lap's samples sit along the lap (0 = start line, 1 = finish line).
#[derive(Debug, Clone, PartialEq)]
pub struct LapPositions {
    /// Lap fraction per input sample; NaN outside the lap or without a timestamp.
    pub sample_frac: Vec<f64>,
    /// Lap fraction at each integration knot, start line to finish line
    /// (non-decreasing).
    pub knot_frac: Vec<f64>,
    /// Seconds since the start line at each knot (0 ... `lap_duration`).
    pub knot_time: Vec<f64>,
    /// Whether sector anchoring was applied.
    pub sector_anchored: bool,
}

/// Integrate one lap's speed samples into positions along the lap.
///
/// `dates` are the sample timestamps (`None` for a missing one) and
/// `speed_kmh` the speeds in km/h (NaN for a missing one). Samples before the
/// line or after `lap_start + lap_duration` (the fetch buffer) are only used to
/// interpolate the speed on the line itself.
///
/// `sector_fractions` (where the S1 and S2 lines sit, as fractions of the lap)
/// together with `timing.sector_times` switch on sector anchoring. It is
/// skipped when either is missing or inconsistent with the lap.
///
/// Returns `None` when the lap duration is not a positive number or fewer than
/// two samples with a speed fall inside the lap.
///
/// # Panics
///
/// When `dates` and `speed_kmh` differ in length.
#[must_use]
pub fn lap_positions(
    dates: &[Option<Timestamp>],
    speed_kmh: &[f64],
    timing: &LapTiming,
    sector_fractions: Option<[f64; 2]>,
) -> Option<LapPositions> {
    assert_eq!(dates.len(), speed_kmh.len(), "lap_positions: one speed per date");
    let lap_end = timing.lap_duration;
    if !(lap_end.is_finite() && lap_end > 0.0) {
        return None;
    }

    // `.iter().flatten()` over Options skips the Nones.
    let origin = timing.lap_start.or_else(|| dates.iter().flatten().min().copied())?;
    let tau: Vec<f64> = dates.iter().map(|date| date.map_or(f64::NAN, |t| t.seconds_since(origin))).collect();

    // Samples with both a time and a speed, in time order. `sort_by` is stable,
    // so samples with the same time keep their input order (like NumPy's
    // `argsort(kind="stable")`).
    let mut samples: Vec<(f64, f64)> = tau
        .iter()
        .zip(speed_kmh)
        .map(|(&t, &kmh)| (t, kmh / 3.6))
        .filter(|(t, v)| t.is_finite() && v.is_finite())
        .collect();
    samples.sort_by(|a, b| cmp_finite(a.0, b.0));

    // Strictly inside the lap, one sample per time (the first one wins).
    let mut inside: Vec<(f64, f64)> =
        samples.iter().copied().filter(|&(t, _)| t > 0.0 && t < lap_end).collect();
    inside.dedup_by(|later, earlier| later.0 == earlier.0);
    let (&first_in, &last_in) = (inside.first()?, inside.last()?);
    if inside.len() < 2 {
        return None;
    }

    // Speed exactly on the line at both ends: interpolated when a sample exists
    // on the far side of it, otherwise held from the nearest sample. (Fetch
    // windows start at date_start, so the start is usually held: the line sits
    // on the main straight, where speed barely changes.)
    let v_start = match samples.iter().rev().find(|&&(t, _)| t <= 0.0) {
        Some(&(t, v)) => interp(0.0, &[t, first_in.0], &[v, first_in.1]),
        None => first_in.1,
    };
    let v_end = match samples.iter().find(|&&(t, _)| t >= lap_end) {
        Some(&(t, v)) => interp(lap_end, &[last_in.0, t], &[last_in.1, v]),
        None => last_in.1,
    };

    // Integration knots: the start line, every sample inside, the finish line.
    let mut knot_t = Vec::with_capacity(inside.len() + 4);
    let mut knot_v = Vec::with_capacity(inside.len() + 4);
    knot_t.push(0.0);
    knot_v.push(v_start);
    for &(t, v) in &inside {
        knot_t.push(t);
        knot_v.push(v);
    }
    knot_t.push(lap_end);
    knot_v.push(v_end);

    let crossings = sector_crossings(timing.sector_times, lap_end);
    if let Some(crossings) = crossings {
        // Knots on the sector lines (speed interpolated, which leaves the
        // trapezoid integral unchanged) so anchoring pins them exactly. Both
        // speeds are read off the knots as they were, before either insert.
        let new: Vec<(f64, f64)> = crossings
            .iter()
            .filter(|c| !knot_t.contains(c))
            .map(|&c| (c, interp(c, &knot_t, &knot_v)))
            .collect();
        for (t, v) in new {
            let at = knot_t.partition_point(|&k| k < t);
            knot_t.insert(at, t);
            knot_v.insert(at, v);
        }
    }

    // Trapezoid rule, accumulated left to right like `np.cumsum`.
    let mut dist = Vec::with_capacity(knot_t.len());
    let mut total = 0.0;
    dist.push(total);
    // Not `f64::midpoint`: it rounds differently, and this must match NumPy's
    // `0.5 * (a + b) * dt` bit for bit.
    #[allow(clippy::manual_midpoint)]
    for k in 1..knot_t.len() {
        total += 0.5 * (knot_v[k] + knot_v[k - 1]) * (knot_t[k] - knot_t[k - 1]);
        dist.push(total);
    }
    // A NaN total must fail too, hence the explicit check.
    if total.is_nan() || total <= 0.0 {
        return None;
    }

    let anchored = crossings.and_then(|c| anchor_to_sectors(&knot_t, &dist, c, sector_fractions));
    let sector_anchored = anchored.is_some();
    let knot_frac = anchored.unwrap_or_else(|| dist.iter().map(|d| d / total).collect());

    let sample_frac = tau
        .iter()
        .map(|&t| {
            if t.is_finite() && (0.0..=lap_end).contains(&t) {
                interp(t, &knot_t, &knot_frac)
            } else {
                f64::NAN
            }
        })
        .collect();

    Some(LapPositions { sample_frac, knot_frac, knot_time: knot_t, sector_anchored })
}

/// Seconds into the lap at which the car crossed the S1 and S2 lines, or `None`
/// when the official sector times are missing or don't add up to the lap.
fn sector_crossings(sector_times: Option<[f64; 3]>, lap_duration: f64) -> Option<[f64; 2]> {
    let [s1, s2, s3] = sector_times?;
    if [s1, s2, s3].iter().any(|s| !s.is_finite() || *s <= 0.0) {
        return None;
    }
    if (s1 + s2 + s3 - lap_duration).abs() > SECTOR_SUM_TOLERANCE_S {
        return None;
    }
    Some([s1, s1 + s2])
}

/// Lap fraction per knot with the official sector crossings pinned to the
/// sector lines (piecewise linear in distance), or `None` if not applicable.
fn anchor_to_sectors(
    knot_t: &[f64],
    dist: &[f64],
    crossings: [f64; 2],
    sector_fractions: Option<[f64; 2]>,
) -> Option<Vec<f64>> {
    let [line1, line2] = sector_fractions?;
    let valid = line1.is_finite() && line2.is_finite() && 0.0 < line1 && line1 < line2 && line2 < 1.0;
    if !valid {
        return None;
    }

    let lap_end = *knot_t.last()?;
    // `array.map` builds a new fixed-size array: distance at each sector edge.
    let cross_d = [0.0, crossings[0], crossings[1], lap_end].map(|t| interp(t, knot_t, dist));
    let target = [0.0, line1, line2, 1.0];

    let natural: Vec<f64> = cross_d.windows(2).map(|w| (w[1] - w[0]) / cross_d[3]).collect();
    if natural.iter().any(|&n| n <= 0.0) {
        return None;
    }
    // Not `!(lo..=hi).contains(..)`: a NaN stretch passes here, as in Python.
    #[allow(clippy::manual_range_contains)]
    let too_far = target
        .windows(2)
        .zip(&natural)
        .map(|(w, n)| (w[1] - w[0]) / n)
        .any(|stretch| stretch > MAX_SECTOR_STRETCH || stretch < 1.0 / MAX_SECTOR_STRETCH);
    if too_far {
        return None;
    }
    Some(dist.iter().map(|&d| interp(d, &cross_d, &target)).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const T0: Timestamp = Timestamp::from_micros(1_772_863_200_000_000);
    const LAP: f64 = 30.0;

    /// v = 50 + 2t m/s: linear, so the trapezoid rule is exact.
    fn accelerating(times: &[f64]) -> (Vec<Option<Timestamp>>, Vec<f64>) {
        let dates = times.iter().map(|&t| Some(T0.offset_by_seconds(t))).collect();
        let speed = times.iter().map(|&t| (50.0 + 2.0 * t) * 3.6).collect();
        (dates, speed)
    }

    fn distance(t: f64) -> f64 {
        50.0 * t + t * t
    }

    #[test]
    fn samples_land_where_they_are() {
        // -0.15 s to 30.36 s in 0.27 s steps: samples straddle both lines.
        let times: Vec<f64> = (0..114).map(|i| -0.15 + 0.27 * f64::from(i)).collect();
        let (dates, speed) = accelerating(&times);
        let timing = LapTiming { lap_start: Some(T0), ..LapTiming::new(LAP) };
        let pos = lap_positions(&dates, &speed, &timing, None).unwrap();
        assert!(!pos.sector_anchored);
        for (&t, &frac) in times.iter().zip(&pos.sample_frac) {
            if (0.0..=LAP).contains(&t) {
                // Timestamps are rounded to the microsecond, hence the tolerance.
                assert!((frac - distance(t) / distance(LAP)).abs() < 1e-6, "t={t}");
            } else {
                assert!(frac.is_nan());
            }
        }
    }

    #[test]
    fn anchors_only_with_consistent_sectors() {
        let times: Vec<f64> = (0..112).map(|i| 0.27 * f64::from(i)).collect();
        let (dates, speed) = accelerating(&times);
        let s = [10.0, 10.0, 10.0];
        let natural = [distance(10.0) / distance(LAP), distance(20.0) / distance(LAP)];
        let timing = LapTiming { lap_start: Some(T0), sector_times: Some(s), ..LapTiming::new(LAP) };
        let pos = lap_positions(&dates, &speed, &timing, Some(natural)).unwrap();
        assert!(pos.sector_anchored);

        let bad_sum = LapTiming { sector_times: Some([10.0, 10.0, 11.0]), ..timing };
        assert!(!lap_positions(&dates, &speed, &bad_sum, Some(natural)).unwrap().sector_anchored);
        let stretched = [natural[0] * 1.3, natural[1]];
        assert!(!lap_positions(&dates, &speed, &timing, Some(stretched)).unwrap().sector_anchored);
    }

    #[test]
    fn rejects_unusable_laps() {
        let (dates, speed) = accelerating(&[1.0, 2.0]);
        assert!(lap_positions(&dates, &speed, &LapTiming::new(0.0), None).is_none());
        assert!(lap_positions(&dates, &speed, &LapTiming::new(f64::NAN), None).is_none());
        let timing = LapTiming { lap_start: Some(T0), ..LapTiming::new(1.5) };
        assert!(lap_positions(&dates, &speed, &timing, None).is_none());
        assert!(lap_positions(&[None, None], &speed, &LapTiming::new(5.0), None).is_none());
    }
}
