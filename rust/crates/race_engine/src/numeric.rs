//! The NumPy and pandas arithmetic the port needs, written to give the same
//! bits.
//!
//! Floating-point addition isn't associative: `(a + b) + c` and `a + (b + c)`
//! can differ in the last bit. NumPy and pandas each add numbers in their own
//! order (and pandas sometimes with Kahan compensation), so a plain `iter().sum()`
//! would drift from Python by a few units in the last place. Each function
//! here copies the order of the routine it is named after.

/// `numpy.sum` of a float64 array: NumPy's pairwise summation.
///
/// Fewer than 8 values are added in order. Up to 128 are added in eight
/// interleaved running sums, combined as a tree. Longer arrays are split in
/// two (at a multiple of 8) and each half summed recursively. Pandas'
/// `Series.sum` and `Series.mean` end up here too.
pub(crate) fn pairwise_sum(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        let mut total = 0.0;
        for &v in values {
            total += v;
        }
        total
    } else if n <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&values[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for (j, acc) in r.iter_mut().enumerate() {
                *acc += values[i + j];
            }
            i += 8;
        }
        let mut total = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &values[i..] {
            total += v;
        }
        total
    } else {
        let half = n / 2;
        let half = half - half % 8;
        pairwise_sum(&values[..half]) + pairwise_sum(&values[half..])
    }
}

/// `numpy.mean` / `Series.mean` (no NaN in `values`): pairwise sum, then one
/// division. NaN for an empty slice, as NumPy gives (with a warning).
pub(crate) fn mean(values: &[f64]) -> f64 {
    pairwise_sum(values) / values.len() as f64
}

/// The median of the non-NaN values (NaN when there are none): the middle
/// value, or the mean of the two middle values. Matches `Series.median`,
/// `DataFrame.median(axis=1)` and pandas' groupby median, which all pick the
/// same exact values and average two of them as `(a + b) / 2`.
pub(crate) fn median(values: &[f64]) -> f64 {
    let mut sorted: Vec<f64> = values.iter().copied().filter(|v| !v.is_nan()).collect();
    if sorted.is_empty() {
        return f64::NAN;
    }
    // `total_cmp` gives floats a total order, which `sort_by` needs.
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    // `(a + b) / 2.0` on purpose, not `f64::midpoint`: it is the exact
    // expression pandas evaluates.
    #[allow(clippy::manual_midpoint)]
    if n % 2 == 1 { sorted[n / 2] } else { (sorted[n / 2] + sorted[n / 2 - 1]) / 2.0 }
}

/// pandas' groupby `mean`: Kahan-compensated running sum, then one division.
pub(crate) fn kahan_mean(values: &[f64]) -> f64 {
    let (mut sum, mut compensation) = (0.0_f64, 0.0_f64);
    for &v in values {
        let y = v - compensation;
        let t = sum + y;
        compensation = t - sum - y;
        if compensation.is_nan() {
            compensation = 0.0; // pandas resets it after an infinity
        }
        sum = t;
    }
    sum / values.len() as f64
}

/// pandas' groupby `std` (ddof = 1): Welford's online variance, then a square
/// root. NaN with fewer than two values.
pub(crate) fn welford_std(values: &[f64]) -> f64 {
    let (mut count, mut mean, mut m2) = (0.0_f64, 0.0_f64, 0.0_f64);
    for &v in values {
        count += 1.0;
        let old_mean = mean;
        mean += (v - old_mean) / count;
        m2 += (v - mean) * (v - old_mean);
    }
    if count <= 1.0 { f64::NAN } else { (m2 / (count - 1.0)).sqrt() }
}

/// `Series.rolling(window, min_periods).mean()`, copying pandas' `roll_mean`:
/// a Kahan sum that adds the value entering the window and removes the one
/// leaving it (each with its own compensation), plus pandas' clean-ups for
/// runs of equal values and for sign. NaN values are skipped.
pub(crate) fn rolling_mean(values: &[f64], window: usize, min_periods: usize) -> Vec<f64> {
    let n = values.len();
    let window = window.max(1);
    let mut out = Vec::with_capacity(n);
    let (mut nobs, mut neg_ct) = (0_usize, 0_usize);
    let (mut sum, mut comp_add, mut comp_remove) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut same_run, mut prev) = (0_usize, f64::NAN);

    for i in 0..n {
        let end = i + 1;
        let start = end.saturating_sub(window);
        let prev_end = i; // end of window i - 1
        let prev_start = i.saturating_sub(window); // start of window i - 1
        if i == 0 || start >= prev_end {
            // Fresh window (always the case for window 1).
            sum = 0.0;
            comp_add = 0.0;
            comp_remove = 0.0;
            nobs = 0;
            neg_ct = 0;
            prev = values[start];
            same_run = 0;
            for &v in &values[start..end] {
                add_value(v, &mut nobs, &mut sum, &mut neg_ct, &mut comp_add, &mut same_run, &mut prev);
            }
        } else {
            for &v in &values[prev_start..start] {
                if !v.is_nan() {
                    nobs -= 1;
                    let y = -v - comp_remove;
                    let t = sum + y;
                    comp_remove = t - sum - y;
                    sum = t;
                    if v.is_sign_negative() {
                        neg_ct -= 1;
                    }
                }
            }
            for &v in &values[prev_end..end] {
                add_value(v, &mut nobs, &mut sum, &mut neg_ct, &mut comp_add, &mut same_run, &mut prev);
            }
        }
        out.push(if nobs >= min_periods && nobs > 0 {
            let result = sum / nobs as f64;
            if same_run >= nobs {
                prev
            } else if (neg_ct == 0 && result < 0.0) || (neg_ct == nobs && result > 0.0) {
                0.0
            } else {
                result
            }
        } else {
            f64::NAN
        });
    }
    out
}

/// pandas' `add_mean`: one Kahan step, plus the bookkeeping `rolling_mean` needs.
fn add_value(
    v: f64,
    nobs: &mut usize,
    sum: &mut f64,
    neg_ct: &mut usize,
    comp: &mut f64,
    same_run: &mut usize,
    prev: &mut f64,
) {
    if v.is_nan() {
        return;
    }
    *nobs += 1;
    let y = v - *comp;
    let t = *sum + y;
    *comp = t - *sum - y;
    *sum = t;
    if v.is_sign_negative() {
        *neg_ct += 1;
    }
    if v == *prev {
        *same_run += 1;
    } else {
        *same_run = 1;
    }
    *prev = v;
}

/// Python's built-in `round(x, digits)`: the decimal nearest to the exact
/// binary value, ties to even, read back as a float.
///
/// Rust's `{:.N}` formatting rounds the exact value the same way, so printing
/// and parsing back gives Python's answer, including for awkward cases such as
/// `round(2.675, 2) == 2.67`.
pub(crate) fn py_round(x: f64, digits: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.digits$}").parse().expect("a formatted float parses")
}

/// NumPy's `round` (used by `DataFrame.round`): multiply by 10^digits, round
/// half to even, divide. Not the same as [`py_round`]: the multiplication can
/// itself round, so the two occasionally disagree in the last digit.
pub(crate) fn np_round(x: f64, digits: i32) -> f64 {
    let factor = 10f64.powi(digits);
    (x * factor).round_ties_even() / factor
}

/// The slope of the least-squares line through `(x, y)`, as
/// `numpy.polyfit(x, y, 1)[0]`.
///
/// NumPy solves this with LAPACK's SVD, whose exact operation order can't be
/// copied by hand, so the last bit or two may differ. Python rounds the slope
/// to 4 decimals before using it, which hides that difference.
pub(crate) fn polyfit_slope(x: &[f64], y: &[f64]) -> f64 {
    let x_mean = mean(x);
    let y_mean = mean(y);
    let mut sxy = 0.0;
    let mut sxx = 0.0;
    for (&xi, &yi) in x.iter().zip(y) {
        sxy += (xi - x_mean) * (yi - y_mean);
        sxx += (xi - x_mean) * (xi - x_mean);
    }
    sxy / sxx
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_matches_python_and_numpy() {
        assert_eq!(py_round(2.675, 2), 2.67); // 2.675 is really 2.67499999...
        assert_eq!(py_round(0.125, 2), 0.12); // exact tie: to even
        assert_eq!(py_round(f64::INFINITY, 3), f64::INFINITY);
        assert_eq!(np_round(0.0625, 3), 0.062);
        assert_eq!(np_round(1.0005, 3), 1.0); // 1000.4999999999999 after the multiply
    }

    #[test]
    fn rolling_mean_with_min_periods() {
        let got = rolling_mean(&[1.0, 2.0, 3.0, 4.0], 3, 3);
        assert!(got[0].is_nan() && got[1].is_nan());
        assert_eq!(&got[2..], &[2.0, 3.0]);
        assert_eq!(rolling_mean(&[1.0, 2.0, 3.0], 5, 1), vec![1.0, 1.5, 2.0]);
    }

    #[test]
    fn median_and_std() {
        assert_eq!(median(&[3.0, f64::NAN, 1.0, 2.0, 10.0]), 2.5);
        assert!(median(&[f64::NAN]).is_nan());
        assert!((welford_std(&[1.0, 2.0, 3.0, 4.0]) - 1.290_994_448_735_805_6).abs() < 1e-15);
        assert!(welford_std(&[1.0]).is_nan());
    }
}
