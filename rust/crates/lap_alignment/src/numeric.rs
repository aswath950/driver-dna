//! The few NumPy routines the port needs, written to give the same bits.
//!
//! These are `pub(crate)`: visible everywhere inside this crate, but not part
//! of its public API.

use std::cmp::Ordering;

/// One-dimensional linear interpolation, matching `numpy.interp(x, xp, fp)`.
///
/// `xp` must be non-decreasing. Outside it the end values are held. When `xp`
/// repeats a value, NumPy uses the *last* of the repeats, and so does this.
/// The NaN fallbacks copy NumPy's C code, so a NaN in `fp` spreads exactly as
/// it does in Python.
///
/// # Panics
///
/// When `xp` is empty or `xp` and `fp` differ in length (NumPy raises then).
pub(crate) fn interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    assert_eq!(xp.len(), fp.len(), "interp: xp and fp must be the same length");
    // `split_last` hands back the last element and the rest in one go, or
    // `None` for an empty slice; `expect` turns that `None` into a panic.
    let (&x_last, _) = xp.split_last().expect("interp: xp must not be empty");
    let last = xp.len() - 1;

    if x.is_nan() {
        return f64::NAN; // never happens in this crate; kept explicit anyway
    }
    if x < xp[0] {
        return fp[0];
    }
    if x > x_last {
        return fp[last];
    }
    // Index of the last xp value <= x. `partition_point` is a binary search for
    // the first element where the predicate turns false.
    let j = xp.partition_point(|&v| v <= x) - 1;
    if j == last || xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let mut y = slope * (x - xp[j]) + fp[j];
    if y.is_nan() {
        // NumPy retries from the right-hand point (helps with infinities).
        y = slope * (x - xp[j + 1]) + fp[j + 1];
        if y.is_nan() && fp[j] == fp[j + 1] {
            y = fp[j];
        }
    }
    y
}

/// `numpy.linspace(0.0, 1.0, n)`: `n` evenly spaced points, ending exactly on 1.
pub(crate) fn linspace_unit(n: usize) -> Vec<f64> {
    match n {
        0 => Vec::new(),
        1 => vec![0.0],
        _ => {
            let step = 1.0 / (n - 1) as f64;
            let mut grid: Vec<f64> = (0..n).map(|i| i as f64 * step).collect();
            grid[n - 1] = 1.0;
            grid
        }
    }
}

/// Compares two floats that are known not to be NaN.
///
/// `f64` only implements `PartialOrd` (NaN is unordered), so sorting floats
/// needs a comparator. Every caller has already filtered NaN out, which makes
/// the `expect` unreachable. Unlike `f64::total_cmp`, this treats -0.0 and 0.0
/// as equal, like NumPy does, so a stable sort keeps their original order.
pub(crate) fn cmp_finite(a: f64, b: f64) -> Ordering {
    a.partial_cmp(&b).expect("compared a NaN")
}

/// The sorted distinct values of `values` and, for each, the index of its
/// first occurrence: `numpy.unique(values, return_index=True)`.
///
/// `values` must not contain NaN.
pub(crate) fn unique_first(values: &[f64]) -> (Vec<f64>, Vec<usize>) {
    let mut order: Vec<usize> = (0..values.len()).collect();
    // `sort_by` is a stable sort, so equal values keep their original order
    // and the first index of each run is the first occurrence.
    order.sort_by(|&a, &b| cmp_finite(values[a], values[b]));
    order.dedup_by(|later, earlier| values[*later] == values[*earlier]);
    let uniques = order.iter().map(|&i| values[i]).collect();
    (uniques, order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interp_holds_ends_and_uses_last_repeat() {
        let xp = [0.0, 1.0, 1.0, 2.0];
        let fp = [0.0, 10.0, 20.0, 30.0];
        assert_eq!(interp(-1.0, &xp, &fp), 0.0);
        assert_eq!(interp(3.0, &xp, &fp), 30.0);
        assert_eq!(interp(1.0, &xp, &fp), 20.0);
        assert_eq!(interp(0.5, &xp, &fp), 5.0);
        assert_eq!(interp(1.5, &xp, &fp), 25.0);
        assert_eq!(interp(2.0, &xp, &fp), 30.0);
    }

    #[test]
    fn interp_spreads_nan_like_numpy() {
        let xp = [0.0, 1.0, 2.0];
        let fp = [0.0, f64::NAN, 2.0];
        assert_eq!(interp(0.0, &xp, &fp), 0.0);
        assert!(interp(0.5, &xp, &fp).is_nan());
        assert!(interp(1.5, &xp, &fp).is_nan());
        assert_eq!(interp(2.0, &xp, &fp), 2.0);
    }

    #[test]
    fn linspace_ends_on_one() {
        assert_eq!(linspace_unit(0), Vec::<f64>::new());
        assert_eq!(linspace_unit(1), vec![0.0]);
        assert_eq!(linspace_unit(3), vec![0.0, 0.5, 1.0]);
        assert_eq!(linspace_unit(7).last(), Some(&1.0));
    }

    #[test]
    fn unique_first_keeps_first_index() {
        let (vals, idx) = unique_first(&[0.5, 0.1, 0.5, 0.1, 0.9]);
        assert_eq!(vals, vec![0.1, 0.5, 0.9]);
        assert_eq!(idx, vec![1, 0, 4]);
    }
}
