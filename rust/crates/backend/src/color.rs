//! Driver colours for the comparison charts, as in the Python backend's
//! `compare_service.py`: the team colour, a fallback palette, and a
//! complementary hue for driver B when both drivers share a team colour.
//!
//! The hue maths is a line-for-line port of Python's `colorsys`, so the hex
//! codes come out identical.

/// Colours for drivers whose team has none, picked by `driver_id % 6`.
pub const FALLBACK_PALETTE: [&str; 6] = ["#E10600", "#1E40AF", "#06B6D4", "#FBBF24", "#10B981", "#F472B6"];

/// A colour that is not `#RGB` or `#RRGGBB` hex.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BadColor(pub String);

impl std::fmt::Display for BadColor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "not a hex colour: {:?}", self.0)
    }
}

impl std::error::Error for BadColor {}

/// The team colour, or the fallback palette entry for `driver_id`.
#[must_use]
pub fn driver_color(team_color: Option<&str>, driver_id: i64) -> String {
    match team_color {
        Some(c) if !c.is_empty() => c.to_owned(),
        // Python's `%` is never negative for a positive divisor, like `rem_euclid`.
        _ => FALLBACK_PALETTE[usize::try_from(driver_id.rem_euclid(6)).unwrap_or(0)].to_owned(),
    }
}

/// When both drivers share a colour, driver B gets the complementary hue.
///
/// # Errors
///
/// [`BadColor`] when the shared colour isn't hex.
pub fn differentiate(color_a: String, color_b: String) -> Result<(String, String), BadColor> {
    if color_a.to_lowercase() == color_b.to_lowercase() {
        let complement = complementary(&color_b)?;
        Ok((color_a, complement))
    } else {
        Ok((color_a, color_b))
    }
}

/// The opposite hue, made at least 60% light and 70% saturated so it reads on
/// the app's dark background.
///
/// # Errors
///
/// [`BadColor`] when `hex` isn't `#RGB` or `#RRGGBB`.
#[allow(clippy::many_single_char_names)] // r, g, b, h, l, s as in colorsys
pub fn complementary(hex: &str) -> Result<String, BadColor> {
    let [r, g, b] = parse_hex(hex).ok_or_else(|| BadColor(hex.to_owned()))?;
    let (h, l, s) = rgb_to_hls(f64::from(r) / 255.0, f64::from(g) / 255.0, f64::from(b) / 255.0);
    let (r2, g2, b2) = hls_to_rgb(py_mod1(h + 0.5), l.max(0.60), s.max(0.70));
    // Python's `int()` truncates toward zero, as `as u8` does; every value
    // here is between 0 and 1, so nothing is lost.
    #[allow(clippy::cast_sign_loss)]
    let byte = |v: f64| (v * 255.0) as u8;
    Ok(format!("#{:02x}{:02x}{:02x}", byte(r2), byte(g2), byte(b2)))
}

fn parse_hex(hex: &str) -> Option<[u8; 3]> {
    let digits = hex.trim_start_matches('#');
    let full: String = match digits.len() {
        3 => digits.chars().flat_map(|c| [c, c]).collect(),
        6 => digits.to_owned(),
        _ => return None,
    };
    let byte = |i: usize| u8::from_str_radix(full.get(i..i + 2)?, 16).ok();
    Some([byte(0)?, byte(2)?, byte(4)?])
}

/// Python's `x % 1.0`: the remainder takes the divisor's sign.
fn py_mod1(x: f64) -> f64 {
    let m = x % 1.0;
    if m != 0.0 && m < 0.0 { m + 1.0 } else { m }
}

/// `colorsys.rgb_to_hls`.
#[allow(clippy::many_single_char_names)]
fn rgb_to_hls(r: f64, g: f64, b: f64) -> (f64, f64, f64) {
    let maxc = r.max(g).max(b);
    let minc = r.min(g).min(b);
    let sumc = maxc + minc;
    let rangec = maxc - minc;
    let l = sumc / 2.0;
    if minc == maxc {
        return (0.0, l, 0.0);
    }
    let s = if l <= 0.5 { rangec / sumc } else { rangec / (2.0 - maxc - minc) };
    let rc = (maxc - r) / rangec;
    let gc = (maxc - g) / rangec;
    let bc = (maxc - b) / rangec;
    let h = if r == maxc {
        bc - gc
    } else if g == maxc {
        2.0 + rc - bc
    } else {
        4.0 + gc - rc
    };
    (py_mod1(h / 6.0), l, s)
}

/// `colorsys.hls_to_rgb`.
#[allow(clippy::many_single_char_names)]
fn hls_to_rgb(h: f64, l: f64, s: f64) -> (f64, f64, f64) {
    if s == 0.0 {
        return (l, l, l);
    }
    let m2 = if l <= 0.5 { l * (1.0 + s) } else { l + s - (l * s) };
    let m1 = 2.0 * l - m2;
    (hue_value(m1, m2, h + 1.0 / 3.0), hue_value(m1, m2, h), hue_value(m1, m2, h - 1.0 / 3.0))
}

/// `colorsys._v`.
fn hue_value(m1: f64, m2: f64, hue: f64) -> f64 {
    let hue = py_mod1(hue);
    if hue < 1.0 / 6.0 {
        m1 + (m2 - m1) * hue * 6.0
    } else if hue < 0.5 {
        m2
    } else if hue < 2.0 / 3.0 {
        m1 + (m2 - m1) * (2.0 / 3.0 - hue) * 6.0
    } else {
        m1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Expected values printed by the Python backend's `_complementary_color`.
    #[test]
    fn complementary_matches_python() {
        assert_eq!(complementary("#E10600").unwrap(), "#32f9ff");
        assert_eq!(complementary("#3671C6").unwrap(), "#e0a551");
        assert_eq!(complementary("#fff").unwrap(), "#ffffff");
        assert_eq!(complementary("#000000").unwrap(), "#51e0e0");
        assert!(complementary("#12").is_err());
    }

    #[test]
    fn only_a_shared_colour_changes() {
        let (a, b) = differentiate("#E10600".into(), "#1E40AF".into()).unwrap();
        assert_eq!((a.as_str(), b.as_str()), ("#E10600", "#1E40AF"));
        let (a, b) = differentiate("#E10600".into(), "#e10600".into()).unwrap();
        assert_eq!((a.as_str(), b.as_str()), ("#E10600", "#32f9ff"));
    }

    #[test]
    fn fallback_palette_by_driver_id() {
        assert_eq!(driver_color(Some("#123456"), 3), "#123456");
        assert_eq!(driver_color(None, 7), "#1E40AF");
        assert_eq!(driver_color(Some(""), 6), "#E10600");
    }
}
