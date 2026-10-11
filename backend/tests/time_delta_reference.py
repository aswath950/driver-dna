"""FastF1's Lap Time Delta for the regression pair in the recorded OpenF1
snapshot, and the criteria the regression tests hold our gap to.

The pair is 2026 Australian GP qualifying, RUS (63) lap 21 (1:18.518) vs NOR (1)
lap 25 (1:19.475). For it the chart showed NOR +1.76 s behind near Turn 13,
where FastF1 peaks at +1.084 s at 86.5% of the lap.

``FASTF1_GAP`` is NOR's gap to RUS from ``fastf1.utils.delta_time`` (fastf1
3.8.3, from the local cache in ``data/``), at every 1% of the lap::

    q = fastf1.get_session(2026, "Australian", "Q"); q.load()
    rus = q.laps.pick_drivers("63").pick_laps(21).iloc[0]
    nor = q.laps.pick_drivers("1").pick_laps(25).iloc[0]
    delta, ref, _ = fastf1.utils.delta_time(rus, nor)
    frac = ref["Distance"] / ref["Distance"].iloc[-1]
    np.interp(np.linspace(0, 1, 101), frac, delta).round(3)

The lap alignment before the fix fails these criteria: its peak was +1.756 s
and it strayed up to 0.90 s from FastF1, with 59 of the 101 points more than
0.1 s off.
"""

from __future__ import annotations

import numpy as np

SESSION_KEY = 11230
RUS = 63
NOR = 1
# Albert Park's S1/S2 lines as fractions of the lap, as in data/circuits.json.
SECTOR_FRACTIONS = (0.3295, 0.5969)

FASTF1_PEAK_S = 1.084
FASTF1_PEAK_FRACTION = 0.865
FASTF1_FINAL_S = 0.957  # 1:19.475 - 1:18.518

FASTF1_FRACTIONS = np.linspace(0.0, 1.0, 101)
FASTF1_GAP = np.array([
    0.000, -0.009, -0.027, -0.044, -0.047, -0.030, -0.106, -0.131, -0.083, -0.038,
    -0.045, -0.025, -0.006, 0.018, 0.037, 0.055, 0.073, 0.083, 0.082, 0.038,
    0.013, 0.007, 0.046, 0.104, 0.179, 0.217, 0.226, 0.239, 0.243, 0.240,
    0.238, 0.236, 0.230, 0.232, 0.263, 0.299, 0.322, 0.338, 0.350, 0.361,
    0.356, 0.357, 0.364, 0.363, 0.367, 0.371, 0.377, 0.382, 0.390, 0.396,
    0.404, 0.413, 0.422, 0.432, 0.443, 0.452, 0.463, 0.485, 0.517, 0.551,
    0.574, 0.598, 0.620, 0.646, 0.646, 0.656, 0.680, 0.687, 0.701, 0.723,
    0.752, 0.780, 0.806, 0.833, 0.860, 0.887, 0.922, 0.962, 1.013, 0.978,
    0.907, 0.947, 1.005, 1.030, 1.048, 1.070, 1.078, 1.076, 1.075, 0.961,
    0.946, 0.975, 0.998, 1.004, 0.993, 0.988, 0.973, 0.972, 0.968, 0.961,
    0.957,
])

PEAK_TOLERANCE_S = 0.1
PEAK_FRACTION_TOLERANCE = 0.03  # ~160 m at Albert Park
MAX_DEVIATION_S = 0.3
# Through the Turn 3 braking zone FastF1 itself is off: its right-Riemann
# distance drops ~10 m of RUS's lap there (~2 m of NOR's), so its gap dips by
# up to ~0.2 s. Everywhere else the gap must stay this close to FastF1's.
TURN_3 = (0.18, 0.25)
MAX_DEVIATION_OUTSIDE_TURN_3_S = 0.1


def assert_matches_fastf1(gap: np.ndarray) -> None:
    """Hold NOR's gap to RUS (seconds, on an evenly spaced lap-fraction grid
    from the start line to the finish line) to FastF1's."""
    gap = np.asarray(gap, dtype=float)
    grid = np.linspace(0.0, 1.0, len(gap))
    peak = int(np.argmax(gap))
    assert abs(gap[peak] - FASTF1_PEAK_S) <= PEAK_TOLERANCE_S, (
        f"peak gap {gap[peak]:+.3f} s, FastF1 {FASTF1_PEAK_S:+.3f} s"
    )
    assert abs(grid[peak] - FASTF1_PEAK_FRACTION) <= PEAK_FRACTION_TOLERANCE, (
        f"peak at {grid[peak]:.1%} of the lap, FastF1 at {FASTF1_PEAK_FRACTION:.1%}"
    )
    assert abs(gap[-1] - FASTF1_FINAL_S) <= 1e-6, f"final gap {gap[-1]:+.4f} s"

    fractions = FASTF1_FRACTIONS
    deviation = np.abs(np.interp(fractions, grid, gap) - FASTF1_GAP)
    worst = int(np.argmax(deviation))
    assert deviation[worst] <= MAX_DEVIATION_S, (
        f"gap spike: {deviation[worst]:.3f} s off FastF1 at {fractions[worst]:.0%} of the lap"
    )
    outside = (fractions < TURN_3[0]) | (fractions > TURN_3[1])
    off = outside & (deviation > MAX_DEVIATION_OUTSIDE_TURN_3_S)
    assert not off.any(), (
        "gap more than 0.1 s off FastF1 at "
        + ", ".join(f"{f:.0%} ({d:.3f} s)" for f, d in zip(fractions[off], deviation[off]))
    )
