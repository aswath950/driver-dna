"""Rule-based "story moments" for the ghost-lap replay (pure NumPy, no I/O).

Two laps share a lap-fraction grid ``f_i = i / (N - 1)`` and a time-gap curve
``gap = t_b - t_a`` (positive: A ahead). The detector picks up to four moments
where the lap was won or lost and writes a templated headline for each. The
output is deterministic; no LLM is involved.

Algorithm:

1. Corners (``0 <= distance_m <= L``, sorted) are grouped when consecutive
   corners are less than 260 m apart. Each group becomes a *zone*, padded 170 m
   before its first and 110 m after its last corner, with ``change`` = the gap
   change across the zone.
2. **Opening**: the gap at the first corner, if ``|gap|`` there exceeds
   0.05 s, spanning the line to that corner ("X leads by v into Turn N"). No
   corners, no opening. If the first zone straddles the first corner, it is
   clipped to start at the opening's end so it measures only what happens after
   Turn 1 and cannot overlap the opening.
3. **Ranked zones**: ``|change| >= 0.03`` s, largest first (stable). Up to two
   non-overlapping zones become ``gain`` moments.
4. **Comeback**: the lap's largest ``|gap|`` is followed by a loss of at least
   0.05 s by the line, with the peak before 97% of the lap and the span from
   the peak to the line free of other moments.
5. **Fill**: remaining non-overlapping ranked zones become ``gain`` moments
   until ``max_moments`` is reached.
6. Moments are sorted by start fraction and truncated to ``max_moments``.

Label modes: ``corner_labels="turns"`` (default) names corners by their
official number ("Turn 4", "Turns 4-6"). ``"distance"`` is for circuits with
only speed-detected corners, which have no official numbers: zones and
comebacks are named by lap distance in km ("Corner at 1.2 km", "1.2 km to the
line") and the opening reads "Line to the first corner". Nothing says "Turn".

Moments overlap when ``f0 < other.end and other.start < f1``; touching at an
endpoint does not count.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

_GROUP_DISTANCE_M = 260.0
_ZONE_LEAD_M = 170.0
_ZONE_TRAIL_M = 110.0
_MIN_ZONE_CHANGE_S = 0.03
_OPENING_MIN_GAP_S = 0.05
_COMEBACK_MIN_SWING_S = 0.05
_COMEBACK_MAX_PEAK = 0.97
_MAX_GAINS = 2
_EN_DASH = "–"


def detect_moments(
    *,
    t_a: Sequence[float],
    t_b: Sequence[float],
    speed_a: Sequence[float],
    speed_b: Sequence[float],
    corners: Sequence[dict[str, Any]],
    lap_length_m: float,
    name_a: str,
    name_b: str,
    max_moments: int = 4,
    corner_labels: Literal["turns", "distance"] = "turns",
) -> list[dict[str, Any]]:
    """Return up to ``max_moments`` GhostMoment dicts in chronological order."""
    ta = np.asarray(t_a, dtype=float)
    tb = np.asarray(t_b, dtype=float)
    spa = np.asarray(speed_a, dtype=float)
    spb = np.asarray(speed_b, dtype=float)
    n = len(ta)
    if (
        n < 2
        or len(tb) != n
        or len(spa) != n
        or len(spb) != n
        or not lap_length_m
        or not lap_length_m > 0
        or not np.all(np.isfinite(ta))
        or not np.all(np.isfinite(tb))
    ):
        return []
    length = float(lap_length_m)
    gap = tb - ta
    grid = np.arange(n) / (n - 1)

    def interp(arr: np.ndarray, f: float) -> float:
        return float(np.interp(f, grid, arr))

    names = {"a": name_a, "b": name_b}

    # -- Corners and zones ------------------------------------------------
    cs = sorted(
        (
            {
                "label": f"{c['number']}{c.get('letter') or ''}",
                "m": float(c["distance_m"]),
            }
            for c in corners
            if 0 <= float(c["distance_m"]) <= length
        ),
        key=lambda c: c["m"],
    )

    def span_label(labels: list[str]) -> str:
        if len(labels) == 1:
            return f"Turn {labels[0]}"
        return f"Turns {labels[0]}{_EN_DASH}{labels[-1]}"

    by_distance = corner_labels == "distance"

    def km_span(grp: list[dict[str, Any]]) -> tuple[str, bool]:
        first = f"{grp[0]['m'] / 1000:.1f}"
        last = f"{grp[-1]['m'] / 1000:.1f}"
        if first == last:
            return first, False
        return f"{first}{_EN_DASH}{last}", True

    groups: list[list[dict[str, Any]]] = []
    for c in cs:
        if groups and c["m"] - groups[-1][-1]["m"] < _GROUP_DISTANCE_M:
            groups[-1].append(c)
        else:
            groups.append([c])

    zones = []
    for grp in groups:
        f0 = max(0.0, (grp[0]["m"] - _ZONE_LEAD_M) / length)
        f1 = min(1.0, (grp[-1]["m"] + _ZONE_TRAIL_M) / length)
        # "label" titles the moment; "phrase" goes inside its headline.
        if by_distance:
            span, several = km_span(grp)
            noun = "corners" if several else "corner"
            label, phrase = f"{noun.capitalize()} at {span} km", f"the {noun} at {span} km"
        else:
            label = phrase = span_label([c["label"] for c in grp])
        zones.append(
            {
                "f0": f0,
                "f1": f1,
                "label": label,
                "phrase": phrase,
                "change": interp(gap, f1) - interp(gap, f0),
            }
        )

    def corner_label(f0: float, f1: float, fallback: str) -> str:
        labels = [c["label"] for c in cs if f0 <= c["m"] / length <= f1]
        return span_label(labels) if labels else fallback

    def zone_min(arr: np.ndarray, f0: float, f1: float) -> int:
        i0 = int(round(f0 * (n - 1)))
        i1 = int(round(f1 * (n - 1)))
        sl = arr[i0 : i1 + 1]
        if sl.size == 0 or np.all(np.isnan(sl)):
            return 0
        return int(round(float(np.nanmin(sl))))

    def record(
        kind: str,
        title: str,
        headline: str,
        gainer: str,
        swing: float,
        stat_label: str,
        stat_a: int,
        stat_b: int,
        f0: float,
        f1: float,
    ) -> dict[str, Any]:
        return {
            "kind": kind,
            "title": title,
            "headline": headline,
            "gainer": gainer,
            "swing": round(float(swing), 3),
            "stat_label": stat_label,
            "stat_a": int(stat_a),
            "stat_b": int(stat_b),
            "gap_start": round(interp(gap, f0), 3),
            "gap_end": round(interp(gap, f1), 3),
            "start_fraction": round(float(f0), 4),
            "end_fraction": round(float(f1), 4),
            "t_enter": round(min(interp(ta, f0), interp(tb, f0)), 3),
            "t_exit": round(max(interp(ta, f1), interp(tb, f1)), 3),
        }

    chosen: list[dict[str, Any]] = []

    def overlaps(f0: float, f1: float) -> bool:
        return any(f0 < m["end_fraction"] and m["start_fraction"] < f1 for m in chosen)

    # -- Opening ----------------------------------------------------------
    f_open = min(1.0, cs[0]["m"] / length) if cs else 0.0
    if f_open > 0:
        v = interp(gap, f_open)
        if abs(v) > _OPENING_MIN_GAP_S:
            leader = "b" if v < 0 else "a"
            label = cs[0]["label"]
            if by_distance:
                open_title = "Line to the first corner"
                open_headline = f"{names[leader]} leads by {abs(v):.2f}s into the first corner"
            else:
                open_title = f"Line to Turn {label}"
                open_headline = f"{names[leader]} leads by {abs(v):.2f}s into Turn {label}"
            chosen.append(
                record(
                    "opening",
                    open_title,
                    open_headline,
                    leader,
                    abs(v),
                    "Speed at the line",
                    int(round(float(spa[0]))),
                    int(round(float(spb[0]))),
                    0.0,
                    f_open,
                )
            )
            # Clip a first zone that straddles Turn 1 so it measures only what
            # happens after it. Use the opening's stored (rounded) end fraction
            # so the overlap test sees touching, not a 1e-5 overlap.
            z0 = zones[0]
            if z0["f0"] < f_open < z0["f1"]:
                z0["f0"] = chosen[-1]["end_fraction"]
                z0["change"] = interp(gap, z0["f1"]) - interp(gap, z0["f0"])

    # -- Ranked zones and gains ------------------------------------------
    ranked = sorted(
        (z for z in zones if abs(z["change"]) >= _MIN_ZONE_CHANGE_S),
        key=lambda z: -abs(z["change"]),
    )

    def gain_record(z: dict[str, Any]) -> dict[str, Any]:
        gainer = "a" if z["change"] > 0 else "b"
        return record(
            "gain",
            z["label"],
            f"{names[gainer]} gains {abs(z['change']):.2f}s through {z['phrase']}",
            gainer,
            abs(z["change"]),
            "Minimum speed",
            zone_min(spa, z["f0"], z["f1"]),
            zone_min(spb, z["f0"], z["f1"]),
            z["f0"],
            z["f1"],
        )

    taken = 0
    for z in ranked:
        if taken >= _MAX_GAINS:
            break
        if overlaps(z["f0"], z["f1"]):
            continue
        chosen.append(gain_record(z))
        taken += 1

    # -- Comeback ---------------------------------------------------------
    jm = int(np.argmax(np.abs(gap)))
    f_peak = jm / (n - 1)
    swing = abs(float(gap[-1])) - abs(float(gap[jm]))
    if (
        f_peak < _COMEBACK_MAX_PEAK
        and swing < -_COMEBACK_MIN_SWING_S
        and not overlaps(f_peak, 1.0)
    ):
        trailer = "b" if gap[jm] > 0 else "a"
        if by_distance:
            lbl = f"{f_peak * length / 1000:.1f} km"
        else:
            lbl = corner_label(f_peak, 1.0, "the final sector")
        chosen.append(
            record(
                "comeback",
                f"{lbl} to the line",
                f"{names[trailer]} claws back {abs(swing):.2f}s from {lbl} to the line",
                trailer,
                abs(swing),
                "Minimum speed",
                zone_min(spa, f_peak, 1.0),
                zone_min(spb, f_peak, 1.0),
                f_peak,
                1.0,
            )
        )

    # -- Fill -------------------------------------------------------------
    for z in ranked:
        if len(chosen) >= max_moments:
            break
        if overlaps(z["f0"], z["f1"]):
            continue
        chosen.append(gain_record(z))

    chosen.sort(key=lambda m: m["start_fraction"])
    return chosen[:max_moments]
