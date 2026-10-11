"""Tests for the pure ghost-lap story-moments detector."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from app.services.ghost_moments import detect_moments

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "ghost" / "aus_2026_q_rus_nor.json"

MOMENT_KEYS = {
    "kind",
    "title",
    "headline",
    "gainer",
    "swing",
    "stat_label",
    "stat_a",
    "stat_b",
    "gap_start",
    "gap_end",
    "start_fraction",
    "end_fraction",
    "t_enter",
    "t_exit",
}

N = 401


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _run_fixture(**overrides) -> list[dict]:
    d = _fixture()
    kwargs = dict(
        t_a=d["t_a"],
        t_b=d["t_b"],
        speed_a=d["speed_a"],
        speed_b=d["speed_b"],
        corners=d["corners"],
        lap_length_m=d["lap_length_m"],
        name_a=d["name_a"],
        name_b=d["name_b"],
    )
    kwargs.update(overrides)
    return detect_moments(**kwargs)


def _synthetic(points, corners=(), *, length=5000.0, **overrides) -> list[dict]:
    """Run on laps where A is a flat 0 s and B's time is the gap curve.

    ``points`` is a list of (fraction, gap) knots, linearly interpolated.
    """
    grid = np.linspace(0, 1, N)
    gap = np.interp(grid, [p[0] for p in points], [p[1] for p in points])
    kwargs = dict(
        t_a=np.zeros(N),
        t_b=gap,
        speed_a=np.full(N, 200.0),
        speed_b=np.full(N, 190.0),
        corners=list(corners),
        lap_length_m=length,
        name_a="Alpha",
        name_b="Beta",
    )
    kwargs.update(overrides)
    return detect_moments(**kwargs)


def _corner(number: int, distance_m: float, letter: str | None = "") -> dict:
    return {"number": number, "letter": letter, "distance_m": distance_m}


def _staircase(distances, increments, length=5000.0):
    """Gap that stays flat except for a rise of ``inc`` across each corner zone."""
    pts = [(0.0, 0.0)]
    cum = 0.0
    for m, inc in zip(distances, increments, strict=True):
        f0 = (m - 170) / length
        f1 = (m + 110) / length
        pts += [(f0, cum), (f1, cum + inc)]
        cum += inc
    pts.append((1.0, cum))
    return pts


# --- Real fixture -----------------------------------------------------------


def test_fixture_matches_expected_headlines():
    moments = _run_fixture()
    got = [{"kind": m["kind"], "gainer": m["gainer"], "headline": m["headline"]} for m in moments]
    assert got == _fixture()["expected"]


def test_fixture_golden_records():
    m = _run_fixture()
    assert len(m) == 4
    expected = [
        ("opening", "Line to Turn 1", "b", 0.14, "Speed at the line", 279, 290,
         0.0, -0.14, 0.0, 0.0676, 0.0, 4.863),
        ("gain", "Turns 3–5", "a", 0.157, "Minimum speed", 103, 104,
         0.082, 0.239, 0.1743, 0.2952, 12.692, 25.119),
        ("gain", "Turns 6–8", "a", 0.138, "Minimum speed", 220, 214,
         0.227, 0.365, 0.3237, 0.4331, 26.902, 35.171),
        ("comeback", "Turns 13–14 to the line", "b", 0.125, "Minimum speed", 94, 97,
         1.082, 0.957, 0.8622, 1.0, 65.642, 79.475),
    ]
    keys = [
        "kind", "title", "gainer", "swing", "stat_label", "stat_a", "stat_b",
        "gap_start", "gap_end", "start_fraction", "end_fraction", "t_enter", "t_exit",
    ]
    for rec, exp in zip(m, expected, strict=True):
        for key, want in zip(keys, exp, strict=True):
            if isinstance(want, float):
                assert rec[key] == pytest.approx(want, abs=1e-9), (rec["kind"], key)
            else:
                assert rec[key] == want, (rec["kind"], key)


def test_fixture_field_invariants():
    moments = _run_fixture()
    for m in moments:
        assert set(m) == MOMENT_KEYS
        assert m["kind"] in {"opening", "gain", "comeback"}
        assert m["gainer"] in {"a", "b"}
        assert m["stat_label"] in {"Speed at the line", "Minimum speed"}
        for k in ("title", "headline", "kind", "gainer", "stat_label"):
            assert type(m[k]) is str
        for k in ("stat_a", "stat_b"):
            assert type(m[k]) is int
        for k in (
            "swing", "gap_start", "gap_end", "start_fraction", "end_fraction",
            "t_enter", "t_exit",
        ):
            assert type(m[k]) is float
        assert m["swing"] >= 0
        assert m["swing"] == round(m["swing"], 3)
        assert m["gap_start"] == round(m["gap_start"], 3)
        assert m["gap_end"] == round(m["gap_end"], 3)
        assert m["t_enter"] == round(m["t_enter"], 3)
        assert m["t_exit"] == round(m["t_exit"], 3)
        assert m["start_fraction"] == round(m["start_fraction"], 4)
        assert m["end_fraction"] == round(m["end_fraction"], 4)
        assert 0 <= m["start_fraction"] < m["end_fraction"] <= 1
        assert m["t_enter"] < m["t_exit"]
    # Chronological and non-overlapping.
    starts = [m["start_fraction"] for m in moments]
    assert starts == sorted(starts)
    for prev, nxt in zip(moments, moments[1:], strict=False):
        assert prev["end_fraction"] <= nxt["start_fraction"]
    # JSON-serialisable (no numpy scalars).
    json.dumps(moments)


def test_fixture_max_moments_respected():
    assert len(_run_fixture(max_moments=2)) == 2
    assert len(_run_fixture(max_moments=1)) == 1
    assert _run_fixture(max_moments=0) == []


# --- Synthetic ----------------------------------------------------------------


def test_identical_laps_give_no_moments():
    t = np.linspace(0, 90, N)
    assert (
        detect_moments(
            t_a=t, t_b=t.copy(), speed_a=np.full(N, 200.0), speed_b=np.full(N, 200.0),
            corners=[_corner(1, 400.0), _corner(2, 2000.0)], lap_length_m=5000.0,
            name_a="A", name_b="B",
        )
        == []
    )


def test_no_corners_gives_only_comeback_with_fallback():
    m = _synthetic([(0, 0), (0.1, 0.2), (0.5, 0.3), (1, 0)])
    assert [x["kind"] for x in m] == ["comeback"]
    comeback = m[0]
    assert comeback["title"] == "the final sector to the line"
    assert comeback["gainer"] == "b"
    assert comeback["headline"] == "Beta claws back 0.30s from the final sector to the line"
    assert comeback["start_fraction"] == 0.5
    assert comeback["end_fraction"] == 1.0


def test_opening_spans_line_to_first_corner():
    m = _synthetic([(0, 0), (0.1, 0.2), (1, 0.2)], corners=[_corner(1, 500.0)])
    assert m[0]["kind"] == "opening"
    opening = m[0]
    assert opening["title"] == "Line to Turn 1"
    assert opening["gainer"] == "a"
    assert opening["headline"] == "Alpha leads by 0.20s into Turn 1"
    assert opening["start_fraction"] == 0.0
    assert opening["end_fraction"] == 0.1
    assert opening["stat_a"] == 200 and opening["stat_b"] == 190


def test_opening_uses_gap_at_turn_1_not_window_maximum():
    # B leads by 0.10 s at Turn 1 (f=0.08); A is far ahead later in the first 15%.
    m = _synthetic(
        [(0, 0), (0.08, -0.10), (0.14, 0.30), (1, 0.30)],
        corners=[_corner(1, 400.0)],
    )
    opening = m[0]
    assert opening["kind"] == "opening"
    assert opening["gainer"] == "b"
    assert opening["headline"] == "Beta leads by 0.10s into Turn 1"
    assert opening["gap_end"] == pytest.approx(-0.10, abs=1e-3)


def test_first_zone_is_clipped_after_turn_1():
    # Turn 1 at f=0.1 (zone 0.066..0.122). B leads by 0.20 s at the corner, then
    # the gap swings to A +0.10 s by the end of the zone.
    m = _synthetic(
        [(0, 0), (0.1, -0.20), (0.122, 0.10), (1, 0.10)],
        corners=[_corner(1, 500.0)],
    )
    assert [x["kind"] for x in m] == ["opening", "gain"]
    opening, gain = m
    assert opening["headline"] == "Beta leads by 0.20s into Turn 1"
    assert gain["title"] == "Turn 1"
    assert gain["gainer"] == "a"
    assert gain["swing"] == pytest.approx(0.30, abs=0.011)
    assert gain["start_fraction"] == opening["end_fraction"]


def test_no_corners_gives_no_opening():
    m = _synthetic([(0, 0), (0.1, 0.5), (1, 0.5)])
    assert m == []


def test_opening_threshold_is_exclusive():
    corner = [_corner(1, 500.0)]
    flat = [(0, 0), (0.1, 0.05), (1, 0.05)]
    assert _synthetic(flat, corners=corner) == []
    above = [(0, 0), (0.1, 0.0501), (1, 0.0501)]
    assert [x["kind"] for x in _synthetic(above, corners=corner)] == ["opening"]
    # A trailing B shows up as a B-led opening.
    below = [(0, 0), (0.1, -0.0501), (1, -0.0501)]
    m = _synthetic(below, corners=corner)
    assert m[0]["gainer"] == "b"
    assert m[0]["headline"].startswith("Beta leads by")


def test_late_peak_gives_no_comeback():
    m = _synthetic([(0, 0), (0.9, 0), (0.98, 0.5), (1, 0)])
    assert m == []


def test_overlapping_comeback_is_skipped():
    # The Turn 1 zone (0.43..0.71 at L=1000) covers the gap peak at f=0.6.
    m = _synthetic(
        [(0, 0), (0.43, 0), (0.6, 0.3), (0.71, 0.25), (1, 0)],
        corners=[_corner(1, 600.0)],
        length=1000.0,
    )
    # The opening (line to Turn 1 at f=0.6) clips the Turn 1 zone to start
    # at 0.6; the comeback from the f=0.6 peak still overlaps that gain.
    assert [x["kind"] for x in m] == ["opening", "gain"]
    assert m[1]["title"] == "Turn 1"
    assert m[1]["gainer"] == "b"
    assert m[1]["start_fraction"] == 0.6
    assert m[1]["end_fraction"] == 0.71


def test_fill_up_to_four_and_max_moments():
    # Turn 1 sits on the flat start of the lap (gap 0), so there is no opening.
    distances = [200.0, 1000.0, 2000.0, 3000.0, 4000.0, 4800.0]
    pts = _staircase(distances, [0.0, 0.10, 0.09, 0.08, 0.07, 0.06])
    corners = [_corner(i + 1, m) for i, m in enumerate(distances)]

    m = _synthetic(pts, corners)
    assert [x["kind"] for x in m] == ["gain"] * 4
    assert [x["title"] for x in m] == ["Turn 2", "Turn 3", "Turn 4", "Turn 5"]
    assert m[0]["headline"] == "Alpha gains 0.10s through Turn 2"
    assert all(x["stat_label"] == "Minimum speed" for x in m)

    assert len(_synthetic(pts, corners, max_moments=3)) == 3
    assert len(_synthetic(pts, corners, max_moments=2)) == 2
    assert len(_synthetic(pts, corners, max_moments=1)) == 1


def test_fill_keeps_zones_non_overlapping_and_chronological():
    distances = [200.0, 1000.0, 2000.0, 3000.0, 4000.0, 4800.0]
    pts = _staircase(distances, [0.0, 0.06, 0.07, 0.08, 0.09, 0.10])
    corners = [_corner(i + 1, m) for i, m in enumerate(distances)]
    m = _synthetic(pts, corners)
    assert len(m) == 4
    starts = [x["start_fraction"] for x in m]
    assert starts == sorted(starts)
    for prev, nxt in zip(m, m[1:], strict=False):
        assert prev["end_fraction"] <= nxt["start_fraction"]
    # The weakest zone (Turn 2, 0.06) is the one that falls off.
    assert [x["title"] for x in m] == ["Turn 3", "Turn 4", "Turn 5", "Turn 6"]


def test_negative_change_credits_b():
    pts = _staircase([200.0, 2000.0], [0.0, -0.2])
    m = _synthetic(pts, [_corner(1, 200.0), _corner(2, 2000.0)])
    assert m[0]["gainer"] == "b"
    assert m[0]["headline"] == "Beta gains 0.20s through Turn 2"


def test_zone_below_minimum_change_is_ignored():
    pts = _staircase([2000.0], [0.029])
    assert _synthetic(pts, [_corner(1, 2000.0)]) == []


def test_en_dash_labels_for_grouped_corners():
    # One corner group spanning three corners: the gap rises across it.
    pts = [(0, 0), ((2000 - 170) / 5000, 0), ((2400 + 110) / 5000, 0.2), (1, 0.2)]
    m = _synthetic(
        pts,
        [_corner(1, 200.0), _corner(4, 2000.0), _corner(5, 2200.0), _corner(6, 2400.0)],
    )
    assert len(m) == 1
    assert m[0]["title"] == "Turns 4–6"
    assert "–" in m[0]["headline"]
    assert m[0]["headline"] == "Alpha gains 0.20s through Turns 4–6"


def test_corners_further_apart_than_threshold_are_separate_zones():
    # 2000 -> 2259 groups together, 2260 starts a new group.
    near = _synthetic(
        [(0, 0), (0.3, 0), (0.6, 0.3), (1, 0.3)],
        [_corner(1, 2000.0), _corner(2, 2259.0)],
    )
    far = _synthetic(
        [(0, 0), (0.3, 0), (0.6, 0.3), (1, 0.3)],
        [_corner(1, 2000.0), _corner(2, 2260.0)],
    )
    near_gains = [x for x in near if x["kind"] == "gain"]
    far_gains = [x for x in far if x["kind"] == "gain"]
    assert [x["title"] for x in near_gains] == ["Turns 1–2"]
    assert {x["title"] for x in far_gains} <= {"Turn 1", "Turn 2"}
    assert all("–" not in x["title"] for x in far_gains)


def test_lettered_corners():
    pts = [(0, 0), ((2000 - 170) / 5000, 0), ((2000 + 110) / 5000, 0.2), (1, 0.2)]
    single = _synthetic(pts, [_corner(8, 200.0), _corner(9, 2000.0, "a")])
    assert single[0]["title"] == "Turn 9a"
    assert single[0]["headline"] == "Alpha gains 0.20s through Turn 9a"

    pts2 = [(0, 0), ((2000 - 170) / 5000, 0), ((2100 + 110) / 5000, 0.2), (1, 0.2)]
    grouped = _synthetic(
        pts2, [_corner(8, 200.0), _corner(9, 2000.0, "a"), _corner(10, 2100.0, None)]
    )
    assert grouped[0]["title"] == "Turns 9a–10"


def test_corners_outside_the_lap_are_dropped():
    pts = [(0, 0), (0.5, 0.2), (1, 0.2)]
    m = _synthetic(pts, [_corner(1, -10.0), _corner(2, 6000.0)])
    assert all(x["kind"] != "gain" for x in m)


def test_non_finite_time_gives_no_moments():
    base = dict(
        speed_a=np.full(N, 200.0), speed_b=np.full(N, 190.0),
        corners=[_corner(1, 400.0)], lap_length_m=5000.0, name_a="A", name_b="B",
    )
    t = np.linspace(0, 90, N)
    bad = t.copy()
    bad[10] = np.nan
    assert detect_moments(t_a=t, t_b=bad, **base) == []
    bad[10] = np.inf
    assert detect_moments(t_a=bad, t_b=t + 1, **base) == []


def test_degenerate_inputs_give_no_moments():
    t = np.array([0.0])
    assert (
        detect_moments(
            t_a=t, t_b=t, speed_a=t, speed_b=t, corners=[], lap_length_m=5000.0,
            name_a="A", name_b="B",
        )
        == []
    )
    base = dict(
        t_a=np.zeros(N), t_b=np.linspace(0, 1, N),
        speed_a=np.full(N, 200.0), speed_b=np.full(N, 200.0),
        corners=[], name_a="A", name_b="B",
    )
    assert detect_moments(lap_length_m=0.0, **base) == []
    assert detect_moments(lap_length_m=-5.0, **base) == []


# --- Distance labels (speed-detected corners) --------------------------------


def _dist(points, corners, **overrides) -> list[dict]:
    return _synthetic(points, corners=corners, corner_labels="distance", **overrides)


def test_distance_opening_names_the_first_corner_without_a_number():
    m = _dist([(0, 0), (0.1, 0.2), (1, 0.2)], [_corner(1, 500.0)])
    opening = m[0]
    assert opening["kind"] == "opening"
    assert opening["title"] == "Line to the first corner"
    assert opening["headline"] == "Alpha leads by 0.20s into the first corner"
    assert opening["end_fraction"] == 0.1


def test_distance_single_corner_gain():
    # Corner 1 (300 m) sees no change, so there is no opening; corner 2 gains 0.2 s.
    m = _dist(_staircase([300.0, 2500.0], [0.0, 0.2]), [_corner(1, 300.0), _corner(2, 2500.0)])
    assert [x["kind"] for x in m] == ["gain"]
    assert m[0]["title"] == "Corner at 2.5 km"
    assert m[0]["headline"] == "Alpha gains 0.20s through the corner at 2.5 km"
    assert m[0]["gainer"] == "a"


def test_distance_span_gain_uses_en_dash_range():
    pts = [(0, 0), (0.366, 0), (0.454, 0.3), (1, 0.3)]
    m = _dist(pts, [_corner(1, 300.0), _corner(2, 2000.0), _corner(3, 2160.0)])
    gain = [x for x in m if x["kind"] == "gain"]
    assert len(gain) == 1
    assert gain[0]["title"] == "Corners at 2.0\u20132.2 km"
    assert gain[0]["headline"] == "Alpha gains 0.30s through the corners at 2.0\u20132.2 km"


def test_distance_span_collapses_when_both_ends_round_to_the_same_km():
    pts = [(0, 0), (0.366, 0), (0.43, 0.3), (1, 0.3)]
    m = _dist(pts, [_corner(1, 300.0), _corner(2, 2000.0), _corner(3, 2040.0)])
    gain = [x for x in m if x["kind"] == "gain"]
    assert len(gain) == 1
    assert gain[0]["title"] == "Corner at 2.0 km"
    assert gain[0]["headline"] == "Alpha gains 0.30s through the corner at 2.0 km"


def test_distance_comeback_uses_peak_distance():
    m = _dist([(0, 0), (0.5, 0.3), (1, 0.0)], [])
    assert [x["kind"] for x in m] == ["comeback"]
    assert m[0]["title"] == "2.5 km to the line"
    assert m[0]["headline"] == "Beta claws back 0.30s from 2.5 km to the line"
    assert m[0]["gainer"] == "b"


def test_distance_mode_never_writes_turn():
    pts = [(0, 0), (0.1, 0.2), (0.366, 0.2), (0.454, 0.4), (0.8, 0.5), (1, 0.1)]
    m = _dist(pts, [_corner(1, 500.0), _corner(2, 2000.0), _corner(3, 2160.0)])
    assert m
    for x in m:
        assert "Turn" not in x["title"] and "Turn" not in x["headline"]


def test_turns_mode_is_the_default():
    pts = [(0, 0), (0.1, 0.2), (1, 0.2)]
    assert _synthetic(pts, corners=[_corner(1, 500.0)]) == _synthetic(
        pts, corners=[_corner(1, 500.0)], corner_labels="turns"
    )
