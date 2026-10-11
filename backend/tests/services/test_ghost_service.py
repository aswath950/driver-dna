"""Unit tests for the pure helpers in ``ghost_service``."""

from __future__ import annotations

import numpy as np
import pytest

from app.services.ghost_service import (
    _clean_time,
    _fill_nearest,
    _title_name,
    build_track_geometry,
    detected_corners,
    mini_sectors,
    outline_length_m,
)


def _circle(n: int = 200, r: float = 100.0, cx: float = 50.0, cy: float = -20.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return cx + r * np.cos(a), cy + r * np.sin(a)


def _geom(**kw):
    x, y = _circle()
    args = dict(
        corners=[], lap_length_m=1000.0, sector_fractions=[0.3, 0.7],
    )
    args.update(kw)
    return build_track_geometry(x, y, **args)


def test_geometry_closure_and_normalisation() -> None:
    g = _geom()
    assert len(g["x"]) == len(g["y"]) == 1000
    assert g["x"][0] == g["x"][-1]
    assert g["y"][0] == g["y"][-1]
    assert min(g["x"]) == 0 and min(g["y"]) == 0
    assert max(g["width"], g["height"]) == 1000
    assert max(g["x"]) == pytest.approx(g["width"], abs=0.1)
    assert max(g["y"]) == pytest.approx(g["height"], abs=0.1)


def test_geometry_already_closed_outline_is_not_double_closed() -> None:
    x, y = _circle()
    x = np.append(x, x[0])
    y = np.append(y, y[0])
    g = build_track_geometry(
        x, y, corners=[], lap_length_m=None, sector_fractions=[0.3, 0.7]
    )
    assert g["x"][0] == g["x"][-1]
    assert g["corners"] == []


def test_geometry_start_point_is_outline_start() -> None:
    # An asymmetric open outline: the start of the resampled track must be the
    # (transformed) first outline point, i.e. the sector-1 mark at the line.
    x = np.array([0.0, 100.0, 100.0, 0.0, 0.0])
    y = np.array([0.0, 0.0, 40.0, 40.0, 10.0])
    g = build_track_geometry(
        x, y, corners=[], lap_length_m=None, sector_fractions=[0.3, 0.7]
    )
    s1 = g["sectors"][0]
    assert (s1["x"], s1["y"]) == (g["x"][0], g["y"][0])
    assert s1["label"] == "S1" and s1["fraction"] == 0


def test_geometry_flips_y_for_svg(monkeypatch: pytest.MonkeyPatch) -> None:
    # Neutralise the PCA rotation so the y flip is observable: the start of the
    # outline (lowest y in data space) must end up with the largest SVG y.
    from app.services import telemetry_compute as tc

    monkeypatch.setattr(tc, "_rotate_circuit_to_fit", lambda x, y, target_aspect: (x, y))
    x = np.array([0.0, 190.0, 190.0, 0.0])
    y = np.array([0.0, 0.0, 100.0, 100.0])
    g = build_track_geometry(
        x, y, corners=[], lap_length_m=None, sector_fractions=[0.3, 0.7]
    )
    assert g["width"] == 1000 and g["height"] == pytest.approx(526.3, abs=0.1)
    assert g["y"][0] == pytest.approx(g["height"], abs=0.1)
    assert g["x"][0] == 0
    # one third of the way (end of the bottom edge in data space) is still low
    # in data space -> high in SVG
    assert g["y"][200] > g["height"] * 0.9
    # the far side (top edge in data space) is at SVG y = 0
    assert min(g["y"]) == 0


def test_geometry_normals_point_outward_on_a_circle() -> None:
    corners = [{"number": i + 1, "letter": None, "distance_m": 100.0 * i + 50}
               for i in range(9)]
    g = _geom(corners=corners)
    cx = g["width"] / 2
    cy = g["height"] / 2
    assert len(g["corners"]) == 9
    for c in g["corners"]:
        assert np.hypot(c["nx"], c["ny"]) == pytest.approx(1, abs=1e-3)
        radial = np.array([c["x"] - cx, c["y"] - cy])
        radial /= np.hypot(*radial)
        assert float(np.dot(radial, [c["nx"], c["ny"]])) > 0.99
    for s in g["sectors"]:
        assert float(np.hypot(s["nx"], s["ny"])) == pytest.approx(1, abs=1e-3)
        assert float(np.hypot(s["tx"], s["ty"])) == pytest.approx(1, abs=1e-3)
        # tangent is perpendicular to the outward normal on a circle
        assert abs(s["nx"] * s["tx"] + s["ny"] * s["ty"]) < 0.02


def test_geometry_corner_filtering_labels_and_order() -> None:
    corners = [
        {"number": 5, "letter": "a", "distance_m": 900.0},
        {"number": 1, "letter": "", "distance_m": 100.0},
        {"number": 9, "letter": None, "distance_m": 5000.0},   # beyond lap
        {"number": 7, "letter": None, "distance_m": -1.0},     # negative
        {"number": 2, "letter": None, "distance_m": 1000.0},   # exactly at length
    ]
    g = _geom(corners=corners)
    assert [c["label"] for c in g["corners"]] == ["1", "5a", "2"]
    fr = [c["fraction"] for c in g["corners"]]
    assert fr == sorted(fr) and fr[0] == pytest.approx(0.1)


def test_geometry_no_lap_length_means_no_corners() -> None:
    g = _geom(corners=[{"number": 1, "letter": None, "distance_m": 10.0}],
              lap_length_m=None)
    assert g["corners"] == []


def test_geometry_degenerate_outline_raises() -> None:
    with pytest.raises(ValueError):
        build_track_geometry([1.0, 1.0], [2.0, 2.0], corners=[],
                             lap_length_m=None, sector_fractions=[0.3, 0.7])


def test_mini_sectors_winner_margin_and_tie() -> None:
    n = 401
    f = np.linspace(0, 1, n)
    t_a = 80 * f
    # B is 0.2 s slower across window 0 and 0.1 s faster across window 1;
    # identical elsewhere.
    t_b = 80 * f
    t_b = t_b + np.where(f <= 0.04, 0.2 * f / 0.04, 0.2)
    t_b = t_b - np.where(f <= 0.04, 0.0, np.where(f <= 0.08, 0.1 * (f - 0.04) / 0.04, 0.1))
    ms = mini_sectors(t_a, t_b)
    assert len(ms) == 25
    assert ms[0]["winner"] == "a" and ms[0]["margin"] == pytest.approx(0.2, abs=1e-3)
    assert ms[1]["winner"] == "b" and ms[1]["margin"] == pytest.approx(0.1, abs=1e-3)
    # tie goes to "a" with zero margin
    assert ms[5]["winner"] == "a" and ms[5]["margin"] == 0
    assert ms[3]["index"] == 3
    assert ms[3]["start"] == pytest.approx(3 / 25)
    assert ms[3]["end"] == pytest.approx(4 / 25)


def test_fill_nearest() -> None:
    out = _fill_nearest([np.nan, np.nan, 3.0, np.nan, np.nan, np.nan, 9.0, np.nan])
    assert list(out) == [3.0, 3.0, 3.0, 3.0, 3.0, 9.0, 9.0, 9.0]
    assert list(_fill_nearest([np.nan, np.inf, np.nan])) == [0.0, 0.0, 0.0]
    clean = np.array([1.0, 2.0])
    assert list(_fill_nearest(clean)) == [1.0, 2.0]


def test_clean_time_rescales_monotonic_and_starts_at_zero() -> None:
    t = _clean_time([0.5, 10.0, 9.0, np.nan, 40.0], lap_time=80.0)
    assert t[0] == 0
    assert t[-1] == pytest.approx(80.0)
    assert np.all(np.diff(t) >= 0)


def test_title_name() -> None:
    assert _title_name("George RUSSELL") == "George Russell"
    assert _title_name("Lando Norris") == "Lando Norris"


def _speed_with_dips(centres: list[int], n: int = 400, base: float = 280.0) -> np.ndarray:
    i = np.arange(n)
    sp = np.full(n, base)
    for c in centres:
        sp -= 150.0 * np.exp(-((i - c) ** 2) / (2 * 6.0**2))
    return sp


def test_outline_length_m_sums_segments_in_tenths_of_a_metre() -> None:
    # Three 1000-unit (100 m) sides of a square; the outline is not closed.
    assert outline_length_m([0, 1000, 1000, 0], [0, 0, 1000, 1000]) == 300.0
    assert outline_length_m([0, 3, 6], [0, 4, 8]) == 1.0  # 10 units = 1 m


def test_outline_length_m_rounds_to_a_tenth_and_rejects_bad_input() -> None:
    assert outline_length_m([0, 1], [0, 1]) == 0.1  # 1.414 units = 0.1414 m
    assert outline_length_m([0], [0]) is None
    assert outline_length_m([0, 1], [0]) is None
    assert outline_length_m([5, 5], [5, 5]) is None


def test_detected_corners_map_apex_to_distance() -> None:
    centres = [60, 150, 300]
    sp = _speed_with_dips(centres)
    got = detected_corners(sp, sp, 5000.0)
    assert [c["number"] for c in got] == [1, 2, 3]
    assert all(c["letter"] == "" for c in got)
    for c, idx in zip(got, centres, strict=True):
        assert c["distance_m"] == pytest.approx(idx / 399 * 5000.0, abs=5000.0 / 399 * 2)


def test_detected_corners_are_symmetric_in_the_drivers() -> None:
    a = _speed_with_dips([60, 150, 300])
    b = _speed_with_dips([62, 148, 300, 220], base=270.0)
    assert detected_corners(a, b, 5347.0) == detected_corners(b, a, 5347.0)


def test_detected_corners_none_on_flat_speed() -> None:
    flat = np.full(400, 250.0)
    assert detected_corners(flat, flat, 5000.0) == []
