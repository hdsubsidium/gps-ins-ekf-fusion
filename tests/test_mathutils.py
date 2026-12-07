"""Tests for the angle and profile helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gps_ins_ekf.mathutils import (
    angle_diff,
    smooth_bump,
    smoothstep,
    wrap_angle,
    wrap_angle_array,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (math.pi - 1e-9, math.pi - 1e-9),
        (-math.pi + 1e-9, -math.pi + 1e-9),
        (math.pi, -math.pi),
        (3 * math.pi, -math.pi),
        (2 * math.pi + 0.5, 0.5),
        (-2 * math.pi - 0.5, -0.5),
        (10.0, 10.0 - 4 * math.pi),
    ],
)
def test_wrap_angle_maps_into_half_open_interval(raw, expected):
    assert wrap_angle(raw) == pytest.approx(expected, abs=1e-12)


def test_wrap_angle_is_idempotent_and_range_limited():
    rng = np.random.default_rng(0)
    for raw in rng.normal(0.0, 40.0, size=500):
        once = wrap_angle(float(raw))
        assert -math.pi <= once < math.pi
        assert wrap_angle(once) == pytest.approx(once, abs=1e-12)


def test_wrap_angle_array_matches_scalar():
    angles = np.linspace(-20.0, 20.0, 101)
    np.testing.assert_allclose(wrap_angle_array(angles), [wrap_angle(a) for a in angles])


def test_angle_diff_takes_the_short_way_round():
    # 179 deg and -179 deg are 2 deg apart, not 358.
    assert angle_diff(math.radians(179), math.radians(-179)) == pytest.approx(
        math.radians(-2), abs=1e-12
    )
    assert abs(angle_diff(0.3, 0.1)) == pytest.approx(0.2)


def test_smooth_bump_is_zero_and_flat_at_its_edges():
    assert smooth_bump(0.0, 1.0, 3.0, 2.0) == 0.0
    assert smooth_bump(1.0, 1.0, 3.0, 2.0) == 0.0
    assert smooth_bump(3.0, 1.0, 3.0, 2.0) == 0.0
    assert smooth_bump(4.0, 1.0, 3.0, 2.0) == 0.0
    # Flat edges: the derivative is (numerically) zero just inside the window.
    h = 1e-4
    left = (smooth_bump(1.0 + h, 1.0, 3.0, 2.0) - smooth_bump(1.0, 1.0, 3.0, 2.0)) / h
    assert abs(left) < 1e-3


def test_smooth_bump_has_the_analytic_area():
    amp, t0, t1 = 1.5, 2.0, 7.0
    t = np.linspace(t0, t1, 20001)
    area = np.trapezoid([smooth_bump(float(v), t0, t1, amp) for v in t], t)
    assert area == pytest.approx(amp * (t1 - t0) / 2.0, rel=1e-4)


def test_smoothstep_endpoints_and_monotonicity():
    assert smoothstep(0.0, 1.0, -5.0) == 0.0
    assert smoothstep(0.0, 1.0, 5.0) == 1.0
    assert smoothstep(0.0, 1.0, 0.5) == pytest.approx(0.5)
    values = [smoothstep(0.0, 1.0, x) for x in np.linspace(0, 1, 50)]
    assert all(b >= a - 1e-15 for a, b in zip(values, values[1:]))
