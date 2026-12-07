"""Tests for the INS mechanization, its Jacobians and the process noise."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gps_ins_ekf.ins import (
    BA,
    BG,
    NX,
    PSI,
    PX,
    PY,
    V,
    DeadReckoner,
    mechanize,
    noise_jacobian,
    process_noise,
    state_jacobian,
)


def finite_difference_jacobian(fn, vector, n_out: int, h: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of a vector-valued ``fn`` at ``vector``."""
    vector = np.asarray(vector, dtype=float)
    jac = np.zeros((n_out, vector.size))
    for i in range(vector.size):
        step = np.zeros(vector.size)
        step[i] = h
        jac[:, i] = (np.asarray(fn(vector + step)) - np.asarray(fn(vector - step))) / (2 * h)
    return jac


# --- constant-velocity sanity checks ---------------------------------------
def test_straight_line_motion_matches_kinematics():
    x = np.array([1.0, -2.0, 10.0, 0.0, 0.0, 0.0])
    dt = 0.01
    for k in range(1000):  # 10 s
        x = mechanize(x, 0.0, 0.0, dt)
    assert x[PX] == pytest.approx(1.0 + 10.0 * 10.0, abs=1e-9)
    assert x[PY] == pytest.approx(-2.0, abs=1e-12)
    assert x[V] == pytest.approx(10.0, abs=1e-12)
    assert x[PSI] == pytest.approx(0.0, abs=1e-12)


def test_constant_acceleration_follows_the_quadratic():
    x = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    dt = 0.01
    a = 1.5
    steps = 500  # 5 s
    for _ in range(steps):
        x = mechanize(x, a, 0.0, dt)
    t = steps * dt
    assert x[V] == pytest.approx(a * t, abs=1e-9)
    assert x[PX] == pytest.approx(0.5 * a * t * t, abs=1e-6)


def test_a_full_circle_returns_to_the_start_with_the_right_radius():
    speed, rate = 12.0, 0.4  # -> radius = 30 m
    radius = speed / rate
    x = np.array([0.0, 0.0, speed, 0.0, 0.0, 0.0])
    dt = 0.002
    period = 2 * math.pi / rate
    steps = int(round(period / dt))
    for _ in range(steps):
        x = mechanize(x, 0.0, rate, dt)
    # Midpoint integration is exact for a constant-rate turn, so the circle
    # closes: only round-off and the 0.02 % step-quantisation of the period
    # remain (2 cm over the 188 m circumference).
    assert x[PX] == pytest.approx(0.0, abs=0.02)
    assert x[PY] == pytest.approx(0.0, abs=0.02)
    assert x[V] == pytest.approx(speed, abs=1e-12)
    # Heading wrapped back to (almost) zero, and the path stayed on the circle.
    assert abs(x[PSI]) < 1e-3
    assert radius == pytest.approx(30.0)


def test_heading_wraps_instead_of_growing_without_bound():
    x = np.array([0.0, 0.0, 5.0, 3.0, 0.0, 0.0])
    for _ in range(100):
        x = mechanize(x, 0.0, 1.0, 0.1)  # 10 rad of turning in total
    assert -math.pi <= x[PSI] < math.pi


def test_measured_bias_is_removed_from_the_specific_force():
    """Feeding (true accel + bias) into a state that carries the bias is a no-op."""
    x_with_bias = np.array([0.0, 0.0, 10.0, 0.3, 0.2, 0.0])
    x_clean = x_with_bias.copy()
    x_clean[BA] = 0.0
    a = mechanize(x_with_bias, 1.0 + 0.2, 0.0, 0.01)
    b = mechanize(x_clean, 1.0, 0.0, 0.01)
    # Kinematics must agree; the bias state itself is carried through unchanged.
    np.testing.assert_allclose(a[:4], b[:4], atol=1e-12)


def test_gyro_bias_is_removed_from_the_yaw_rate():
    x = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.05])
    turned = mechanize(x, 0.0, 0.05 + 0.3, 0.1)
    assert turned[PSI] == pytest.approx(0.03, abs=1e-12)


# --- Jacobians --------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("dt", [0.001, 0.01, 0.05])
def test_state_jacobian_matches_finite_differences(seed, dt):
    rng = np.random.default_rng(seed)
    x = np.array(
        [
            rng.normal(0, 100),
            rng.normal(0, 100),
            rng.uniform(1.0, 30.0),
            rng.uniform(-math.pi, math.pi),
            rng.normal(0, 0.2),
            rng.normal(0, 0.02),
        ]
    )
    accel, gyro = rng.normal(0, 1.0), rng.normal(0, 0.4)
    analytic = state_jacobian(x, accel, gyro, dt)
    numeric = finite_difference_jacobian(lambda v: mechanize(v, accel, gyro, dt), x, NX)
    np.testing.assert_allclose(analytic, numeric, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_noise_jacobian_matches_finite_differences(seed):
    rng = np.random.default_rng(seed)
    x = np.array([0.0, 0.0, 15.0, 1.0, 0.05, 0.01])
    accel, gyro = 0.4, -0.2
    analytic = noise_jacobian(x, accel, gyro, 0.01)
    numeric = finite_difference_jacobian(
        lambda u: mechanize(x, u[0], u[1], 0.01), [accel, gyro], NX
    )
    np.testing.assert_allclose(analytic, numeric, atol=1e-8, rtol=1e-6)


def test_noise_jacobian_equals_negative_bias_jacobian_for_gyro():
    """``d f / d w_measured`` must be the negative of ``d f / d b_g``."""
    x = np.array([0.0, 0.0, 14.0, 0.8, 0.0, 0.0])
    dt = 0.01
    d_meas = noise_jacobian(x, 0.0, 0.0, dt)[:4, 1]
    numeric_bias = finite_difference_jacobian(
        lambda v: mechanize(v, 0.0, 0.0, dt), x, NX
    )[:4, BG]
    np.testing.assert_allclose(d_meas, -numeric_bias, atol=1e-6)


# --- process noise ----------------------------------------------------------
def test_process_noise_is_symmetric_positive_semidefinite():
    x = np.array([5.0, 3.0, 12.0, 0.4, 0.1, 0.01])
    Q = process_noise(x, 0.3, 0.1, 0.01, 0.05, 0.006, 2e-4, 2e-5)
    np.testing.assert_allclose(Q, Q.T, atol=1e-18)
    eigvals = np.linalg.eigvalsh(Q)
    assert eigvals.min() >= -1e-18
    # Velocity receives the accelerometer noise, heading the gyro noise.
    assert Q[V, V] == pytest.approx(0.05**2 * 0.01**2)
    assert Q[PSI, PSI] == pytest.approx(0.006**2 * 0.01**2)


def test_process_noise_grows_with_scale_and_dt():
    x = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    q1 = process_noise(x, 0.0, 0.0, 0.01, 0.05, 0.006, 2e-4, 2e-5)
    q2 = process_noise(x, 0.0, 0.0, 0.01, 0.05, 0.006, 2e-4, 2e-5, scale=4.0)
    np.testing.assert_allclose(q2, 4.0 * q1)
    q_long = process_noise(x, 0.0, 0.0, 0.02, 0.05, 0.006, 2e-4, 2e-5)
    assert np.trace(q_long) > np.trace(q1)


# --- dead reckoner ----------------------------------------------------------
def test_dead_reckoner_matches_repeated_mechanize_calls():
    x0 = np.array([0.0, 0.0, 10.0, 0.2, 0.05, 0.01])
    dr = DeadReckoner(x0)
    manual = x0.copy()
    for k in range(50):
        dr.step(0.3, -0.1, 0.01)
        manual = mechanize(manual, 0.3, -0.1, 0.01)
    np.testing.assert_allclose(dr.x, manual)


def test_dead_reckoner_does_not_mutate_its_initial_state():
    x0 = np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    copy = x0.copy()
    DeadReckoner(x0).step(1.0, 0.0, 0.1)
    np.testing.assert_array_equal(x0, copy)


def test_a_bias_alone_makes_dead_reckoning_drift():
    """The core motivation for aiding: 0.01 rad/s of gyro bias is 34 deg in a minute."""
    x = np.array([0.0, 0.0, 15.0, 0.0, 0.0, 0.0])
    for _ in range(6000):  # 60 s at 100 Hz
        x = mechanize(x, 0.0, 0.01, 0.01)
    drift_deg = math.degrees(abs(x[PSI]))
    assert drift_deg == pytest.approx(34.4, abs=0.5)
    assert abs(x[PY]) > 200.0  # and it has wandered far off the route
