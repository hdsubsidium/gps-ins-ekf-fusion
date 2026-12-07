"""Tests for the Extended Kalman filter itself."""

from __future__ import annotations

import math

import numpy as np
import pytest

from gps_ins_ekf.ekf import EKFIns, initial_covariance
from gps_ins_ekf.ins import BA, BG, NX, PSI, PX, PY, V

SIGMA_ACCEL = 0.05
SIGMA_GYRO = 0.006
SIGMA_GPS = 3.0


def make_filter(x0=None, *, q_scale: float = 1.0) -> EKFIns:
    if x0 is None:
        x0 = np.array([0.0, 0.0, 10.0, 0.0, 0.0, 0.0])
    P0 = initial_covariance(5.0, 0.6, 0.035, 0.10, 0.01)
    return EKFIns(
        x0,
        P0,
        sigma_accel=SIGMA_ACCEL,
        sigma_gyro=SIGMA_GYRO,
        sigma_accel_bias_rw=2e-4,
        sigma_gyro_bias_rw=2e-5,
        gps_sigma=SIGMA_GPS,
        q_scale=q_scale,
    )


# --- propagation ------------------------------------------------------------
def test_predict_moves_the_mean_exactly_like_the_mechanization():
    from gps_ins_ekf.ins import mechanize

    ekf = make_filter()
    expected = mechanize(ekf.x, 0.4, 0.1, 0.01)
    ekf.predict(0.4, 0.1, 0.01)
    np.testing.assert_allclose(ekf.x, expected, atol=1e-15)


def test_predict_increases_uncertainty():
    ekf = make_filter()
    before = np.diag(ekf.P).copy()
    for _ in range(10):
        ekf.predict(0.0, 0.0, 0.01)
    assert np.all(np.diag(ekf.P) > before)


def test_covariance_stays_symmetric_and_positive_definite():
    ekf = make_filter()
    rng = np.random.default_rng(3)
    for _ in range(500):
        ekf.predict(rng.normal(0, 1), rng.normal(0, 0.2), 0.01)
    np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
    assert np.linalg.eigvalsh(ekf.P).min() > 0.0
    assert np.all(np.isfinite(ekf.P))


# --- measurement update -----------------------------------------------------
def test_gps_update_pulls_the_position_towards_the_fix():
    ekf = make_filter()
    start = ekf.position.copy()
    target = start + np.array([20.0, -10.0])
    ekf.update_gps(target)

    moved = ekf.position - start
    assert np.linalg.norm(moved) > 0.0
    # The step must be a fraction of the way (a gain, not a jump) and point the
    # right way.
    assert np.linalg.norm(moved) < np.linalg.norm(target - start)
    assert np.dot(moved, target - start) > 0.0

    # After the update the estimate is closer to the fix than it was.
    assert np.linalg.norm(ekf.position - target) < np.linalg.norm(start - target)


def test_gps_update_shrinks_the_position_covariance():
    ekf = make_filter()
    before = np.trace(ekf.position_cov)
    ekf.update_gps(np.array([1.0, 1.0]))
    assert np.trace(ekf.position_cov) < before


def test_a_very_noisy_fix_barely_moves_the_state():
    ekf = make_filter()
    x_before = ekf.x.copy()
    z = ekf.position + np.array([100.0, 100.0])
    ekf.update_gps(z, R=np.eye(2) * 1e6)
    assert np.linalg.norm(ekf.x - x_before) < 0.05


def test_a_perfect_fix_almost_replaces_the_position():
    ekf = make_filter()
    z = np.array([250.0, -75.0])
    ekf.update_gps(z, R=np.eye(2) * 1e-9)
    np.testing.assert_allclose(ekf.position, z, atol=1e-3)


def test_joseph_form_keeps_the_covariance_positive_definite_over_many_updates():
    ekf = make_filter()
    rng = np.random.default_rng(11)
    for _ in range(400):
        ekf.predict(rng.normal(0, 0.5), rng.normal(0, 0.05), 0.01)
        if rng.random() < 0.01:
            ekf.update_gps(ekf.position + rng.normal(0, 3.0, size=2))
    np.testing.assert_allclose(ekf.P, ekf.P.T, atol=1e-12)
    assert np.linalg.eigvalsh(ekf.P).min() > 0.0
    assert ekf.n_updates > 0


def test_heading_stays_wrapped_after_updates():
    ekf = make_filter(np.array([0.0, 0.0, 10.0, math.pi - 0.01, 0.0, 0.0]))
    for _ in range(50):
        ekf.predict(0.0, 0.05, 0.01)
        ekf.update_gps(np.array([0.0, 10.0]))
        assert -math.pi <= ekf.x[PSI] < math.pi


# --- statistical behaviour --------------------------------------------------
def test_nis_is_chi_square_with_two_degrees_of_freedom_for_matching_noise():
    """Bayes-consistent setup: initial error drawn from P0, fixes from R.

    Under those conditions the innovation covariance really is ``P + R`` and the
    NIS must average 2 (its chi-square expectation with 2 dof).
    """
    rng = np.random.default_rng(5)
    P0 = initial_covariance(5.0, 0.6, 0.035, 0.10, 0.01)
    x0 = np.zeros(NX)
    x0[:2] = rng.normal(0.0, 5.0, size=2)
    ekf = EKFIns(
        x0,
        P0,
        sigma_accel=SIGMA_ACCEL,
        sigma_gyro=SIGMA_GYRO,
        sigma_accel_bias_rw=2e-4,
        sigma_gyro_bias_rw=2e-5,
        gps_sigma=SIGMA_GPS,
    )

    nis_values = []
    for step in range(5000):
        ekf.predict(0.0, 0.0, 0.01)  # the vehicle is parked at the origin
        if step % 50 == 49:
            nis_values.append(ekf.update_gps(rng.normal(0.0, SIGMA_GPS, size=2)))

    mean_nis = float(np.mean(nis_values))
    assert len(nis_values) == 100
    assert 1.5 < mean_nis < 2.6, mean_nis


def test_filter_converges_from_a_wrong_initial_guess():
    """Start 47 m away and let a stream of noisy fixes pull the estimate home."""
    rng = np.random.default_rng(9)
    ekf = make_filter(np.array([40.0, -25.0, 0.0, 0.0, 0.0, 0.0]))

    start_error = float(np.linalg.norm(ekf.position))
    for step in range(3000):  # 30 s of a parked vehicle, 1 Hz fixes at the origin
        ekf.predict(0.0, 0.0, 0.01)
        if step % 100 == 99:
            ekf.update_gps(rng.normal(0.0, SIGMA_GPS, size=2))

    end_error = float(np.linalg.norm(ekf.position))
    assert end_error < 5.0
    assert end_error < start_error / 8.0


def test_gain_shrinks_the_uncertainty_in_the_observed_directions_only():
    ekf = make_filter()
    P_before = ekf.P.copy()
    ekf.update_gps(np.array([0.0, 0.0]))
    # Position uncertainty collapses; the accelerometer bias (unobserved by a
    # single fix) keeps essentially all of its variance.
    # A single fix with sigma 3 m against a prior sigma of 5 m leaves ~53 % of
    # the prior variance.
    assert ekf.P[PX, PX] < 0.6 * P_before[PX, PX]
    assert ekf.P[PY, PY] < 0.6 * P_before[PY, PY]
    assert ekf.P[BA, BA] == pytest.approx(P_before[BA, BA])
    assert ekf.P[BG, BG] == pytest.approx(P_before[BG, BG])


def test_initial_covariance_is_diagonal_with_the_requested_variances():
    P = initial_covariance(1.0, 2.0, 0.5, 0.1, 0.02)
    assert P.shape == (NX, NX)
    np.testing.assert_allclose(np.diag(P), [1.0, 1.0, 4.0, 0.25, 0.01, 4e-4])
    np.testing.assert_allclose(P - np.diag(np.diag(P)), 0.0)


def test_accel_bias_stays_zero_when_the_true_bias_is_zero():
    """A parked vehicle with a perfect IMU: the filter must not invent a bias.

    The bias is only *weakly* observable here (through the quadratic position
    drift it would cause), so its variance shrinks slowly instead of collapsing.
    """
    ekf = make_filter(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    prior_var = ekf.P[BA, BA]
    for _ in range(2000):
        ekf.predict(0.0, 0.0, 0.01)
        ekf.update_gps(np.zeros(2))
    assert ekf.x[BA] == pytest.approx(0.0, abs=1e-9)
    assert ekf.x[V] == pytest.approx(0.0, abs=1e-6)
    assert 0.0 < ekf.P[BA, BA] < prior_var


def test_ekf_validates_shapes_and_parameters():
    with pytest.raises(ValueError, match="x0"):
        EKFIns(np.zeros(4), np.eye(NX), 0.05, 0.006, 1e-4, 1e-5, 3.0)
    with pytest.raises(ValueError, match="P0"):
        EKFIns(np.zeros(NX), np.eye(4), 0.05, 0.006, 1e-4, 1e-5, 3.0)
    with pytest.raises(ValueError, match="gps_sigma"):
        EKFIns(np.zeros(NX), np.eye(NX), 0.05, 0.006, 1e-4, 1e-5, -1.0)
    with pytest.raises(ValueError, match="q_scale"):
        EKFIns(np.zeros(NX), np.eye(NX), 0.05, 0.006, 1e-4, 1e-5, 3.0, q_scale=0.0)

    ekf = make_filter()
    with pytest.raises(ValueError, match="dt"):
        ekf.predict(0.0, 0.0, -0.01)
    with pytest.raises(ValueError, match="R"):
        ekf.update_gps(np.zeros(2), R=np.eye(3))
