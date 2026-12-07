"""Tests for the synthetic scenario generator."""

from __future__ import annotations

import numpy as np
import pytest

from gps_ins_ekf.config import SimConfig
from gps_ins_ekf.ins import BA, BG, V
from gps_ins_ekf.simulate import (
    perturbed_initial_state,
    simulate,
    true_accel,
    true_yaw_rate,
)


@pytest.fixture(scope="module")
def short_sim():
    return simulate(SimConfig(duration_s=30.0, gps_outage=None))


def test_same_seed_gives_identical_data(short_sim):
    again = simulate(SimConfig(duration_s=30.0, gps_outage=None))
    np.testing.assert_array_equal(short_sim.accel, again.accel)
    np.testing.assert_array_equal(short_sim.gyro, again.gyro)
    np.testing.assert_array_equal(short_sim.gps_z, again.gps_z)


def test_different_seed_changes_the_noise(short_sim):
    other = simulate(SimConfig(duration_s=30.0, seed=99, gps_outage=None))
    assert not np.allclose(short_sim.accel, other.accel)
    assert not np.allclose(short_sim.gps_z, other.gps_z)


def test_timestamps_and_shapes_line_up(short_sim):
    cfg = short_sim.cfg
    assert short_sim.n_steps == int(round(cfg.duration_s * cfg.imu_rate_hz))
    np.testing.assert_allclose(np.diff(short_sim.t), cfg.imu_dt, atol=1e-12)
    assert short_sim.truth.shape == (short_sim.n_steps, 6)
    assert short_sim.gps_z.shape == (short_sim.n_gps, 2)
    assert short_sim.accel.shape == short_sim.gyro.shape == (short_sim.n_steps,)


def test_gps_never_reports_inside_the_outage_window():
    cfg = SimConfig(duration_s=120.0, gps_outage=(45.0, 75.0))
    sim = simulate(cfg)
    assert sim.n_gps > 50
    assert not np.any((sim.gps_t >= 45.0) & (sim.gps_t < 75.0))
    # Fixes resume right after the outage ends.
    assert np.sum(sim.gps_t > 75.0) > 40


def test_no_outage_means_a_fix_every_second_after_t_zero():
    cfg = SimConfig(duration_s=20.0, gps_outage=None)
    sim = simulate(cfg)
    # One fix per second at t = 1..19 s: t = 0 is skipped on purpose and the
    # final sample sits at 19.99 s.
    assert sim.n_gps == 19
    np.testing.assert_allclose(sim.gps_t, np.arange(1, 20), atol=1e-9)


def test_gps_noise_has_the_requested_standard_deviation():
    sim = simulate(SimConfig(duration_s=120.0))
    truth_at_fixes = sim.truth[sim.gps_idx, :2]
    residual = sim.gps_z - truth_at_fixes
    # 89 fixes: the sample std should be within ~20 % of 3 m.
    assert residual[:, 0].std() == pytest.approx(sim.cfg.gps_sigma, rel=0.25)
    assert residual[:, 1].std() == pytest.approx(sim.cfg.gps_sigma, rel=0.25)
    assert abs(residual.mean()) < 0.8


def test_imu_noise_and_bias_are_where_they_should_be():
    sim = simulate(SimConfig(duration_s=120.0))
    t = sim.t
    a_true = np.array([true_accel(float(x), sim.cfg) for x in t])
    w_true = np.array([true_yaw_rate(float(x), sim.cfg) for x in t])

    accel_residual = sim.accel - a_true - sim.truth[:, BA]
    gyro_residual = sim.gyro - w_true - sim.truth[:, BG]
    assert accel_residual.std() == pytest.approx(sim.cfg.sigma_accel, rel=0.05)
    assert gyro_residual.std() == pytest.approx(sim.cfg.sigma_gyro, rel=0.05)

    # The true biases are what the scenario says they are (plus a tiny walk).
    assert sim.truth[:, BA].mean() == pytest.approx(sim.cfg.accel_bias_true, abs=2e-3)
    assert sim.truth[:, BG].mean() == pytest.approx(sim.cfg.gyro_bias_true, abs=2e-4)


def test_truth_trajectory_is_physically_plausible():
    sim = simulate(SimConfig(duration_s=120.0))
    speed = sim.truth[:, V]
    assert speed.min() > 5.0  # never reverses
    assert speed.max() < 30.0  # never a race car
    step = np.linalg.norm(np.diff(sim.path_dense, axis=0), axis=1)
    assert step.max() < 0.1  # no teleporting between 1 kHz samples
    assert step.sum() > 1000.0  # the drive actually covers ground


def test_dense_path_and_truth_samples_agree(short_sim):
    """The downsampled truth used for scoring must lie on the dense path."""
    ratio = int(round(short_sim.cfg.truth_rate_hz / short_sim.cfg.imu_rate_hz))
    np.testing.assert_allclose(
        short_sim.truth[:, :2], short_sim.path_dense[::ratio][: short_sim.n_steps], atol=1e-9
    )


def test_noise_free_dead_reckoning_reproduces_the_truth():
    """With every error term switched off, the IMU alone integrates back to truth.

    This pins down the sign and unit conventions of the whole simulation: if the
    bias were added instead of subtracted, or the rates swapped, this would fail.
    """
    from gps_ins_ekf.ins import DeadReckoner

    cfg = SimConfig(
        duration_s=120.0,
        sigma_accel=0.0,
        sigma_gyro=0.0,
        sigma_accel_bias_rw=0.0,
        sigma_gyro_bias_rw=0.0,
    )
    sim = simulate(cfg)
    dr = DeadReckoner(sim.truth[0])
    for k in range(sim.n_steps - 1):
        dr.step(sim.accel[k], sim.gyro[k], cfg.imu_dt)

    # 100 Hz midpoint integration vs the 1 kHz truth: well under a metre over
    # a 1.6 km drive.
    assert np.linalg.norm(dr.x[:2] - sim.truth[-1, :2]) < 1.0
    assert abs(dr.x[3] - sim.truth[-1, 3]) < 1e-3


def test_perturbed_initial_state_is_centred_and_scattered_like_the_prior():
    cfg = SimConfig()
    truth0 = np.array([100.0, -50.0, 12.0, 0.0, 0.15, 0.012])
    rng = np.random.default_rng(2)
    draws = np.array([perturbed_initial_state(truth0, cfg, rng) for _ in range(4000)])

    assert draws.shape == (4000, 6)
    # Biases start from a zero-mean belief, not from the truth.
    assert draws[:, BA].mean() == pytest.approx(0.0, abs=0.005)
    assert draws[:, BG].mean() == pytest.approx(0.0, abs=0.0005)
    assert draws[:, BA].std() == pytest.approx(cfg.init_sigma_accel_bias, rel=0.1)
    assert draws[:, BG].std() == pytest.approx(cfg.init_sigma_gyro_bias, rel=0.1)
    # Position is scattered around the truth.
    assert draws[:, 0].std() == pytest.approx(cfg.init_sigma_pos, rel=0.1)
    assert draws[:, 0].mean() == pytest.approx(truth0[0], abs=0.5)


def test_fractional_duration_keeps_the_buffers_consistent():
    """A duration that is not a whole number of IMU samples must not overflow.

    The truth buffer used to be sized with floor division while the loop wrote
    ceil(duration * truth_rate / ratio) rows, so a 1.005 s run raised IndexError.
    """
    cfg = SimConfig(duration_s=1.005, gps_outage=None)
    sim = simulate(cfg)
    ratio = int(round(cfg.truth_rate_hz / cfg.imu_rate_hz))

    assert sim.n_steps == int(round(cfg.duration_s * cfg.imu_rate_hz))
    assert sim.truth.shape == (sim.n_steps, 6)
    assert sim.path_dense.shape == (sim.n_steps * ratio, 2)
    assert sim.t_dense.shape == (sim.n_steps * ratio,)
    np.testing.assert_allclose(sim.t_dense[-1], (sim.n_steps * ratio - 1) * cfg.truth_dt)
    np.testing.assert_allclose(sim.truth[:, :2], sim.path_dense[::ratio], atol=1e-9)


def test_gps_rate_must_divide_the_imu_rate():
    """12 Hz GPS on a 50 Hz IMU used to silently round to 12.5 Hz."""
    with pytest.raises(ValueError, match="integer multiple"):
        SimConfig(imu_rate_hz=50.0, gps_rate_hz=12.0)
    # A compatible rate is accepted and lands exactly on the requested grid.
    cfg = SimConfig(duration_s=10.0, imu_rate_hz=50.0, gps_rate_hz=10.0, gps_outage=None)
    sim = simulate(cfg)
    np.testing.assert_allclose(np.diff(sim.gps_t), 0.1, atol=1e-9)


def test_config_rejects_non_positive_rates_and_duration():
    with pytest.raises(ValueError):
        SimConfig(duration_s=0.0)
    with pytest.raises(ValueError):
        SimConfig(gps_rate_hz=0.0)


def test_config_requires_the_imu_rate_to_exceed_the_gps_rate():
    """Equal sensor rates leave the fix cadence ill-defined.

    The runner fuses every ``imu_rate / gps_rate``-th IMU epoch, so the IMU
    must be strictly faster than the receiver; equal rates used to slip through
    the "integer multiple" check.
    """
    with pytest.raises(ValueError, match="must exceed"):
        SimConfig(imu_rate_hz=100.0, gps_rate_hz=100.0)


def test_config_rejects_a_gps_rate_above_the_imu_rate_before_stride_division():
    """A GPS rate far above the IMU used to validate, then divide by a 0 stride.

    ``imu_rate_hz / gps_rate_hz`` rounds to zero in ``simulate`` and
    ``np.arange`` raises ``step cannot be zero``.  The zero ratio has to be
    rejected in the config, before any stride is computed.
    """
    with pytest.raises(ValueError):
        SimConfig(imu_rate_hz=100.0, gps_rate_hz=1e12)
    for gps_rate in (1e6, 1e9, 1e12, 1e15):
        with pytest.raises(ValueError):
            SimConfig(imu_rate_hz=100.0, gps_rate_hz=gps_rate)


def test_config_rejects_an_inconsistent_outage_window():
    with pytest.raises(ValueError):
        SimConfig(gps_outage=(90.0, 60.0))
    with pytest.raises(ValueError):
        SimConfig(duration_s=60.0, gps_outage=(10.0, 90.0))


def test_config_rejects_invalid_noise_and_q_scale():
    with pytest.raises(ValueError, match="q_scale"):
        SimConfig(q_scale=0.0)
    with pytest.raises(ValueError, match="q_scale"):
        SimConfig(q_scale=-2.0)
    with pytest.raises(ValueError, match="sigma_accel"):
        SimConfig(sigma_accel=-0.01)
    with pytest.raises(ValueError, match="gps_sigma"):
        SimConfig(gps_sigma=-1.0)
    assert SimConfig(gps_outage=(10.0, 20.0)).has_outage is True
    assert SimConfig(gps_outage=None).has_outage is False
