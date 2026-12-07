"""End-to-end tests: simulate -> run both estimators -> check the metrics."""

from __future__ import annotations

import numpy as np
import pytest

from gps_ins_ekf import metrics as M
from gps_ins_ekf.config import SimConfig
from gps_ins_ekf.runner import filter_covariance0, run_fusion
from gps_ins_ekf.simulate import simulate


@pytest.fixture(scope="module")
def result():
    return run_fusion(SimConfig(duration_s=90.0, gps_outage=(33.75, 56.25)))


def test_result_shapes(result):
    n = result.sim.n_steps
    assert result.dr.shape == (n, 6)
    assert result.ekf.shape == (n, 6)
    assert result.ekf_sigma.shape == (n, 6)
    assert result.ekf_pos_cov.shape == (n, 2, 2)
    assert result.nis.shape == (result.sim.n_gps,)
    assert result.gps_used.sum() == result.sim.n_gps


def test_every_fix_was_used_at_the_right_time(result):
    np.testing.assert_array_equal(np.flatnonzero(result.gps_used), result.sim.gps_idx)


def test_ekf_is_far_more_accurate_than_dead_reckoning(result):
    dr_err = M.rmse(M.position_error(result.dr, result.truth))
    ekf_err = M.rmse(M.position_error(result.ekf, result.truth))
    assert ekf_err < 8.0, f"EKF RMSE {ekf_err:.1f} m is too large"
    assert dr_err > 50.0, f"dead reckoning RMSE {dr_err:.1f} m is suspiciously small"
    assert ekf_err < 0.1 * dr_err


def test_both_estimators_start_from_the_same_state(result):
    np.testing.assert_allclose(result.dr[0], result.ekf[0], atol=1e-12)
    # ...which is deliberately not the truth.
    assert np.linalg.norm(result.ekf[0, :2] - result.truth[0, :2]) > 0.5


def test_error_does_not_blow_up_during_the_outage(result):
    """The whole point: the filter coasts through 30 s without satellites."""
    t0, t1 = result.sim.gps_outage
    mask = (result.t >= t0) & (result.t <= t1)
    before = M.position_error(result.ekf, result.truth)[mask][0]
    during = M.position_error(result.ekf, result.truth)[mask]
    assert during.max() < 60.0
    # A hard turn happens inside the window, so some growth is expected -- but
    # bounded by the propagated covariance, not by kilometres.
    assert during.max() < 8.0 * max(before, 1.0)


def test_covariance_grows_while_gps_is_absent(result):
    sigma_before = result.ekf_sigma[(result.t >= result.sim.gps_outage[0]) & (result.t < result.sim.gps_outage[0] + 1.0), 0].mean()
    sigma_end = result.ekf_sigma[result.t <= result.sim.gps_outage[1]][-1, 0]
    assert sigma_end > sigma_before


def test_bias_estimates_converge_to_the_truth(result):
    final_error_ba = abs(result.ekf[-1, 4] - result.truth[-1, 4])
    final_error_bg = abs(result.ekf[-1, 5] - result.truth[-1, 5])
    assert final_error_ba < 0.02  # 0.15 m/s^2 true bias
    assert final_error_bg < 2e-3  # 0.012 rad/s true bias
    # And the estimate is far better than "do nothing".
    assert final_error_bg < 0.2 * result.cfg.gyro_bias_true


def test_innovations_are_statistically_consistent(result):
    mean_nis = float(np.mean(result.nis))
    assert 1.2 < mean_nis < 2.8, f"mean NIS {mean_nis:.2f} outside a sane range"


def test_nees_is_in_the_right_neighbourhood(result):
    nees = M.nees_from_history(result.ekf, result.truth, result.ekf_sigma, result.ekf_pos_cov)
    # An educational filter with a mismatched-but-close noise model: expect to be
    # within a factor of two of the ideal 2.
    assert 0.8 < float(np.mean(nees)) < 4.5, float(np.mean(nees))


def test_covariance_remains_a_valid_covariance(result):
    P = result.ekf_pos_cov[-1]
    np.testing.assert_allclose(P, P.T, atol=1e-12)
    assert np.linalg.eigvalsh(P).min() > 0
    assert np.all(result.ekf_sigma > 0)
    assert np.all(np.isfinite(result.ekf))


def test_without_the_outage_the_filter_does_at_least_as_well():
    with_outage = run_fusion(SimConfig(duration_s=60.0, gps_outage=(22.5, 37.5)))
    without = run_fusion(SimConfig(duration_s=60.0, gps_outage=None))
    e_with = M.rmse(M.position_error(with_outage.ekf, with_outage.truth))
    e_without = M.rmse(M.position_error(without.ekf, without.truth))
    assert e_without <= e_with * 1.1


def test_q_scale_changes_the_uncertainty_but_not_the_story():
    tight = run_fusion(SimConfig(duration_s=40.0, q_scale=1.0, gps_outage=None))
    loose = run_fusion(SimConfig(duration_s=40.0, q_scale=25.0, gps_outage=None))
    assert loose.ekf_sigma[:, 0].mean() > tight.ekf_sigma[:, 0].mean()
    assert M.rmse(M.position_error(loose.ekf, loose.truth)) < 15.0


def test_run_fusion_uses_the_dataset_config_by_default():
    """``sim`` alone must drive the estimators, never a default SimConfig."""
    sim = simulate(SimConfig(duration_s=20.0, seed=99, gps_outage=None, gps_sigma=8.0))
    from_sim = run_fusion(sim=sim)
    from_cfg = run_fusion(sim.cfg)

    assert from_sim.cfg is sim.cfg
    np.testing.assert_allclose(from_sim.nis, from_cfg.nis)
    np.testing.assert_allclose(from_sim.ekf, from_cfg.ekf)
    np.testing.assert_allclose(from_sim.ekf_sigma, from_cfg.ekf_sigma)


def test_run_fusion_rejects_a_config_that_disagrees_with_the_dataset():
    sim = simulate(SimConfig(duration_s=20.0, seed=99, gps_outage=None))
    with pytest.raises(ValueError, match="sim"):
        run_fusion(SimConfig(duration_s=20.0, seed=1, gps_outage=None), sim=sim)
    # An explicitly matching config is allowed.
    assert run_fusion(sim.cfg, sim=sim).cfg is sim.cfg


def test_filter_covariance0_matches_the_config():
    cfg = SimConfig()
    P0 = filter_covariance0(cfg)
    np.testing.assert_allclose(
        np.diag(P0),
        [
            cfg.init_sigma_pos**2,
            cfg.init_sigma_pos**2,
            cfg.init_sigma_vel**2,
            cfg.init_sigma_heading**2,
            cfg.init_sigma_accel_bias**2,
            cfg.init_sigma_gyro_bias**2,
        ],
    )
