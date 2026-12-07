"""Run dead reckoning and the EKF over one simulated dataset."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import SimConfig
from .ekf import EKFIns, initial_covariance
from .ins import NX, DeadReckoner
from .simulate import SimResult, perturbed_initial_state, simulate


@dataclass
class FusionResult:
    """Estimator output sampled on the IMU time base."""

    sim: SimResult
    x0: np.ndarray  # (6,)   shared initial estimate of both estimators
    dr: np.ndarray  # (T, 6) dead-reckoning states
    ekf: np.ndarray  # (T, 6) fused states
    ekf_sigma: np.ndarray  # (T, 6) 1-sigma from the filter covariance
    ekf_pos_cov: np.ndarray  # (T, 2, 2) position block of P, for exact NEES
    nis: np.ndarray  # (G,)   normalised innovation squared per fix
    gps_used: np.ndarray  # (T,)  bool mask

    @property
    def cfg(self) -> SimConfig:
        """The config that produced the dataset; estimators never override it."""
        return self.sim.cfg

    @property
    def t(self) -> np.ndarray:
        return self.sim.t

    @property
    def truth(self) -> np.ndarray:
        return self.sim.truth


def filter_covariance0(cfg: SimConfig) -> np.ndarray:
    """The ``P0`` both the filter and the initial perturbation draw share."""
    return initial_covariance(
        cfg.init_sigma_pos,
        cfg.init_sigma_vel,
        cfg.init_sigma_heading,
        cfg.init_sigma_accel_bias,
        cfg.init_sigma_gyro_bias,
    )


def run_fusion(cfg: SimConfig | None = None, sim: SimResult | None = None) -> FusionResult:
    """Simulate (if needed), then run both estimators over the same data.

    With ``sim`` supplied the dataset's own config is the default, so the
    estimators can never be tuned against a different scenario.  Passing a
    ``cfg`` that disagrees with ``sim.cfg`` is an error rather than a silent
    override.
    """
    if sim is None:
        cfg = cfg or SimConfig()
        sim = simulate(cfg)
    elif cfg is None:
        cfg = sim.cfg
    elif cfg != sim.cfg:
        raise ValueError(
            "cfg does not describe the supplied sim; omit cfg to use sim.cfg, "
            "or pass a config equal to sim.cfg"
        )

    # A separate, deterministic stream so the initial error does not depend on
    # how many sensor samples were drawn inside ``simulate``.
    rng = np.random.default_rng(cfg.seed + 1)
    x0 = perturbed_initial_state(sim.truth[0], cfg, rng)
    P0 = filter_covariance0(cfg)

    ekf = EKFIns(
        x0,
        P0,
        sigma_accel=cfg.sigma_accel,
        sigma_gyro=cfg.sigma_gyro,
        sigma_accel_bias_rw=cfg.sigma_accel_bias_rw,
        sigma_gyro_bias_rw=cfg.sigma_gyro_bias_rw,
        gps_sigma=cfg.gps_sigma,
        q_scale=cfg.q_scale,
    )
    dr = DeadReckoner(x0)

    n = sim.n_steps
    dr_hist = np.empty((n, NX))
    ekf_hist = np.empty((n, NX))
    ekf_sig = np.empty((n, NX))
    ekf_cov = np.empty((n, 2, 2))
    gps_used = np.zeros(n, dtype=bool)
    nis = np.empty(sim.n_gps)

    gps_ptr = 0
    dt = cfg.imu_dt

    for k in range(n):
        # A fix at t_k is fused before the estimate is published for that epoch.
        if gps_ptr < sim.n_gps and sim.gps_idx[gps_ptr] == k:
            nis[gps_ptr] = ekf.update_gps(sim.gps_z[gps_ptr])
            gps_ptr += 1
            gps_used[k] = True

        dr_hist[k] = dr.x
        ekf_hist[k] = ekf.x
        ekf_sig[k] = ekf.state_sigma()
        ekf_cov[k] = ekf.position_cov

        if k < n - 1:
            ekf.predict(sim.accel[k], sim.gyro[k], dt)
            dr.step(sim.accel[k], sim.gyro[k], dt)

    # Sanity: every fix must have been consumed exactly once.
    if gps_ptr != sim.n_gps:
        raise RuntimeError(f"consumed {gps_ptr} of {sim.n_gps} GPS fixes")
    if not np.all(np.isfinite(ekf.P)):
        raise RuntimeError("filter covariance became non-finite")

    return FusionResult(
        sim=sim,
        x0=x0,
        dr=dr_hist,
        ekf=ekf_hist,
        ekf_sigma=ekf_sig,
        ekf_pos_cov=ekf_cov,
        nis=nis,
        gps_used=gps_used,
    )


__all__ = ["FusionResult", "filter_covariance0", "run_fusion"]
