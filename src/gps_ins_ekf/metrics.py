"""Error metrics and statistical consistency checks."""

from __future__ import annotations

import math

import numpy as np

from .mathutils import wrap_angle_array

# Two-sided 95 % bounds of the chi-square distribution, used to judge whether a
# filtered estimate is statistically honest (NEES / NIS tests).
CHI2_95 = {
    1: (0.00098, 5.02389),
    2: (0.05064, 5.99146),
    3: (0.21580, 9.34840),
    4: (0.48442, 11.14329),
    5: (0.83121, 12.83250),
    6: (1.23734, 14.44938),
}


def rmse(error: np.ndarray) -> float:
    """Root-mean-square of an error array."""
    error = np.asarray(error, dtype=float)
    return float(np.sqrt(np.mean(error**2)))


def position_error(est: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Horizontal error magnitude [m] at every sample. ``est``/``truth`` are (T,>=2)."""
    return np.linalg.norm(np.asarray(est)[:, :2] - np.asarray(truth)[:, :2], axis=1)


def axis_errors(est: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Signed per-axis position errors ``(e_x, e_y)`` in metres."""
    d = np.asarray(est)[:, :2] - np.asarray(truth)[:, :2]
    return d[:, 0], d[:, 1]


def heading_error(est: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Signed heading error [rad] on [-pi, pi)."""
    return wrap_angle_array(np.asarray(est)[:, 3] - np.asarray(truth)[:, 3])


def speed_error(est: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Signed speed error [m/s]."""
    return np.asarray(est)[:, 2] - np.asarray(truth)[:, 2]


def position_nees(error_xy: np.ndarray, cov_xy: np.ndarray) -> np.ndarray:
    """Normalised estimation error squared for a 2-D position error.

    ``NEES = e^T P^-1 e`` with ``e`` a 2-vector and ``P`` its 2x2 covariance.
    Under a consistent filter and Gaussian errors, ``E[NEES] = 2``.
    """
    error_xy = np.asarray(error_xy, dtype=float)
    cov_xy = np.asarray(cov_xy, dtype=float)
    solved = np.linalg.solve(cov_xy, error_xy[..., None])[..., 0]
    return np.sum(error_xy * solved, axis=1)


def nees_from_history(
    est: np.ndarray, truth: np.ndarray, sigmas: np.ndarray, pos_cov: np.ndarray | None = None
) -> np.ndarray:
    """NEES of the horizontal position error over a whole run.

    Uses the exact 2x2 covariance block when ``pos_cov`` (T, 2, 2) is supplied;
    otherwise falls back to the diagonal approximation from the per-state sigmas.
    """
    e = np.asarray(est)[:, :2] - np.asarray(truth)[:, :2]
    if pos_cov is not None:
        return position_nees(e, pos_cov)
    var = np.asarray(sigmas)[:, :2] ** 2
    return np.sum(e**2 / var, axis=1)


def normalized_nees(nees: np.ndarray, dof: int) -> float:
    """Average NEES divided by its degrees of freedom: consistent ~ 1.0."""
    return float(np.mean(np.asarray(nees, dtype=float)) / dof)


def consistency_interval(dof: int) -> tuple[float, float]:
    """Two-sided 95 % chi-square interval for a ``dof``-dimensional estimate."""
    return CHI2_95[dof]


def fraction_within(nees: np.ndarray, bounds: tuple[float, float]) -> float:
    """Share of samples whose NEES falls inside ``bounds``."""
    nees = np.asarray(nees, dtype=float)
    lo, hi = bounds
    return float(np.mean((nees >= lo) & (nees <= hi)))


def summary_table(result) -> list[tuple[str, str]]:
    """Human-readable metric table for the CLI and the README."""
    truth = result.truth
    t = result.t
    cfg = result.cfg

    dr_err = position_error(result.dr, truth)
    ekf_err = position_error(result.ekf, truth)
    ekf_nees = nees_from_history(
        result.ekf, truth, result.ekf_sigma, result.ekf_pos_cov
    )
    dof = 2

    dr_rmse = rmse(dr_err)
    ekf_rmse = rmse(ekf_err)
    reduction = (
        f"{100.0 * (1.0 - ekf_rmse / dr_rmse):.1f} %"
        if dr_rmse > 0.0
        else "n/a"
    )
    mean_nis = (
        f"{np.mean(result.nis):.2f} (ideal 2)"
        if result.nis.size > 0
        else "n/a"
    )

    rows = [
        ("duration", f"{cfg.duration_s:.0f} s"),
        ("IMU / GPS rate", f"{cfg.imu_rate_hz:.0f} Hz / {cfg.gps_rate_hz:.0f} Hz"),
        ("GPS fixes used", f"{result.sim.n_gps:d}"),
        ("dead-reckoning position RMSE", f"{dr_rmse:.2f} m"),
        ("EKF position RMSE", f"{ekf_rmse:.2f} m"),
        ("error reduction", reduction),
        ("DR final position error", f"{dr_err[-1]:.2f} m"),
        ("EKF final position error", f"{ekf_err[-1]:.2f} m"),
        ("EKF speed RMSE", f"{rmse(speed_error(result.ekf, truth)):.3f} m/s"),
        (
            "EKF heading RMSE",
            f"{math.degrees(rmse(heading_error(result.ekf, truth))):.2f} deg",
        ),
        ("EKF accel-bias final error", f"{result.ekf[-1, 4] - truth[-1, 4]:+.4f} m/s^2"),
        ("EKF gyro-bias final error", f"{result.ekf[-1, 5] - truth[-1, 5]:+.1e} rad/s"),
        ("mean position NEES", f"{np.mean(ekf_nees):.2f} (ideal {dof})"),
        (
            "NEES inside 95% band",
            f"{100.0 * fraction_within(ekf_nees, consistency_interval(dof)):.1f} %",
        ),
        ("mean NIS per fix", mean_nis),
        ("samples processed", f"{t.size:d}"),
    ]
    return rows


__all__ = [
    "CHI2_95",
    "axis_errors",
    "consistency_interval",
    "fraction_within",
    "heading_error",
    "normalized_nees",
    "nees_from_history",
    "position_error",
    "position_nees",
    "rmse",
    "speed_error",
    "summary_table",
]
