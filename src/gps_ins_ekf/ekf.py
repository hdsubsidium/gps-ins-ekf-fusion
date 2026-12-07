"""Extended Kalman filter for loosely-coupled GPS/INS fusion.

The filter propagates the 6-state INS model at the IMU rate and applies an
absolute position update whenever a GPS fix arrives.  "Loosely coupled" means
the GPS receiver is treated as a black box that already solved its own
navigation problem: we consume positions, not raw pseudoranges.
"""

from __future__ import annotations

import numpy as np

from .ins import (
    NX,
    PSI,
    mechanize,
    process_noise,
    propagate_covariance,
    state_jacobian,
)
from .mathutils import wrap_angle

# GPS observes world position only.
H_GPS = np.zeros((2, NX))
H_GPS[0, 0] = 1.0
H_GPS[1, 1] = 1.0


class EKFIns:
    """Error-state-free (total-state) EKF over the 6-element INS state.

    Parameters
    ----------
    x0 : array_like, shape (6,)
        Initial state estimate.  Heading is wrapped into [-pi, pi).
    P0 : array_like, shape (6, 6)
        Initial state covariance -- the filter's honest uncertainty about ``x0``.
    """

    def __init__(
        self,
        x0,
        P0,
        sigma_accel: float,
        sigma_gyro: float,
        sigma_accel_bias_rw: float,
        sigma_gyro_bias_rw: float,
        gps_sigma: float,
        q_scale: float = 1.0,
    ) -> None:
        x0_arr = np.asarray(x0, dtype=float)
        if x0_arr.shape != (NX,):
            raise ValueError(f"x0 must have shape ({NX},), got {x0_arr.shape}")
        P0_arr = np.asarray(P0, dtype=float)
        if P0_arr.shape != (NX, NX):
            raise ValueError(f"P0 must have shape ({NX}, {NX}), got {P0_arr.shape}")
        if gps_sigma < 0.0:
            raise ValueError(f"gps_sigma must be non-negative, got {gps_sigma:g}")
        if q_scale <= 0.0:
            raise ValueError(f"q_scale must be positive, got {q_scale:g}")

        self.x = x0_arr.copy()
        self.x[PSI] = wrap_angle(self.x[PSI])
        self.P = 0.5 * (P0_arr + P0_arr.T)

        self.sigma_accel = sigma_accel
        self.sigma_gyro = sigma_gyro
        self.sigma_accel_bias_rw = sigma_accel_bias_rw
        self.sigma_gyro_bias_rw = sigma_gyro_bias_rw
        self.q_scale = q_scale

        # Isotropic, uncorrelated GPS error in both horizontal axes.
        self.R_gps = np.eye(2) * gps_sigma**2

        # Diagnostics filled in by the update step.
        self.last_nis: float | None = None
        self.n_updates = 0

    # -- propagation ------------------------------------------------------
    def predict(self, accel: float, gyro: float, dt: float) -> None:
        """Advance the state and covariance by one IMU sample."""
        if dt < 0.0:
            raise ValueError(f"dt must be non-negative, got {dt:g}")
        F = state_jacobian(self.x, accel, gyro, dt)
        Q = process_noise(
            self.x,
            accel,
            gyro,
            dt,
            sigma_accel=self.sigma_accel,
            sigma_gyro=self.sigma_gyro,
            sigma_accel_bias_rw=self.sigma_accel_bias_rw,
            sigma_gyro_bias_rw=self.sigma_gyro_bias_rw,
            scale=self.q_scale,
        )
        # Propagate the mean with the same nonlinear model the Jacobian came from.
        self.x = mechanize(self.x, accel, gyro, dt)
        self.P = propagate_covariance(self.P, F, Q)

    # -- measurement update ----------------------------------------------
    def update_gps(self, z, R=None) -> float:
        """Fuse one absolute position fix.  Returns the normalised innovation
        squared (NIS), a scalar chi-square(2) consistency statistic."""
        z = np.asarray(z, dtype=float).reshape(2)
        if R is None:
            R = self.R_gps
        else:
            R = np.asarray(R, dtype=float)
            if R.shape != (2, 2):
                raise ValueError(f"R must have shape (2, 2), got {R.shape}")

        # H selects the first two states, so P H^T is simply the first two
        # columns and H P H^T is the leading 2x2 block.
        PHt = self.P[:, :2]
        S = self.P[:2, :2] + R

        # K = P H^T S^-1, solved rather than inverted for numerical comfort.
        K = np.linalg.solve(S, PHt.T).T

        innovation = z - self.x[:2]
        self.x = self.x + K @ innovation
        self.x[PSI] = wrap_angle(self.x[PSI])

        # Joseph form keeps P symmetric positive definite even after thousands
        # of updates; the short (I - KH) form does not guarantee that.
        IKH = np.eye(NX)
        IKH[:, :2] -= K
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        self.P = 0.5 * (self.P + self.P.T)

        nis = float(innovation @ np.linalg.solve(S, innovation))
        self.last_nis = nis
        self.n_updates += 1
        return nis

    # -- convenience ------------------------------------------------------
    @property
    def position(self) -> np.ndarray:
        return self.x[:2]

    @property
    def position_sigma(self) -> np.ndarray:
        """Per-axis 1-sigma position uncertainty [m]."""
        return np.sqrt(np.clip(np.diag(self.P)[:2], 0.0, None))

    @property
    def position_cov(self) -> np.ndarray:
        return self.P[:2, :2]

    def state_sigma(self) -> np.ndarray:
        """Per-state 1-sigma uncertainty, same ordering as the state vector."""
        return np.sqrt(np.clip(np.diag(self.P), 0.0, None))


def initial_covariance(sigma_pos, sigma_vel, sigma_heading, sigma_ba, sigma_bg):
    """Diagonal initial covariance from per-state standard deviations."""
    return np.diag(
        [sigma_pos**2, sigma_pos**2, sigma_vel**2, sigma_heading**2, sigma_ba**2, sigma_bg**2]
    )
