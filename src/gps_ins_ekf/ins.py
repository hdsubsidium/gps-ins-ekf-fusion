"""Strapdown INS mechanization for a planar ground vehicle.

State vector (6 elements)::

    x = [ p_x, p_y, v, psi, b_a, b_g ]

    p_x, p_y  world-frame position                       [m]
    v         forward (along-track) speed                 [m/s]
    psi       heading, measured from +x axis              [rad]
    b_a       accelerometer bias                          [m/s^2]
    b_g       gyroscope bias                              [rad/s]

The vehicle is modelled as a unicycle: it always moves along its heading, so a
single speed state is enough and the accelerometer only has to measure the
longitudinal specific force.  This is the standard 2D simplification of the
strapdown equations (see e.g. Groves, *Principles of GNSS, Inertial and
Multisensor Integrated Navigation Systems*, and Farrell, *Aided Navigation*).

Continuous-time model::

    p_x_dot = v * cos(psi)
    p_y_dot = v * sin(psi)
    v_dot   = a_m - b_a
    psi_dot = w_m - b_g
    b_a_dot = n_ba
    b_g_dot = n_bg

Discrete propagation uses the midpoint form, which is second-order accurate in
``dt`` for constant rotation rate and exactly matches a circular arc when
acceleration is zero.
"""

from __future__ import annotations

import math

import numpy as np

from .mathutils import wrap_angle

# State indices -------------------------------------------------------------
PX = 0
PY = 1
V = 2
PSI = 3
BA = 4
BG = 5
NX = 6

STATE_NAMES = ("px", "py", "v", "psi", "b_a", "b_g")
STATE_UNITS = ("m", "m", "m/s", "rad", "m/s^2", "rad/s")


def mechanize(x, accel: float, gyro: float, dt: float) -> np.ndarray:
    """Propagate the state by ``dt`` seconds using one IMU sample.

    Parameters
    ----------
    x : array_like, shape (6,)
        Current state.
    accel : float
        Measured longitudinal specific force [m/s^2].
    gyro : float
        Measured yaw rate [rad/s].
    dt : float
        Sampling interval [s].

    The position increment is evaluated at the mid-step heading, which makes the
    result exact for a constant-speed circular turn.
    """
    x = np.asarray(x, dtype=float)
    a = accel - x[BA]
    w = gyro - x[BG]
    psi_mid = x[PSI] + 0.5 * w * dt
    # Distance travelled over the step (constant-acceleration kinematics).
    dist = x[V] * dt + 0.5 * a * dt * dt

    out = np.empty(NX)
    out[PX] = x[PX] + dist * math.cos(psi_mid)
    out[PY] = x[PY] + dist * math.sin(psi_mid)
    out[V] = x[V] + a * dt
    out[PSI] = wrap_angle(x[PSI] + w * dt)
    out[BA] = x[BA]
    out[BG] = x[BG]
    return out


def state_jacobian(x, accel: float, gyro: float, dt: float) -> np.ndarray:
    """Jacobian ``F = d f / d x`` of :func:`mechanize` at ``x``.

    Deriving this by hand (rather than differencing the model numerically) keeps
    the filter fast and lets the test-suite check it against finite differences.
    """
    x = np.asarray(x, dtype=float)
    a = accel - x[BA]
    w = gyro - x[BG]
    psi_mid = x[PSI] + 0.5 * w * dt
    dist = x[V] * dt + 0.5 * a * dt * dt

    ca = math.cos(psi_mid)
    sa = math.sin(psi_mid)

    F = np.eye(NX)
    # d(px,py)/d(v, psi, b_a, b_g)
    F[PX, V] = dt * ca
    F[PX, PSI] = -dist * sa
    F[PX, BA] = -0.5 * dt * dt * ca
    F[PX, BG] = 0.5 * dist * dt * sa

    F[PY, V] = dt * sa
    F[PY, PSI] = dist * ca
    F[PY, BA] = -0.5 * dt * dt * sa
    F[PY, BG] = -0.5 * dist * dt * ca

    # d v / d(b_a) and d psi / d(b_g)
    F[V, BA] = -dt
    F[PSI, BG] = -dt
    return F


def noise_jacobian(x, accel: float, gyro: float, dt: float) -> np.ndarray:
    """Jacobian ``B = d f / d[u_a, u_w]`` w.r.t. the IMU measurement noise.

    Used to map per-sample measurement noise straight into process noise, so the
    filter's ``Q`` describes exactly the perturbation the propagation equation
    receives -- no hand-tuned magic numbers.
    """
    x = np.asarray(x, dtype=float)
    a = accel - x[BA]
    w = gyro - x[BG]
    psi_mid = x[PSI] + 0.5 * w * dt
    dist = x[V] * dt + 0.5 * a * dt * dt

    ca = math.cos(psi_mid)
    sa = math.sin(psi_mid)

    B = np.zeros((NX, 2))
    B[PX, 0] = 0.5 * dt * dt * ca
    B[PX, 1] = -0.5 * dist * dt * sa
    B[PY, 0] = 0.5 * dt * dt * sa
    B[PY, 1] = 0.5 * dist * dt * ca
    B[V, 0] = dt
    B[PSI, 1] = dt
    return B


def process_noise(
    x,
    accel: float,
    gyro: float,
    dt: float,
    sigma_accel: float,
    sigma_gyro: float,
    sigma_accel_bias_rw: float,
    sigma_gyro_bias_rw: float,
    scale: float = 1.0,
) -> np.ndarray:
    """Discrete process noise covariance ``Q`` for one propagation step.

    ``sigma_accel`` / ``sigma_gyro`` are per-sample standard deviations at the IMU
    rate.  Their contribution is pushed through :func:`noise_jacobian`; the bias
    random walks add a diagonal term ``sigma_rw^2 * dt``.  ``scale`` > 1 inflates
    ``Q`` to model an over-confident (mismatched) noise assumption.
    """
    B = noise_jacobian(x, accel, gyro, dt)
    q_meas = B @ np.diag([sigma_accel**2, sigma_gyro**2]) @ B.T

    Q = q_meas
    Q[BA, BA] += sigma_accel_bias_rw**2 * dt
    Q[BG, BG] += sigma_gyro_bias_rw**2 * dt
    return scale * Q


def propagate_covariance(P: np.ndarray, F: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """``P' = F P F^T + Q``, symmetrised to fight round-off drift."""
    P_new = F @ P @ F.T + Q
    return 0.5 * (P_new + P_new.T)


class DeadReckoner:
    """Pure inertial propagation: no absolute aiding, no covariance.

    This is the baseline the filter has to beat.  Because the IMU bias is never
    observed, the error grows without bound -- slowly at first, then along a
    parabola as the integrated heading drift turns into a velocity error.
    """

    def __init__(self, initial_state, integrator=None):
        self.x = np.asarray(initial_state, dtype=float).copy()
        self._step = integrator or mechanize

    def step(self, accel: float, gyro: float, dt: float) -> np.ndarray:
        self.x = self._step(self.x, accel, gyro, dt)
        return self.x
