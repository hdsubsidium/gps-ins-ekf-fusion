"""Small angle / profile helpers shared by the simulator and the filter."""

from __future__ import annotations

import math

TWO_PI = 2.0 * math.pi


def wrap_angle(angle: float) -> float:
    """Wrap an angle [rad] into [-pi, pi).

    Headings live on a circle, so 3.20 rad and -3.08 rad are neighbours.  Every
    angle that leaves the filter's state vector goes through this function;
    otherwise the linear (vector-space) part of the Kalman machinery would try to
    average 179 deg and -179 deg into 0 deg.
    """
    return (angle + math.pi) % TWO_PI - math.pi


def wrap_angle_array(angles):
    """Vectorised :func:`wrap_angle` for numpy arrays."""
    import numpy as np

    return (np.asarray(angles, dtype=float) + np.pi) % TWO_PI - np.pi


def angle_diff(a: float, b: float) -> float:
    """Shortest signed distance ``a - b`` on the circle, in [-pi, pi)."""
    return wrap_angle(a - b)


def smooth_bump(t: float, t0: float, t1: float, amplitude: float) -> float:
    """A C1-continuous pulse of height ``amplitude`` on ``[t0, t1]``.

    ``amplitude * sin^2(pi * (t - t0) / (t1 - t0))`` is zero *and* flat at both
    edges, which keeps the reference acceleration and yaw rate physically
    plausible (no step changes in specific force).  Its integral over the window
    is ``amplitude * (t1 - t0) / 2``.
    """
    if t <= t0 or t >= t1:
        return 0.0
    phase = math.sin(math.pi * (t - t0) / (t1 - t0))
    return amplitude * phase * phase


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    """Hermite smoothstep: 0 below ``edge0``, 1 above ``edge1``, cubic between."""
    if edge1 <= edge0:  # degenerate window -> step
        return 1.0 if x >= edge1 else 0.0
    u = (x - edge0) / (edge1 - edge0)
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)
