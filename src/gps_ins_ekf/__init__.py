"""Loosely-coupled GPS/INS sensor fusion in 2D with an Extended Kalman Filter.

The package simulates a planar vehicle driven by a longitudinal accelerometer and
a yaw-rate gyro, and fuses those inertial measurements with absolute position
fixes from a GPS receiver.
"""

from .config import SimConfig
from .ekf import EKFIns
from .ins import NX, mechanize, state_jacobian, noise_jacobian
from .simulate import SimResult, simulate

__all__ = [
    "EKFIns",
    "NX",
    "SimConfig",
    "SimResult",
    "mechanize",
    "noise_jacobian",
    "simulate",
    "state_jacobian",
]

__version__ = "0.1.0"
