"""Regression tests for the figure helpers.

The trajectory figure used to index the 1 kHz dense path with 100 Hz IMU
indices, drawing the wrong segment as the outage, and it hard-coded "120 s".
"""

from __future__ import annotations

import numpy as np
import pytest

from gps_ins_ekf.config import SimConfig
from gps_ins_ekf.plots import outage_segment, run_duration
from gps_ins_ekf.simulate import simulate


@pytest.fixture(scope="module")
def long_sim():
    return simulate(SimConfig(duration_s=120.0, gps_outage=(45.0, 75.0)))


def test_outage_segment_uses_the_dense_time_base(long_sim):
    t0, t1 = long_sim.gps_outage
    seg = outage_segment(long_sim)
    lo = int(np.searchsorted(long_sim.t_dense, t0))
    hi = int(np.searchsorted(long_sim.t_dense, t1))

    assert seg.shape == (hi - lo, 2)
    assert seg.shape[0] == 30_000  # 30 s at the 1 kHz truth rate
    np.testing.assert_array_equal(seg[0], long_sim.path_dense[lo])
    # The buggy IMU-indexed slice started at 4.5 s, not 45 s.
    assert not np.allclose(seg[0], long_sim.path_dense[4500])


def test_outage_segment_is_empty_without_an_outage():
    sim = simulate(SimConfig(duration_s=10.0, gps_outage=None))
    assert outage_segment(sim).shape == (0, 2)


def test_run_duration_reports_the_actual_run_length():
    assert run_duration(simulate(SimConfig(duration_s=60.0, gps_outage=None))) == pytest.approx(
        60.0, abs=0.01
    )
    assert run_duration(simulate(SimConfig(duration_s=20.0, gps_outage=None))) == pytest.approx(
        20.0, abs=0.01
    )
