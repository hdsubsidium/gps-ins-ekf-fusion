"""Configuration objects: one place for every number the simulation needs."""

from __future__ import annotations

from dataclasses import dataclass


def _is_integer_multiple(rate: float, base: float) -> bool:
    """True when ``rate`` is (numerically) a whole multiple of ``base``.

    A ratio below one means ``base`` is faster than ``rate``.  That must be
    rejected *here*: rounding it to zero would look like a whole multiple to
    the tolerance below, and the caller would then divide a length by a zero
    stride.
    """
    if rate <= 0.0 or base <= 0.0:
        return False
    ratio = rate / base
    if ratio < 1.0:
        return False
    return abs(ratio - round(ratio)) <= 1e-9 * max(1.0, abs(ratio))


@dataclass(frozen=True)
class SimConfig:
    """Parameters of the synthetic GPS/INS scenario.

    Defaults describe a cheap MEMS-grade IMU (large white noise, visible biases)
    and a standalone GPS receiver, over a 120 s drive with a 30 s satellite
    outage.  All noise figures are *per sample* at the stated rate.
    """

    duration_s: float = 120.0
    truth_rate_hz: float = 1000.0
    imu_rate_hz: float = 100.0
    gps_rate_hz: float = 1.0

    # --- IMU error model -------------------------------------------------
    sigma_accel: float = 0.05  # m/s^2, white noise per sample at imu_rate
    sigma_gyro: float = 0.006  # rad/s, white noise per sample at imu_rate
    accel_bias_true: float = 0.15  # m/s^2, constant part of the true bias
    gyro_bias_true: float = 0.012  # rad/s, constant part of the true bias
    sigma_accel_bias_rw: float = 2.0e-4  # m/s^2/sqrt(s)
    sigma_gyro_bias_rw: float = 2.0e-5  # rad/s/sqrt(s)

    # --- GPS error model -------------------------------------------------
    gps_sigma: float = 3.0  # m, per axis
    gps_outage: tuple[float, float] | None = (45.0, 75.0)

    # --- Filter tuning ---------------------------------------------------
    # Inflating Q is the standard crude defence against a model that is too
    # optimistic; 1.0 means "the filter is told the truth about the noise".
    q_scale: float = 1.0
    # Standard deviations of the initial state error (filter belief).
    init_sigma_pos: float = 5.0  # m
    init_sigma_vel: float = 0.6  # m/s
    init_sigma_heading: float = 0.035  # rad (~2 deg)
    init_sigma_accel_bias: float = 0.10  # m/s^2
    init_sigma_gyro_bias: float = 0.01  # rad/s

    # --- Scenario --------------------------------------------------------
    initial_speed: float = 12.0  # m/s
    seed: int = 7

    # Velocity / yaw-rate profile: (t_start, t_end, amplitude) triples.  See
    # simulate.py for how they are turned into a trajectory.
    accel_profile: tuple[tuple[float, float, float], ...] = (
        (8.0, 14.0, 1.0),
        (16.0, 22.0, -1.2),
        (28.0, 34.0, 1.4),
        (39.0, 45.0, -1.2),
        (51.0, 57.0, 1.4),
        (62.0, 68.0, -1.4),
        (74.0, 80.0, 1.4),
        (85.0, 91.0, -1.4),
        (104.0, 110.0, 1.2),
    )
    yaw_rate_profile: tuple[tuple[float, float, float], ...] = (
        (16.0, 27.0, 0.2857),
        (39.0, 50.0, 0.2857),
        (62.0, 73.0, 0.2857),
        (85.0, 96.0, 0.2857),
        (108.0, 118.0, -0.15),
    )

    def __post_init__(self) -> None:
        if self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be positive, got {self.duration_s:g}")
        if self.truth_rate_hz <= 0.0 or self.imu_rate_hz <= 0.0 or self.gps_rate_hz <= 0.0:
            raise ValueError("truth, IMU and GPS rates must all be positive")
        # The IMU must be strictly faster than the receiver: the fusion loop
        # consumes one fix per ``imu_rate_hz / gps_rate_hz`` IMU epochs, so an
        # equal or slower IMU leaves that stride undefined (or zero).
        if self.imu_rate_hz <= self.gps_rate_hz:
            raise ValueError(
                f"imu_rate_hz={self.imu_rate_hz:g} must exceed "
                f"gps_rate_hz={self.gps_rate_hz:g}; otherwise there are not "
                "enough IMU epochs between fixes to form a stride"
            )
        if not _is_integer_multiple(self.truth_rate_hz, self.imu_rate_hz):
            raise ValueError(
                f"truth_rate_hz={self.truth_rate_hz:g} must be an integer multiple of "
                f"imu_rate_hz={self.imu_rate_hz:g}"
            )
        # The runner fuses each fix at an IMU epoch.  A fractional ratio would
        # be silently rounded by the buffer stride: 12 Hz GPS on a 50 Hz IMU
        # becomes 12.5 Hz.  Refuse rather than mislabel the data.
        if not _is_integer_multiple(self.imu_rate_hz, self.gps_rate_hz):
            raise ValueError(
                f"imu_rate_hz={self.imu_rate_hz:g} must be an integer multiple of "
                f"gps_rate_hz={self.gps_rate_hz:g}; otherwise the fix cadence is "
                "rounded (12 Hz GPS on a 50 Hz IMU would become 12.5 Hz)"
            )
        if self.q_scale <= 0.0:
            raise ValueError(f"q_scale must be positive, got {self.q_scale:g}")
        for name in (
            "sigma_accel",
            "sigma_gyro",
            "sigma_accel_bias_rw",
            "sigma_gyro_bias_rw",
            "gps_sigma",
            "init_sigma_pos",
            "init_sigma_vel",
            "init_sigma_heading",
            "init_sigma_accel_bias",
            "init_sigma_gyro_bias",
        ):
            val = getattr(self, name)
            if val < 0.0:
                raise ValueError(f"{name} must be non-negative, got {val:g}")
        if self.gps_outage is not None:
            t0, t1 = self.gps_outage
            if not (0.0 <= t0 < t1 <= self.duration_s):
                raise ValueError(
                    f"gps_outage={self.gps_outage} must be an ordered window inside the "
                    f"{self.duration_s:g} s run; pass gps_outage=None for an outage-free run"
                )

    @property
    def imu_dt(self) -> float:
        return 1.0 / self.imu_rate_hz

    @property
    def truth_dt(self) -> float:
        return 1.0 / self.truth_rate_hz

    @property
    def gps_period(self) -> float:
        return 1.0 / self.gps_rate_hz

    @property
    def n_imu_steps(self) -> int:
        """Number of IMU samples the run contains (at least one)."""
        return max(1, int(round(self.duration_s * self.imu_rate_hz)))

    @property
    def has_outage(self) -> bool:
        """True when a GPS outage window is configured."""
        return self.gps_outage is not None

    def gps_visible(self, t: float) -> bool:
        """True when a position fix is available at time ``t``."""
        if self.gps_outage is None:
            return True
        t0, t1 = self.gps_outage
        return not (t0 <= t < t1)
