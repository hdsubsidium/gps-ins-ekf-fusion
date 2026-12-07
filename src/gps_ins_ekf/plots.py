"""Figures for the README.  Everything is rendered with the non-interactive Agg
backend so the CLI works on a headless CI runner as well as a laptop.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # must happen before pyplot is imported

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import metrics as M  # noqa: E402

# Palette -------------------------------------------------------------------
C_TRUTH = "#9e9e9e"
C_EKF = "#1565c0"
C_DR = "#c62828"
C_GPS = "#7d7d7d"
C_BOUND = "#1565c0"
C_OUTAGE = "#bdbdbd"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 1.4,
        }
    )


def _shade_outage(ax, outage, label: bool = True) -> None:
    if outage is None:
        return
    t0, t1 = outage
    ax.axvspan(t0, t1, color=C_OUTAGE, alpha=0.35, lw=0, zorder=0,
               label="GPS outage" if label else None)


def _finish(fig, path: Path) -> Path:
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def _padded_extent(xy: np.ndarray, pad: float = 0.06) -> tuple[float, float, float, float]:
    """Axis limits around a path with a relative margin, kept square."""
    lo = xy.min(axis=0)
    hi = xy.max(axis=0)
    span = float(max(hi - lo))
    if span == 0.0:
        span = 1.0
    margin = pad * span
    cx, cy = (lo + hi) / 2.0
    half = span / 2.0 + margin
    return cx - half, cx + half, cy - half, cy + half


def run_duration(sim) -> float:
    """Actual simulated length [s], read from the dense truth time base."""
    return float(sim.t_dense[-1])


def outage_segment(sim) -> np.ndarray:
    """Dense truth points inside the GPS outage window (empty if none)."""
    if sim.gps_outage is None:
        return np.empty((0, 2))
    t0, t1 = sim.gps_outage
    lo = int(np.searchsorted(sim.t_dense, t0))
    hi = int(np.searchsorted(sim.t_dense, t1))
    return sim.path_dense[lo:hi]


# ---------------------------------------------------------------------------
def plot_trajectory(result, path: Path) -> Path:
    """Left: the route as estimated.  Right: the same drive, seen at the scale
    of what pure dead reckoning does to it (about a kilometre of drift).

    The two panels deliberately use different extents: panel (a) is framed on the
    network of roads, panel (b) on the drift, so the ground truth collapses to a
    small blob.  That contrast is the point of the figure.
    """
    _style()
    sim = result.sim
    truth = sim.path_dense
    ekf = result.ekf
    dr = result.dr

    x0, x1, y0, y1 = _padded_extent(truth[:, :2])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 5.2))

    # --- (a) route scale ---------------------------------------------------
    ax1.plot(truth[:, 0], truth[:, 1], color=C_TRUTH, lw=3.4, alpha=0.9,
             solid_capstyle="round", label="ground truth")
    ax1.plot(ekf[:, 0], ekf[:, 1], color=C_EKF, lw=1.1, label="EKF (GPS + IMU)")
    ax1.scatter(sim.gps_z[:, 0], sim.gps_z[:, 1], s=10, color=C_GPS, alpha=0.8,
                zorder=3, label=f"GPS fixes ({sim.n_gps})")
    ax1.set_aspect("equal")
    ax1.set_xlim(x0, x1)
    ax1.set_ylim(y0, y1)
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_title("(a) route scale: the estimate sits on the truth")
    ax1.legend(loc="center", framealpha=1.0, frameon=True, edgecolor="0.85")

    if sim.gps_outage is not None:
        t0, t1 = sim.gps_outage
        # ``result.t`` is the 100 Hz IMU base; ``path_dense`` is sampled at the
        # 1 kHz truth rate.  Search the matching base or the segment is drawn
        # ten times too early.
        seg = outage_segment(sim)
        if seg.size:
            ax1.plot(seg[:, 0], seg[:, 1], color="#111111", lw=1.8, alpha=0.55, ls=":")
            ax1.annotate(
                f"GPS outage {t0:.0f}-{t1:.0f} s\nEKF holds to a few metres",
                xy=tuple(seg[len(seg) // 2]),
                xytext=(-52, -62),
                textcoords="offset points",
                fontsize=8,
                color="#222222",
                arrowprops=dict(arrowstyle="->", color="#555555", lw=0.8),
            )

    # --- (b) drift scale ---------------------------------------------------
    big = _padded_extent(np.vstack([dr[:, :2], truth[:, :2]]), pad=0.08)
    ax2.plot(truth[:, 0], truth[:, 1], color=C_TRUTH, lw=3.0, alpha=0.9,
             solid_capstyle="round", label="ground truth")
    ax2.plot(dr[:, 0], dr[:, 1], color=C_DR, lw=1.2, ls="--", label="dead reckoning (IMU only)")
    ax2.set_aspect("equal")
    ax2.set_xlim(big[0], big[1])
    ax2.set_ylim(big[2], big[3])
    ax2.set_xlabel("x [m]")
    ax2.set_title("(b) drift scale: the same drive, unaided IMU")
    ax2.legend(loc="upper left")

    end_err = float(np.linalg.norm(dr[-1, :2] - result.truth[-1, :2]))
    duration = run_duration(sim)
    ax2.annotate(
        f"{end_err:.0f} m off after {duration:.0f} s",
        xy=tuple(dr[-1, :2]),
        xytext=(-96, 10),
        textcoords="offset points",
        fontsize=8,
        color=C_DR,
        arrowprops=dict(arrowstyle="->", color=C_DR, lw=0.9),
    )
    centre = truth[:, :2].mean(axis=0)
    ax2.annotate(
        "true route",
        xy=tuple(centre),
        xytext=(20, -18),
        textcoords="offset points",
        fontsize=8,
        color="#444444",
        arrowprops=dict(arrowstyle="->", color="#777777", lw=0.8),
    )

    fig.suptitle(
        f"Trajectory: 6-state loosely-coupled GPS/INS EKF over a {run_duration(sim):.0f} s drive",
        y=1.02,
    )
    return _finish(fig, path)


# ---------------------------------------------------------------------------
def plot_position_error(result, path: Path) -> Path:
    """Per-axis error inside its 3-sigma bound, and the error magnitude on a log scale."""
    _style()
    t = result.t
    truth = result.truth
    ex, ey = M.axis_errors(result.ekf, truth)
    dr_err = M.position_error(result.dr, truth)
    ekf_err = M.position_error(result.ekf, truth)
    sx = result.ekf_sigma[:, 0]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.6), sharex=True)

    _shade_outage(ax1, result.sim.gps_outage)
    ax1.fill_between(t, -3 * sx, 3 * sx, color=C_BOUND, alpha=0.18, lw=0,
                     label=r"EKF $\pm3\sigma$ (x-axis)")
    ax1.plot(t, ex, color=C_EKF, lw=1.0, label=r"EKF error $e_x$")
    ax1.plot(t, ey, color="#2e7d32", lw=1.0, label=r"EKF error $e_y$")
    ax1.axhline(0, color="0.4", lw=0.7)
    ax1.set_ylabel("position error [m]")
    ax1.set_title(r"Per-axis error with the filter's $\pm3\sigma$ bound "
                  r"(a consistent Gaussian filter keeps ~99.7 % of samples inside)")
    ax1.set_ylim(*_limit_for(np.concatenate([ex, ey, -3 * sx, 3 * sx]), pad=0.12))
    ax1.legend(loc="lower left", ncol=3)

    _shade_outage(ax2, result.sim.gps_outage, label=False)
    ax2.semilogy(t, np.maximum(dr_err, 1e-2), color=C_DR, lw=1.2, ls="--", label="dead reckoning")
    ax2.semilogy(t, np.maximum(ekf_err, 1e-2), color=C_EKF, lw=1.2, label="EKF")
    ax2.axhline(result.cfg.gps_sigma, color=C_GPS, lw=0.8, ls=":", label=r"GPS $1\sigma$")
    ax2.set_ylim(0.1, None)
    ax2.set_xlabel("time [s]")
    ax2.set_ylabel("horizontal error [m] (log)")
    ax2.set_title("Horizontal position error: fusion stays near the GPS noise level, "
                  "dead reckoning does not")
    ax2.legend(loc="upper left", ncol=3)

    return _finish(fig, path)


def _limit_for(values: np.ndarray, pad: float = 0.1) -> tuple[float, float]:
    lo = float(np.min(values))
    hi = float(np.max(values))
    span = hi - lo
    if span == 0.0:
        margin = max(abs(lo) * pad, 1e-3)
        return lo - margin, hi + margin
    return lo - pad * span, hi + pad * span


# ---------------------------------------------------------------------------
def plot_velocity_heading(result, path: Path) -> Path:
    """Speed and heading errors against their covariance-derived bounds."""
    _style()
    t = result.t
    truth = result.truth
    ev = M.speed_error(result.ekf, truth)
    eh = np.degrees(M.heading_error(result.ekf, truth))
    sv = result.ekf_sigma[:, 2]
    sh = np.degrees(result.ekf_sigma[:, 3])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.2), sharex=True)

    _shade_outage(ax1, result.sim.gps_outage)
    ax1.fill_between(t, -3 * sv, 3 * sv, color=C_BOUND, alpha=0.18, lw=0, label=r"$\pm3\sigma$")
    ax1.plot(t, ev, color=C_EKF, lw=1.0, label="EKF speed error")
    ax1.axhline(0, color="0.4", lw=0.7)
    ax1.set_ylabel("speed error [m/s]")
    ax1.set_title("Along-track speed error (the accelerometer bias shows up here first)")
    ax1.set_ylim(*_limit_for(np.concatenate([ev, -3 * sv, 3 * sv])))
    ax1.legend(loc="upper right", ncol=2)

    _shade_outage(ax2, result.sim.gps_outage, label=False)
    ax2.fill_between(t, -3 * sh, 3 * sh, color=C_BOUND, alpha=0.18, lw=0)
    ax2.plot(t, eh, color="#6a1b9a", lw=1.0, label="EKF heading error")
    ax2.axhline(0, color="0.4", lw=0.7)
    ax2.set_xlabel("time [s]")
    ax2.set_ylabel("heading error [deg]")
    ax2.set_title(r"Heading error: slowly observable through position fixes, "
                  r"uncertainty grows while GPS is absent")
    ax2.set_ylim(*_limit_for(np.concatenate([eh, -3 * sh, 3 * sh])))
    ax2.legend(loc="upper right")

    return _finish(fig, path)


# ---------------------------------------------------------------------------
def plot_biases(result, path: Path) -> Path:
    """Bias estimates against the true (random-walk) bias values."""
    _style()
    t = result.t
    truth = result.truth

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.4, 6.0), sharex=True)

    for ax, idx, label, unit, color in (
        (ax1, 4, "accelerometer bias", r"m/s$^2$", "#ef6c00"),
        (ax2, 5, "gyroscope bias", "rad/s", "#00838f"),
    ):
        s = result.ekf_sigma[:, idx]
        _shade_outage(ax, result.sim.gps_outage, label=(idx == 4))
        ax.fill_between(t, result.ekf[:, idx] - 3 * s, result.ekf[:, idx] + 3 * s,
                        color=color, alpha=0.18, lw=0, label=r"EKF $\pm3\sigma$")
        ax.plot(t, truth[:, idx], color="#111111", lw=1.0, ls="--", label="true bias")
        ax.plot(t, result.ekf[:, idx], color=color, lw=1.3, label="EKF estimate")
        ax.set_ylabel(f"{label} [{unit}]")
        ax.set_title(f"{label.capitalize()}: estimated from GPS residuals, not measured directly")
        ax.legend(loc="upper right", ncol=2)

    ax2.set_xlabel("time [s]")
    return _finish(fig, path)


# ---------------------------------------------------------------------------
def plot_consistency(result, path: Path) -> Path:
    """NEES of the horizontal position error against its chi-square band."""
    _style()
    nees = M.nees_from_history(
        result.ekf, result.truth, result.ekf_sigma, result.ekf_pos_cov
    )
    lo, hi = M.consistency_interval(2)
    t = result.t

    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    _shade_outage(ax, result.sim.gps_outage)
    ax.axhspan(lo, hi, color="#90caf9", alpha=0.40, lw=0, label="95 % chi-square band (2 dof)")
    ax.semilogy(t, np.clip(nees, 1e-3, None), color=C_EKF, lw=0.8, alpha=0.75,
                label="position NEES")
    ax.axhline(2.0, color=C_DR, lw=0.9, ls="--", label=r"$E[\mathrm{NEES}] = 2$")
    ax.set_ylim(1e-2, 2e2)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("NEES")
    ax.set_title(
        f"Consistency: mean NEES {np.mean(nees):.2f} (ideal 2.00), "
        f"{100 * M.fraction_within(nees, (lo, hi)):.0f} % of samples inside the 95 % band"
    )
    ax.legend(loc="upper right", ncol=3)
    return _finish(fig, path)


# ---------------------------------------------------------------------------
def save_all(result, outdir: str | Path = "docs") -> list[Path]:
    """Render every figure and return the written paths."""
    outdir = Path(outdir)
    return [
        plot_trajectory(result, outdir / "trajectory.png"),
        plot_position_error(result, outdir / "position_error.png"),
        plot_velocity_heading(result, outdir / "velocity_heading_error.png"),
        plot_biases(result, outdir / "bias_estimates.png"),
        plot_consistency(result, outdir / "consistency.png"),
    ]


__all__ = [
    "plot_biases",
    "plot_consistency",
    "plot_position_error",
    "plot_trajectory",
    "plot_velocity_heading",
    "save_all",
]
