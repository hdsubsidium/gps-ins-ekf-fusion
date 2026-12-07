"""Command line demo: simulate a drive, fuse GPS + IMU, print metrics, save plots."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import metrics as M
from .config import SimConfig
from .plots import save_all
from .runner import run_fusion


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gps-ins-ekf",
        description=(
            "Loosely-coupled GPS/INS fusion in 2D with an Extended Kalman Filter. "
            "Simulates a drive, runs dead reckoning and the EKF on identical data "
            "and reports the resulting errors."
        ),
    )
    p.add_argument("--duration", type=float, default=120.0, help="run length in seconds")
    p.add_argument("--seed", type=int, default=7, help="random seed for the scenario")
    p.add_argument("--out", type=Path, default=Path("docs"), help="directory for PNG output")
    p.add_argument("--no-plots", action="store_true", help="skip rendering figures")
    p.add_argument(
        "--no-outage",
        action="store_true",
        help="keep GPS available for the whole run",
    )
    p.add_argument(
        "--q-scale",
        type=float,
        default=1.0,
        help="inflate the filter's process noise (1.0 = use the true noise level)",
    )
    p.add_argument("--quiet", action="store_true", help="only print the metrics table")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.duration <= 0:
        print("error: --duration must be positive", file=sys.stderr)
        return 2
    if args.q_scale <= 0:
        print("error: --q-scale must be positive", file=sys.stderr)
        return 2

    # The outage window scales with the run so short demos stay valid.
    outage = None
    if not args.no_outage:
        outage = (0.375 * args.duration, 0.625 * args.duration)

    cfg = SimConfig(
        duration_s=args.duration,
        seed=args.seed,
        gps_outage=outage,
        q_scale=args.q_scale,
    )

    t0 = time.perf_counter()
    result = run_fusion(cfg)
    elapsed = time.perf_counter() - t0

    if not args.quiet:
        print("gps-ins-ekf-fusion -- loosely-coupled GPS/INS EKF (2D)")
        print("-" * 58)
    rows = M.summary_table(result)
    width = max(len(k) for k, _ in rows)
    for key, value in rows:
        print(f"{key:<{width}}  {value:>22}")
    print("-" * 58)
    print(f"processing time: {elapsed:.2f} s for {result.sim.n_steps} IMU samples")

    if not args.no_plots:
        paths = save_all(result, args.out)
        print("figures written to:")
        for p in paths:
            print(f"  {p}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
