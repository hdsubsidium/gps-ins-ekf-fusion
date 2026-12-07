"""Tests for the CLI and the figure rendering."""

from __future__ import annotations

from pathlib import Path

from gps_ins_ekf.cli import build_parser, main
from gps_ins_ekf.config import SimConfig
from gps_ins_ekf.plots import save_all
from gps_ins_ekf.runner import run_fusion


def test_parser_defaults():
    args = build_parser().parse_args([])
    assert args.duration == 120.0
    assert args.seed == 7
    assert args.out == Path("docs")
    assert args.no_plots is False
    assert args.no_outage is False


def test_cli_prints_a_metric_table(capsys, tmp_path):
    exit_code = main(["--duration", "20", "--no-plots", "--out", str(tmp_path)])
    out = capsys.readouterr().out
    assert exit_code == 0
    assert "EKF position RMSE" in out
    assert "dead-reckoning position RMSE" in out
    assert "mean NIS per fix" in out
    assert "processing time" in out
    assert not list(tmp_path.glob("*.png"))


def test_cli_writes_figures(capsys, tmp_path):
    exit_code = main(["--duration", "20", "--out", str(tmp_path)])
    capsys.readouterr()
    assert exit_code == 0
    produced = sorted(p.name for p in tmp_path.glob("*.png"))
    assert produced == [
        "bias_estimates.png",
        "consistency.png",
        "position_error.png",
        "trajectory.png",
        "velocity_heading_error.png",
    ]
    for p in tmp_path.glob("*.png"):
        assert p.stat().st_size > 5_000


def test_cli_rejects_a_non_positive_duration(capsys):
    assert main(["--duration", "0", "--no-plots"]) == 2
    assert "positive" in capsys.readouterr().err


def test_cli_rejects_a_non_positive_q_scale(capsys):
    assert main(["--duration", "10", "--q-scale", "0", "--no-plots"]) == 2
    assert "positive" in capsys.readouterr().err


def test_cli_handles_short_run_with_no_gps_fixes(capsys):
    assert main(["--duration", "0.5", "--no-plots", "--no-outage"]) == 0
    out = capsys.readouterr().out
    assert "GPS fixes used" in out
    assert "mean NIS per fix" in out
    assert "n/a" in out


def test_cli_runs_without_gps_outage(capsys):
    assert main(["--duration", "20", "--no-plots", "--no-outage", "--quiet"]) == 0
    out = capsys.readouterr().out
    assert "EKF position RMSE" in out


def test_cli_accepts_a_q_scale(capsys):
    assert main(["--duration", "20", "--no-plots", "--q-scale", "9"]) == 0
    capsys.readouterr()


def test_save_all_renders_every_figure(tmp_path):
    result = run_fusion(SimConfig(duration_s=20.0, gps_outage=None))
    paths = save_all(result, tmp_path)
    assert len(paths) == 5
    for p in paths:
        assert p.exists() and p.suffix == ".png" and p.stat().st_size > 5_000


def test_save_all_creates_missing_directories(tmp_path):
    result = run_fusion(SimConfig(duration_s=15.0, gps_outage=None))
    nested = tmp_path / "a" / "b"
    paths = save_all(result, nested)
    assert all(p.parent == nested for p in paths)
    assert all(p.exists() for p in paths)
