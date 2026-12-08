"""Command line interface: ``quanav simulate``, ``quanav log-summary``, ``quanav profiles``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from . import PROJECT_NAME, __version__, profiles


def _cmd_simulate(a) -> int:
    from .plots import error_gif, error_plot, trajectory_plot
    from .sim import Scenario, monte_carlo

    sc = Scenario.from_toml(a.scenario) if a.scenario else Scenario()
    if a.runs:
        sc.runs = a.runs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = monte_carlo(sc)
    files = error_plot(res, out) + trajectory_plot(res, out)
    if a.gif:
        files.append(error_gif(res, out))
    checkpoints = [t for t in (60, 300, 600, 900, 1200, 1800, 2700, 3600) if t <= sc.duration_s]
    summary = {
        "scenario": sc.__dict__,
        "simulated": True,
        "median_error_m": {p.key: {str(t): round(float(res.median[p.key][int(t / sc.dt)]), 1)
                                   for t in checkpoints} for p in res.profiles},
        "p90_error_m": {p.key: {str(t): round(float(res.p90[p.key][int(t / sc.dt)]), 1)
                                for t in checkpoints} for p in res.profiles},
        "labels": {p.key: p.label for p in res.profiles},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{PROJECT_NAME} {__version__} — scenario '{sc.name}', {sc.runs} Monte Carlo runs (SIMULATED)")
    print(f"{'t, s':>8} " + " ".join(f"{p.key:>14}" for p in res.profiles))
    for t in checkpoints:
        row = " ".join(f"{summary['median_error_m'][p.key][str(t)]:>14.1f}" for p in res.profiles)
        print(f"{t:>8} {row}")
    for f in files + [out / "summary.json"]:
        print("wrote", f)
    return 0


def _cmd_log_summary(a) -> int:
    from .logs import fit_noise, read_log

    log = read_log(a.log)
    print(f"source: {log.source}")
    print(f"IMU samples: {len(log.imu_t)}  ({log.imu_rate_hz():.1f} Hz)")
    print(f"MAG samples: {len(log.mag_t)}  ({log.mag_rate_hz():.1f} Hz)")
    if a.fit and len(log.imu_t) > 10:
        fit = fit_noise(log)
        print(json.dumps(fit, indent=2))
    return 0


def _cmd_profiles(_a) -> int:
    for key, spec in {**profiles.IMUS, **profiles.MAGS}.items():
        print(f"[{key}] {spec.name}")
        for k, v in spec.sources.items():
            print(f"    {k}: {v}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quanav", description=f"{PROJECT_NAME}: GNSS-denied navigation simulator "
                                 "(research prototype, simulation only, not for flight use)")
    ap.add_argument("--version", action="version", version=f"{PROJECT_NAME} {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="Monte Carlo GNSS-outage comparison")
    s.add_argument("--scenario", help="TOML scenario file (see examples/)")
    s.add_argument("--runs", type=int, help="override number of Monte Carlo runs")
    s.add_argument("--out", default="results", help="output folder")
    s.add_argument("--gif", action="store_true", help="also write an animated GIF")
    s.set_defaults(func=_cmd_simulate)
    lg = sub.add_parser("log-summary", help="read an ArduPilot .bin or PX4 .ulg log (IMU + MAG)")
    lg.add_argument("log")
    lg.add_argument("--fit", action="store_true", help="estimate white-noise densities from a static log")
    lg.set_defaults(func=_cmd_log_summary)
    pr = sub.add_parser("profiles", help="list built-in sensor profiles and their sources")
    pr.set_defaults(func=_cmd_profiles)
    a = ap.parse_args(argv)
    np.set_printoptions(precision=3)
    return a.func(a)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
