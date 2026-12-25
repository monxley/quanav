"""CLI: simulate, teach-repeat, replay, log-summary, profiles."""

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


def _cmd_teach_repeat(a) -> int:
    from .teach_repeat import TRScenario, monte_carlo, scenario_dict

    sc = TRScenario.from_toml(a.scenario) if a.scenario else TRScenario()
    if a.runs:
        sc.runs = a.runs
    if a.filters:
        sc.filters = a.filters.split(",")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ, res = monte_carlo(sc, processes=a.processes)
    per_run = [{k: ({f: r[k][f] for f in ("final_err", "rmse", "nees_pos", "false_lock", "used")}
                    if isinstance(r[k], dict) else r[k]) for k in r} for r in res]
    doc = {"scenario": scenario_dict(sc), "simulated": True, "summary": summ, "runs": per_run}
    path = out / f"teach_repeat_{sc.name}.json"
    path.write_text(json.dumps(doc, indent=2))
    print(f"{PROJECT_NAME} {__version__} — teach-and-repeat '{sc.name}', {sc.runs} runs (SIMULATED)")
    print(f"{'filter':>8} {'final med, m':>13} {'p90, m':>8} {'>30 m':>6} {'NEES pos':>9} {'NEES psi':>9} "
          f"{'HPD95':>6} {'lock':>5}")
    for k in sc.filters:
        r = summ[k]
        print(f"{k:>8} {r['final_err_median']:>13.1f} {r['final_err_p90']:>8.1f} {r['diverged_frac']:>6.2f} "
              f"{r['nees_pos_mean']:>9.2f} {r['nees_psi_mean']:>9.2f} {r['cover_hpd_95']:>6.2f} "
              f"{r['false_lock_frac']:>5.2f}")
    print("wrote", path)
    return 0


def _cmd_replay(a) -> int:
    from .replay import replay, synthesize_log, write_log

    log_path = a.log
    if a.write_synthetic:
        payload = synthesize_log(a.scenario, seed=a.seed)
        write_log(log_path, payload)
        print("wrote", log_path)
        if a.out is None:
            return 0
    report = replay(log_path, out_dir=a.out or "results/replay", kind=a.filter)
    print(f"{PROJECT_NAME} {__version__} — replay '{report.get('scenario')}' filter={report['filter']} (SIMULATED)")
    print(f"ATE RMSE, m     {report['ate']['rmse_m']:.4f}")
    print(f"RPE trans, m    {report['rpe']['trans_rmse_m']:.4f}")
    print(f"NEES / dim      {report['nees']['mean']:.4f}   (target 1.0)")
    print(f"final err, m    {report['final_pos_err_m']:.4f}")
    for f in report.get("wrote", []):
        print("wrote", f)
    return 0


def _cmd_ml_wind(a) -> int:
    from .ml.bench import main as ml_main

    return ml_main(a.rest)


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
    tr = sub.add_parser("teach-repeat", help="teach-and-repeat Monte Carlo: TT grid filter vs PF vs EKF")
    tr.add_argument("--scenario", help="TOML scenario file (see examples/teach_repeat_*.toml)")
    tr.add_argument("--runs", type=int, help="override number of Monte Carlo runs")
    tr.add_argument("--filters", help="comma list, e.g. tt16,pf2000,ekf,dense")
    tr.add_argument("--processes", type=int, help="worker processes (default: all cores)")
    tr.add_argument("--out", default="results", help="output folder")
    tr.set_defaults(func=_cmd_teach_repeat)
    rp = sub.add_parser("replay", help="deterministic sensor-log replay with ATE / RPE / NEES")
    rp.add_argument("log", help="path to a .qnav.npz log (see quanav.replay)")
    rp.add_argument("--out", default="results/replay", help="folder for report.json and report.md")
    rp.add_argument("--filter", default="riekf", choices=("riekf", "euclidean"),
                    help="riekf (default) or the Euclidean baseline")
    rp.add_argument("--write-synthetic", action="store_true",
                    help="write a synthetic log to <log> before replaying")
    rp.add_argument("--scenario", default="calibrated-home",
                    help="synthetic scenario: calibrated-home | straight-home | survey")
    rp.add_argument("--seed", type=int, default=5, help="synthetic-log seed")
    rp.set_defaults(func=_cmd_replay)
    mw = sub.add_parser("ml-wind", help="passive ML wind / air-velocity benchmark (synthetic; pass options after --)",
                        add_help=False)
    mw.add_argument("rest", nargs=argparse.REMAINDER, help="options of 'python -m quanav.ml' (try -- --help)")
    mw.set_defaults(func=_cmd_ml_wind)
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
