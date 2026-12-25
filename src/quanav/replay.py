"""Deterministic sensor-log replay with ATE / RPE / NEES reports.

Log format (``.qnav.npz``): arrays ``t``, ``gyro`` (N,3), ``accel`` (N,3),
``mag_yaw`` (N,), ``flow`` (N,3), ``truth_p`` (N,3), ``truth_v`` (N,3),
``truth_R`` (N,3,3), optional biases, plus a JSON metadata blob.

``quanav replay <log>`` writes ``report.json`` and ``report.md``.
The same log always produces the same numbers (no RNG in the filter).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .heading_cal import (
    CalScenario,
    estimate_heading_bias,
    gyro_flow_course,
    home_pattern,
    home_return_benchmark,
)
from .metrics import ate, nees_stats, rpe
from .posegraph import simulate_loop_scenario
from .recovery import RecoveryDetector
from .riekf import EuclideanEKF, RIEKFConfig, RightInvariantEKF
from .se23 import rot_ned_yaw, wrap_pi, yaw_of

LOG_VERSION = 1


def write_log(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {k: payload[k] for k in payload if k in ("version", "seed", "scenario", "dt", "simulated")}
    arrays = {k: np.asarray(v) for k, v in payload.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(path, meta=json.dumps(meta), **arrays)
    return path


def read_log(path: str | Path) -> dict:
    path = Path(path)
    raw = np.load(path, allow_pickle=False)
    meta = json.loads(str(raw["meta"]))
    out = dict(meta)
    for k in raw.files:
        if k != "meta":
            out[k] = raw[k]
    return out


def synthesize_log(scenario: str = "calibrated-home", seed: int = 5,
                   duration_s: float | None = None) -> dict:
    """Build a deterministic synthetic flight log with ground truth."""
    if scenario in ("calibrated-home", "straight-home"):
        sc = CalScenario(seed=seed)
        traj = home_pattern(scenario == "calibrated-home", sc)
    elif scenario == "survey":
        traj = _survey_3d(duration_s or 80.0, seed)
        sc = CalScenario(seed=seed)
    else:
        raise ValueError(f"unknown synthetic scenario: {scenario}")
    rng = np.random.default_rng(seed)
    n = len(traj["t"])
    dt = float(traj["t"][1] - traj["t"][0])
    bpsi = math.radians(sc.heading_bias_deg)
    bg = np.array([0.0, 0.0, math.radians(sc.gyro_bias_deg_s)])
    ba = np.array([0.02, -0.01, 0.015])
    cfg = RIEKFConfig()
    gyro = traj["gyro"] + bg + rng.normal(0, cfg.gyro_noise / math.sqrt(dt), (n, 3))
    accel = traj["accel"] + ba + rng.normal(0, cfg.accel_noise / math.sqrt(dt), (n, 3))
    mag = np.array([wrap_pi(float(y) + bpsi + rng.normal(0, math.radians(sc.mag_sigma_deg)))
                    for y in traj["yaw"]])
    flow = np.zeros((n, 3))
    truth_R = np.zeros((n, 3, 3))
    for i in range(n):
        truth_R[i] = rot_ned_yaw(float(traj["yaw"][i]))
        flow[i] = truth_R[i].T @ traj["vel"][i] + rng.normal(0, sc.flow_sigma, 3)
    return {
        "version": LOG_VERSION,
        "seed": seed,
        "scenario": scenario,
        "dt": dt,
        "simulated": True,
        "t": traj["t"],
        "gyro": gyro,
        "accel": accel,
        "mag_yaw": mag,
        "flow": flow,
        "truth_p": traj["pos"],
        "truth_v": traj["vel"],
        "truth_R": truth_R,
        "truth_yaw": traj["yaw"],
        "bg": bg,
        "ba": ba,
        "bpsi": np.array([bpsi]),
    }


def _survey_3d(duration_s: float, seed: int) -> dict:
    dt = 0.05
    n = int(round(duration_s / dt)) + 1
    t = np.arange(n) * dt
    speed = 20.0
    yaw = 0.3 + 0.15 * np.sin(2 * math.pi * t / 25.0)
    yaw_rate = np.gradient(yaw, dt)
    pos = np.zeros((n, 3))
    vel = np.zeros((n, 3))
    gyro = np.zeros((n, 3))
    accel = np.zeros((n, 3))
    pos[0, 2] = -80.0
    for i in range(n):
        R = rot_ned_yaw(float(yaw[i]))
        vel[i] = R @ np.array([speed, 0.0, 0.0])
        gyro[i] = np.array([0.0, 0.0, yaw_rate[i]])
        accel[i] = np.array([0.0, speed * yaw_rate[i], -9.80665])
        if i + 1 < n:
            pos[i + 1] = pos[i] + vel[i] * dt
    _ = seed
    return {"t": t, "pos": pos, "vel": vel, "yaw": yaw, "gyro": gyro, "accel": accel}


def run_filter_on_log(log: dict, kind: str = "riekf") -> dict:
    dt = float(log["dt"])
    n = len(log["t"])
    R0 = log["truth_R"][0]
    yaw0 = yaw_of(R0)
    # first magnetometer sample: yaw + b_ψ; start from that heading with b_ψ = 0
    R0_hat = rot_ned_yaw(float(log["mag_yaw"][0]))
    v0 = log["truth_v"][0] + np.array([0.05, -0.04, 0.0])
    p0 = log["truth_p"][0] + np.array([1.2, -0.8, 0.3])
    _ = yaw0
    cfg = RIEKFConfig()
    if kind == "riekf":
        filt = RightInvariantEKF(cfg, R0_hat, v0, p0)
        if log.get("scenario") == "calibrated-home":
            yaw_g = np.zeros(n)
            for i in range(1, n):
                yaw_g[i] = wrap_pi(yaw_g[i - 1] + float(log["gyro"][i - 1, 2]) * dt)
            course = gyro_flow_course({"t": log["t"]}, log["gyro"], log["flow"], dt)
            # use the calibration portion only (first ~40 % of a home pattern)
            n_cal = max(20, int(0.40 * n))
            est_b = estimate_heading_bias(log["mag_yaw"][:n_cal], course[:n_cal], yaw_g[:n_cal],
                                          two_headings=True)
            filt.update_heading_bias(est_b["bpsi"], sigma=math.radians(0.4))
            filt.R = rot_ned_yaw(wrap_pi(float(log["mag_yaw"][0]) - filt.bpsi))
            filt.P[15, 15] = min(float(filt.P[15, 15]), math.radians(0.5)**2)
    elif kind == "euclidean":
        filt = EuclideanEKF(cfg, R0_hat, v0, p0)
    else:
        raise ValueError(kind)
    est_p = np.zeros((n, 3))
    est_v = np.zeros((n, 3))
    est_yaw = np.zeros(n)
    nees = np.zeros(n)
    est_p[0], est_v[0], est_yaw[0] = filt.p, filt.v, filt.yaw
    bg = log.get("bg", np.zeros(3))
    ba = log.get("ba", np.zeros(3))
    bpsi = float(np.asarray(log.get("bpsi", [0.0])).reshape(-1)[0])
    detector = RecoveryDetector()
    recoveries = 0
    for i in range(1, n):
        filt.predict(log["gyro"][i - 1], log["accel"][i - 1], dt)
        filt.update_heading(float(log["mag_yaw"][i]))
        filt.update_flow_body(log["flow"][i])
        if i % 20 == 0:
            # sparse position aiding from a noisy copy of truth is NOT used;
            # GPS-denied: only heading + flow. Keep the branch for optional keys.
            if "aid_p" in log:
                filt.update_position(log["aid_p"][i])
        if detector.needs_recovery(filt) and i % 40 == 0:
            recoveries += 1
        est_p[i] = filt.p
        est_v[i] = filt.v
        est_yaw[i] = filt.yaw
        nees[i] = filt.nees(log["truth_R"][i], log["truth_v"][i], log["truth_p"][i], bg, ba, bpsi)
    ate_d = ate(est_p, log["truth_p"], align=True)
    rpe_d = rpe(est_p, log["truth_p"], delta=max(1, int(round(1.0 / dt))),
                est_yaw=est_yaw, truth_yaw=log["truth_yaw"])
    return {
        "filter": kind,
        "ate": ate_d,
        "rpe": rpe_d,
        "nees": nees_stats(nees[1:]),
        "final_pos_err_m": float(np.linalg.norm(est_p[-1, :2] - log["truth_p"][-1, :2])),
        "bpsi_hat_deg": math.degrees(filt.bpsi),
        "updates": int(filt.updates),
        "rejected": int(filt.rejected),
        "recovery_triggers": recoveries,
        "est_p": est_p,
        "est_yaw": est_yaw,
        "nees_series": nees,
    }


def replay(path: str | Path, out_dir: str | Path | None = None, kind: str = "riekf") -> dict:
    path = Path(path)
    log = read_log(path)
    result = run_filter_on_log(log, kind=kind)
    report = {
        "simulated": True,
        "log": str(path),
        "scenario": log.get("scenario"),
        "seed": log.get("seed"),
        "filter": kind,
        "ate": result["ate"],
        "rpe": result["rpe"],
        "nees": result["nees"],
        "final_pos_err_m": result["final_pos_err_m"],
        "bpsi_hat_deg": result["bpsi_hat_deg"],
        "updates": result["updates"],
        "rejected": result["rejected"],
        "recovery_triggers": result["recovery_triggers"],
    }
    if out_dir is not None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True))
        (out / "report.md").write_text(_markdown(report))
        report["wrote"] = [str(out / "report.json"), str(out / "report.md")]
    return report


def _markdown(r: dict) -> str:
    a, p, n = r["ate"], r["rpe"], r["nees"]
    lines = [
        "# Quanav replay report (SIMULATED)",
        "",
        f"- log: `{r['log']}`",
        f"- scenario: `{r.get('scenario')}`  seed: `{r.get('seed')}`  filter: `{r['filter']}`",
        "",
        "| metric | value |",
        "|---|---|",
        f"| ATE RMSE, m | {a['rmse_m']:.4f} |",
        f"| ATE median, m | {a['median_m']:.4f} |",
        f"| RPE trans RMSE, m | {p['trans_rmse_m']:.4f} |",
        f"| NEES / dim (target 1.0) | {n['mean']:.4f} |",
        f"| NEES median | {n['median']:.4f} |",
        f"| final horizontal error, m | {r['final_pos_err_m']:.4f} |",
        f"| heading-bias estimate, deg | {r['bpsi_hat_deg']:.4f} |",
        "",
        "Every figure is from a deterministic replay of a recorded or synthetic log.",
        "",
    ]
    return "\n".join(lines)


def benchmark_suite(seed: int = 5) -> dict:
    """Numbers quoted in the README. All simulated."""
    cal = home_return_benchmark(CalScenario(seed=seed))
    loops_h = simulate_loop_scenario(True, "huber", seed=seed)
    loops_c = simulate_loop_scenario(True, "cauchy", seed=seed)
    loops_n = simulate_loop_scenario(True, "none", seed=seed)
    log = synthesize_log("calibrated-home", seed=seed)
    # run without writing
    ri = run_filter_on_log(log, "riekf")
    eu = run_filter_on_log(log, "euclidean")
    return {
        "simulated": True,
        "heading_cal": {
            "home_error_before_m": cal["home_error_before_m"],
            "home_error_after_m": cal["home_error_after_m"],
            "bpsi_err_before_deg": cal["bpsi_err_before_deg"],
            "bpsi_err_after_deg": cal["bpsi_err_after_deg"],
            "obs_rank_straight": cal["observability_straight"]["rank"],
            "obs_rank_calibrated": cal["observability_calibrated"]["rank"],
            "obs_cond_straight": cal["observability_straight"]["cond"],
            "obs_cond_calibrated": cal["observability_calibrated"]["cond"],
        },
        "loop_closure": {
            "huber_rmse_after_m": loops_h["rmse_after_m"],
            "cauchy_rmse_after_m": loops_c["rmse_after_m"],
            "none_rmse_after_m": loops_n["rmse_after_m"],
            "huber_rejected": loops_h["rejected_loops"],
            "huber_accepted": loops_h["accepted_loops"],
        },
        "replay": {
            "riekf_ate_rmse_m": ri["ate"]["rmse_m"],
            "riekf_rpe_rmse_m": ri["rpe"]["trans_rmse_m"],
            "riekf_nees": ri["nees"]["mean"],
            "euclidean_ate_rmse_m": eu["ate"]["rmse_m"],
            "euclidean_nees": eu["nees"]["mean"],
        },
    }
