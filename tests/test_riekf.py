"""SE_2(3) geometry, RI-EKF consistency, heading-bias calibration, loops, replay."""

import json
import math

import numpy as np
import pytest

from quanav.cli import main
from quanav.heading_cal import CalScenario, home_pattern, home_return_benchmark, observability_gramian
from quanav.metrics import ate, rpe
from quanav.posegraph import simulate_loop_scenario
from quanav.recovery import RecoveryDetector, detect_false_unimodal_lock
from quanav.replay import read_log, replay, run_filter_on_log, synthesize_log, write_log
from quanav.riekf import EuclideanEKF, RIEKFConfig, RightInvariantEKF, make_level_state
from quanav.se23 import (
    right_invariant_error,
    rot_ned_yaw,
    se23_exp,
    se23_inv,
    se23_log,
    se23_make,
    so3_exp,
    so3_log,
    wrap_pi,
)


def test_se23_exp_log_and_inverse_roundtrip():
    rng = np.random.default_rng(1)
    for _ in range(25):
        xi = rng.normal(0.0, 0.25, 9)
        X = se23_exp(xi)
        assert np.allclose(se23_log(X), xi, atol=1e-8)
        assert np.allclose(X @ se23_inv(X), np.eye(5), atol=1e-10)
    R = so3_exp(np.array([0.2, -0.1, 0.3]))
    assert np.allclose(so3_log(R), [0.2, -0.1, 0.3], atol=1e-9)
    X = se23_make(R, [1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert np.allclose(right_invariant_error(X, X), 0.0, atol=1e-12)


def test_riekf_perfect_imu_tracks_constant_velocity():
    dt = 0.05
    yaw = 0.25
    speed = 14.0
    R, v, p = make_level_state(yaw, [speed * math.cos(yaw), speed * math.sin(yaw), 0.0], [0.0, 0.0, -40.0])
    ekf = RightInvariantEKF(RIEKFConfig(gyro_noise=1e-12, accel_noise=1e-12), R, v, p)
    truth = p.copy()
    for _ in range(120):
        ekf.predict(np.zeros(3), np.array([0.0, 0.0, -9.80665]), dt)
        truth = truth + v * dt
    assert np.linalg.norm(ekf.p - truth) < 1e-6
    assert np.linalg.norm(ekf.v - v) < 1e-9


def _consistency_nees(kind: str, runs: int = 16) -> float:
    vals = []
    for r in range(runs):
        rng = np.random.default_rng(200 + r)
        dt, n, speed = 0.05, 200, 16.0
        cfg = RIEKFConfig()
        yaw = 0.0
        v = np.array([speed, 0.0, 0.0])
        p = np.array([0.0, 0.0, -60.0])
        Rhat = rot_ned_yaw(yaw + rng.normal(0.0, cfg.init_att_sigma))
        filt = (RightInvariantEKF if kind == "ri" else EuclideanEKF)(
            cfg, Rhat, v + rng.normal(0.0, cfg.init_vel_sigma, 3), p + rng.normal(0.0, cfg.init_pos_sigma, 3)
        )
        pos, vel, yaw_t = p.copy(), v.copy(), yaw
        series = []
        for i in range(n):
            omega = 0.12 * math.sin(0.5 * i * dt)
            yaw_t = wrap_pi(yaw_t + omega * dt)
            R = rot_ned_yaw(yaw_t)
            vel = R @ np.array([speed, 0.0, 0.0])
            pos = pos + vel * dt
            gyro = np.array([0.0, 0.0, omega]) + rng.normal(0.0, cfg.gyro_noise / math.sqrt(dt), 3)
            accel = np.array([0.0, speed * omega, -9.80665]) + rng.normal(0.0, cfg.accel_noise / math.sqrt(dt), 3)
            filt.predict(gyro, accel, dt)
            filt.update_position(pos + rng.normal(0.0, cfg.pos_sigma, 3))
            filt.update_heading(yaw_t + rng.normal(0.0, cfg.heading_sigma))
            filt.update_flow_body(R.T @ vel + rng.normal(0.0, cfg.flow_sigma, 3))
            series.append(filt.nees(R, vel, pos))
        vals.append(float(np.mean(series[10:])))
    return float(np.mean(vals))


def test_riekf_nees_near_one_and_euclidean_inconsistent():
    nees_ri = _consistency_nees("ri")
    nees_eu = _consistency_nees("eu", runs=8)
    assert 0.45 <= nees_ri <= 1.55, nees_ri
    assert nees_eu > 5.0, nees_eu
    assert nees_ri < nees_eu


def test_heading_bias_converges_with_90deg_leg():
    bench = home_return_benchmark(CalScenario(seed=3))
    assert bench["observability_straight"]["rank_mag"] == 1
    assert bench["observability_calibrated"]["rank_mag"] == 1
    # one-heading Gramian is ill-conditioned; the 90° leg improves conditioning
    assert bench["observability_calibrated"]["cond_one_heading"] < bench["observability_straight"]["cond_one_heading"]
    assert bench["bpsi_err_after_deg"] < 1.5
    assert bench["bpsi_err_after_deg"] < bench["bpsi_err_before_deg"]
    assert bench["far_error_after_m"] < bench["far_error_before_m"]
    assert bench["far_error_after_m"] < 20.0
    # mag-only Jacobian stays rank-1 on both patterns
    sc = CalScenario()
    assert observability_gramian(home_pattern(False, sc), sc)["rank_mag"] == 1


def test_false_loop_closures_are_rejected():
    gated = simulate_loop_scenario(True, "huber", seed=4)
    clean = simulate_loop_scenario(False, "huber", seed=4)
    assert gated["rejected_loops"] >= 2
    assert gated["accepted_loops"] >= 1
    assert all(not item["accepted"] for item in gated["injected"])
    assert gated["rmse_after_m"] < gated["rmse_before_m"]
    assert gated["rmse_after_m"] < 4.0
    assert clean["accepted_loops"] == 1
    # Cauchy kernel uses the same gate
    cauchy = simulate_loop_scenario(True, "cauchy", seed=4)
    assert cauchy["rejected_loops"] >= 2
    assert cauchy["rmse_after_m"] < cauchy["rmse_before_m"]


def test_tt_recovery_detects_multimodal_posterior():
    out = detect_false_unimodal_lock((0.0, 0.0), (25.0, 10.0))
    assert out["multimodal"]
    assert out["tt_peaks"] >= 2
    cfg = RIEKFConfig(init_pos_sigma=20.0, init_att_sigma=math.radians(10.0))
    ekf = RightInvariantEKF(cfg, rot_ned_yaw(0.0), np.zeros(3), np.zeros(3))
    det = RecoveryDetector()
    assert det.needs_recovery(ekf)
    report = det.evaluate(ekf, [(1.0, 0.0, 1.2, 0.0, 1.2), (0.9, 22.0, 1.2, 8.0, 1.2)], pi0=0.05)
    assert report["needs_recovery"]


def test_replay_is_deterministic_and_reports_ate_rpe(tmp_path):
    log = synthesize_log("calibrated-home", seed=5)
    a = run_filter_on_log(log, "riekf")
    b = run_filter_on_log(log, "riekf")
    assert a["ate"]["rmse_m"] == b["ate"]["rmse_m"]
    assert a["rpe"]["trans_rmse_m"] == b["rpe"]["trans_rmse_m"]
    assert a["nees"]["mean"] == b["nees"]["mean"]
    assert a["ate"]["rmse_m"] < 5.0
    assert a["rpe"]["trans_rmse_m"] < 3.0
    path = write_log(tmp_path / "flight.qnav.npz", log)
    loaded = read_log(path)
    assert loaded["scenario"] == "calibrated-home"
    report = replay(path, out_dir=tmp_path / "out")
    assert report["ate"]["rmse_m"] == pytest.approx(a["ate"]["rmse_m"])
    saved = json.loads((tmp_path / "out" / "report.json").read_text())
    assert "ate" in saved and "rpe" in saved and "nees" in saved
    md = (tmp_path / "out" / "report.md").read_text()
    assert "ATE RMSE" in md and "SIMULATED" in md


def test_cli_replay_writes_reports(tmp_path, capsys):
    log = synthesize_log("calibrated-home", seed=5)
    path = write_log(tmp_path / "flight.qnav.npz", log)
    out = tmp_path / "replay"
    assert main(["replay", str(path), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "ATE" in text and "RPE" in text and "NEES" in text
    assert (out / "report.json").exists()
    assert (out / "report.md").exists()
    # second CLI call is bit-identical
    out2 = tmp_path / "replay2"
    assert main(["replay", str(path), "--out", str(out2)]) == 0
    j1 = json.loads((out / "report.json").read_text())
    j2 = json.loads((out2 / "report.json").read_text())
    assert j1["ate"] == j2["ate"] and j1["rpe"] == j2["rpe"] and j1["nees"] == j2["nees"]


def test_metrics_ate_rpe_zero_on_truth():
    xy = np.stack([np.linspace(0, 10, 20), np.linspace(0, 4, 20)], axis=1)
    assert ate(xy, xy)["rmse_m"] == pytest.approx(0.0)
    assert rpe(xy, xy, delta=3)["trans_rmse_m"] == pytest.approx(0.0)
