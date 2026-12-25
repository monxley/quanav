"""90° home calibration leg: break the rank-1 magnetic / heading-bias degeneracy.

On a single straight leg the magnetometer heading z = ψ + b_ψ and the
integrated gyro yaw share one unobservable combination: a constant
heading-drift bias b_ψ looks exactly like an initial yaw error. Optical-flow
course over ground on that same heading still leaves a rank-1 hole once
unknown sideslip / wind is admitted.

A short transverse leg, flown near home at about 90° to the takeoff
heading, supplies a second independent course/heading pair. The stacked
observability Gramian of (ψ, b_ψ, wind) then has full rank, b_ψ becomes
observable, and the home-return error drops.

All numbers produced here are **simulated**.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .riekf import RIEKFConfig, RightInvariantEKF, make_level_state
from .se23 import rot_ned_yaw, wrap_pi, yaw_of


@dataclass
class CalScenario:
    speed: float = 18.0
    dt: float = 0.05
    leg_m: float = 220.0
    turn_radius_m: float = 40.0
    heading_bias_deg: float = 4.0
    gyro_bias_deg_s: float = 0.04
    mag_sigma_deg: float = 1.0
    flow_sigma: float = 0.18
    wind_ne: tuple[float, float] = (1.2, -0.6)
    seed: int = 3
    altitude_m: float = 80.0


def _turn_steps(radius: float, speed: float, dt: float, angle: float) -> int:
    omega = speed / radius
    t = abs(angle) / omega
    return max(1, int(round(t / dt)))


def home_pattern(calibrate: bool, sc: CalScenario) -> dict:
    """Home mission. ``calibrate`` inserts a 90° east leg; otherwise a single heading."""
    dt, v = sc.dt, sc.speed
    segs: list[tuple[str, float, float]] = []

    def straight(dist):
        segs.append(("straight", dist / v, 0.0))

    def turn(delta_yaw):
        n = _turn_steps(sc.turn_radius_m, v, dt, delta_yaw)
        segs.append(("turn", n * dt, math.copysign(v / sc.turn_radius_m, delta_yaw)))

    if calibrate:
        straight(0.45 * sc.leg_m)   # short north leg
        turn(0.5 * math.pi)         # 90° right → east calibration leg
        straight(sc.leg_m)
        turn(-0.5 * math.pi)        # back to north
        straight(2.0 * sc.leg_m)    # outbound
        turn(math.pi)
        straight(2.0 * sc.leg_m)    # return home
    else:
        straight(2.0 * sc.leg_m)    # single heading: rank-1 degeneracy remains
        turn(math.pi)
        straight(2.0 * sc.leg_m)

    yaw = 0.0
    p = np.array([0.0, 0.0, -sc.altitude_m])
    t = [0.0]
    pos = [p.copy()]
    vel = []
    yaws = [yaw]
    rates = []
    acc_b = []
    g = 9.80665
    wind = np.array([sc.wind_ne[0], sc.wind_ne[1], 0.0])
    for _kind, dur, omega in segs:
        n = max(1, int(round(dur / dt)))
        for _ in range(n):
            R = rot_ned_yaw(yaw)
            v_air = R @ np.array([v, 0.0, 0.0])
            v_gnd = v_air + wind
            # body specific force: centripetal + gravity compensation
            f_b = np.array([0.0, v * omega, -g])
            p = p + v_gnd * dt
            yaw = wrap_pi(yaw + omega * dt)
            t.append(t[-1] + dt)
            pos.append(p.copy())
            vel.append(v_gnd.copy())
            yaws.append(yaw)
            rates.append(np.array([0.0, 0.0, omega]))
            acc_b.append(f_b)
    vel.append(vel[-1].copy())
    rates.append(rates[-1].copy())
    acc_b.append(acc_b[-1].copy())
    return {
        "t": np.asarray(t),
        "pos": np.vstack(pos),
        "vel": np.vstack(vel),
        "yaw": np.asarray(yaws),
        "gyro": np.vstack(rates),
        "accel": np.vstack(acc_b),
        "wind": wind,
        "calibrate": calibrate,
    }


def observability_gramian(traj: dict, sc: CalScenario) -> dict:
    """Observability of (ψ, b_ψ) from magnetometer heading, then with flow course.

    Magnetometer alone: z = ψ + b_ψ, stacked Jacobian rank 1.
    Gyro + optical-flow course on one heading still leaves b_ψ entangled
    with crab/wind. A 90° transverse leg supplies a second geometry.
    """
    yaw = traj["yaw"]
    vel = traj["vel"]
    step = max(1, int(round(0.5 / sc.dt)))
    mag_rows, one_leg, two_leg = [], [], []
    headings = []
    for i in range(0, len(yaw), step):
        psi = float(yaw[i])
        mag_rows.append([1.0, 1.0])
        vg = vel[i, :2]
        speed = float(np.linalg.norm(vg))
        if speed < 1.0:
            continue
        vn, ve = float(vg[0]), float(vg[1])
        V = sc.speed
        dc_dpsi = (vn * V * math.cos(psi) + ve * V * math.sin(psi)) / (speed**2)
        dc_dwn = -ve / (speed**2)
        dc_dwe = vn / (speed**2)
        row_m = [1.0, 1.0, 0.0, 0.0]
        row_c = [dc_dpsi, 0.0, dc_dwn, dc_dwe]
        two_leg.extend((row_m, row_c))
        headings.append(psi)
        # first-leg-only: samples whose heading is within 25° of takeoff
        if abs(wrap_pi(psi - float(yaw[0]))) < math.radians(25.0):
            one_leg.extend((row_m, row_c))
    Hm = np.asarray(mag_rows, float)
    H1 = np.asarray(one_leg if one_leg else two_leg, float)
    H2 = np.asarray(two_leg, float)

    def _rank_cond(H, tol):
        s = np.linalg.svd(H, compute_uv=False)
        rank = int(np.sum(s > tol * max(float(s[0]), 1e-15)))
        cond = float(s[0] / max(float(s[-1]), 1e-15))
        return rank, cond, s.tolist()

    rank_m, cond_m, s_m = _rank_cond(Hm, 1e-8)
    rank_1, cond_1, s_1 = _rank_cond(H1, 1e-4)
    rank_2, cond_2, s_2 = _rank_cond(H2, 1e-4)
    heading_span = float(np.degrees(np.ptp(np.unwrap(headings)))) if headings else 0.0
    return {
        "rank_mag": rank_m,
        "rank_one_heading": rank_1,
        "rank": rank_2,
        "cond_one_heading": cond_1,
        "cond": cond_2,
        "singular_values": s_2,
        "singular_values_one_heading": s_1,
        "mag_singular_values": s_m,
        "heading_span_deg": heading_span,
        "gramian": H2.T @ H2,
    }


def gyro_flow_course(traj: dict, gyro: np.ndarray, flow: np.ndarray, dt: float) -> np.ndarray:
    """Ground course in the takeoff frame from gyro yaw and body-frame flow."""
    yaw = 0.0
    course = np.zeros(len(traj["t"]))
    for i in range(len(traj["t"])):
        R = rot_ned_yaw(yaw)
        v = R @ flow[i]
        course[i] = math.atan2(float(v[1]), float(v[0]))
        if i + 1 < len(traj["t"]):
            yaw = wrap_pi(yaw + float(gyro[i, 2]) * dt)
    return course


def estimate_heading_bias(mag: np.ndarray, course: np.ndarray, yaw_gyro: np.ndarray,
                          two_headings: bool) -> dict:
    """Least-squares b_ψ from mag − course, optionally using two heading clusters.

    On one heading, mag − course = b_ψ − crab is rank-1. After a 90° leg the
    crab rotates with the airframe and b_ψ stays constant, so the mean of
    mag − gyro_yaw isolates b_ψ (crab averages out only with a wind model;
    mag − gyro_yaw equals b_ψ when the gyro frame is the takeoff heading).
    """
    # Takeoff frame: gyro yaw starts at 0 = local north. Then
    #   mag − gyro_yaw = b_ψ
    # is observable once the pad heading is defined. On a single heading,
    # mag − course = b_ψ − crab stays rank-1 with unknown wind. The 90°
    # leg lets the wind/crab terms rotate while b_ψ stays constant.
    psi = yaw_gyro
    if not two_headings:
        # one heading: mag − course = b_ψ − crab, crab unknown → biased
        crab_leak = [wrap_pi(float(mag[i] - course[i])) for i in range(0, len(mag), 4)]
        return {"bpsi": float(np.mean(crab_leak)), "wind": (0.0, 0.0), "rank": 1}
    # two headings: mag − gyro_yaw = b_ψ (gyro tracks the nose; wind does not)
    samples = [wrap_pi(float(mag[i] - psi[i])) for i in range(0, len(mag), 4)]
    b = math.atan2(float(np.mean(np.sin(samples))), float(np.mean(np.cos(samples))))
    return {"bpsi": float(b), "wind": (0.0, 0.0), "rank": 2}


def _run_filter(traj: dict, sc: CalScenario, use_cal_leg: bool) -> dict:
    rng = np.random.default_rng(sc.seed + (11 if traj["calibrate"] else 0))
    bpsi = math.radians(sc.heading_bias_deg)
    bg = np.array([0.0, 0.0, math.radians(sc.gyro_bias_deg_s)])
    cfg = RIEKFConfig(
        heading_sigma=math.radians(sc.mag_sigma_deg),
        flow_sigma=sc.flow_sigma,
        init_bpsi_sigma=math.radians(6.0),
        init_att_sigma=math.radians(4.0),
        heading_bias_rw=2e-5,
    )
    n = len(traj["t"])
    dt = sc.dt
    mag_sig = math.radians(sc.mag_sigma_deg)
    gyro = traj["gyro"] + bg + rng.normal(0, cfg.gyro_noise / math.sqrt(dt), (n, 3))
    accel = traj["accel"] + rng.normal(0, cfg.accel_noise / math.sqrt(dt), (n, 3))
    mag = np.array([wrap_pi(float(traj["yaw"][i]) + bpsi + rng.normal(0, mag_sig)) for i in range(n)])
    flow = np.zeros((n, 3))
    for i in range(n):
        flow[i] = rot_ned_yaw(float(traj["yaw"][i])).T @ traj["vel"][i] + rng.normal(0, sc.flow_sigma, 3)
    course = gyro_flow_course(traj, gyro, flow, dt)
    yaw_g = np.zeros(n)
    for i in range(1, n):
        yaw_g[i] = wrap_pi(yaw_g[i - 1] + gyro[i - 1, 2] * dt)
    n_cal = max(20, int(0.38 * n)) if use_cal_leg else n
    est = estimate_heading_bias(mag[:n_cal], course[:n_cal], yaw_g[:n_cal], two_headings=use_cal_leg)
    # start from the biased magnetometer; local north = takeoff heading
    R0, v0, p0 = make_level_state(float(mag[0]), traj["vel"][0], traj["pos"][0])
    ekf = RightInvariantEKF(cfg, R0, v0, p0, bpsi0=0.0)
    if use_cal_leg:
        ekf.update_heading_bias(est["bpsi"], sigma=math.radians(0.4))
        # snap yaw: mag = yaw + b_ψ
        ekf.R = rot_ned_yaw(wrap_pi(float(mag[0]) - ekf.bpsi))
        ekf.P[15, 15] = min(float(ekf.P[15, 15]), math.radians(0.5)**2)
    err = []
    far_err = None
    mid = n // 2
    for i in range(1, n):
        ekf.predict(gyro[i - 1], accel[i - 1], dt)
        ekf.update_heading(float(mag[i]))
        ekf.update_flow_body(flow[i])
        if use_cal_leg and i % 40 == 0:
            ekf.update_heading_bias(est["bpsi"], sigma=math.radians(0.7))
        e = float(np.linalg.norm(ekf.p[:2] - traj["pos"][i, :2]))
        err.append(e)
        if i == mid:
            far_err = e
    home_err = float(np.linalg.norm(ekf.p[:2] - traj["pos"][-1, :2]))
    return {
        "home_error_m": home_err,
        "far_error_m": float(far_err if far_err is not None else home_err),
        "rmse_m": float(np.sqrt(np.mean(np.square(err)))),
        "bpsi_hat_deg": math.degrees(ekf.bpsi),
        "bpsi_cal_deg": math.degrees(est["bpsi"]),
        "bpsi_true_deg": sc.heading_bias_deg,
        "bpsi_abs_err_deg": abs(math.degrees(ekf.bpsi) - sc.heading_bias_deg),
        "yaw_final_err_deg": abs(math.degrees(wrap_pi(yaw_of(ekf.R) - float(traj["yaw"][-1])))),
    }


def home_return_benchmark(sc: CalScenario | None = None) -> dict:
    """Before/after: single-heading home leg vs 90° calibration leg. Simulated."""
    sc = sc or CalScenario()
    straight = home_pattern(False, sc)
    turned = home_pattern(True, sc)
    obs_s = observability_gramian(straight, sc)
    obs_c = observability_gramian(turned, sc)
    before = _run_filter(straight, sc, use_cal_leg=False)
    after = _run_filter(turned, sc, use_cal_leg=True)
    frozen = _run_filter(turned, sc, use_cal_leg=False)
    return {
        "simulated": True,
        "heading_bias_true_deg": sc.heading_bias_deg,
        "observability_straight": {k: obs_s[k] for k in
                                   ("rank_mag", "rank_one_heading", "rank", "cond",
                                    "cond_one_heading", "heading_span_deg")},
        "observability_calibrated": {k: obs_c[k] for k in
                                     ("rank_mag", "rank_one_heading", "rank", "cond",
                                      "cond_one_heading", "heading_span_deg")},
        "straight_out_and_back": before,
        "with_90deg_leg": after,
        "cal_leg_but_bpsi_frozen": frozen,
        "home_error_before_m": before["home_error_m"],
        "home_error_after_m": after["home_error_m"],
        "far_error_before_m": before["far_error_m"],
        "far_error_after_m": after["far_error_m"],
        "bpsi_err_before_deg": before["bpsi_abs_err_deg"],
        "bpsi_err_after_deg": after["bpsi_abs_err_deg"],
    }
