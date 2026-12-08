"""Synthetic multicopter flights in wind (ground-side research simulator).

The point-mass quadrotor with first-order thrust-vector and yaw lags is deliberately simple. What matters for
*passive* wind / air-velocity estimation is the force model, which follows the rotor-drag literature:

* **Rotor drag** (linear in the air-relative velocity in the propeller plane, no force along the thrust axis):
  ``F_b / m = -diag(d_x, d_y, 0) v_rel_b``. Faessler, Franchi, Scaramuzza, *Differential flatness of quadrotor
  dynamics subject to rotor drag...*, IEEE RA-L 3(2), 2018 (identified mass-normalised ``d_x = 0.544 / 0.491 s^-1``,
  ``d_y = 0.386 / 0.236 s^-1`` on two trajectories; ``d_x > d_y``). Martin and Salaun, *The true role of accelerometer
  feedback in quadrotor control*, ICRA 2010 (the accelerometer senses essentially this force). Abeywardena, Kodagoda,
  Dissanayake, Munasinghe, *Improved state estimation in quadrotor MAVs: a novel drift-free velocity estimator*,
  IEEE Robotics & Automation Magazine 20(4), 2013: the drag coefficient is proportional to the sum of rotor speeds,
  ``k1 = lambda1 * sum(omega_i)``. Both dependences are in the simulator.
* **Parasitic body drag** (quadratic, ``0.5 rho Cd A / m |v| v``): Leishman, *Principles of Helicopter Aerodynamics*,
  2nd ed., Cambridge UP, 2006 (equivalent flat-plate area). ``Cd*A = 0.02 m^2`` is an ASSUMPTION, not a measurement.
  It is the term that a purely linear drag formula cannot represent.
* **Wind** = constant mean (per flight) + horizontal gusts. Gusts are first-order Gauss-Markov processes with the
  Dryden low-altitude (< 1000 ft) intensity and length scale of MIL-HDBK-1797 (1997) / MIL-F-8785C:
  ``sigma_w = 0.1 W20``, ``sigma_u = sigma_v = sigma_w / (0.177 + 0.000823 h)^0.4``,
  ``L_u = h / (0.177 + 0.000823 h)^1.2`` (h in feet), time constant ``tau = L / V_ref``. The Dryden v-component is
  second order; a first-order process is used for both (simplification). ``W20`` is set to the mean-wind speed
  (floor 1 m/s): ASSUMPTION. The mean wind is uniform in speed on [0, 8] m/s and in direction: ASSUMPTION.
* **MEMS noise** from the BMI088 datasheet (Bosch Sensortec, rev. 1.9): accelerometer ``160 ug/sqrt(Hz)`` (x/y),
  ``190`` (z); gyroscope ``0.014 deg/s/sqrt(Hz)``. The constant accelerometer bias (sigma 0.02 m/s^2, i.e. ~2 mg after
  calibration) is an ASSUMPTION (the raw zero-g offset is +-20 mg).
* Attitude (roll/pitch) error 0.3 deg and heading error 0.5 deg (both correlated, Ornstein-Uhlenbeck) are ASSUMPTIONS
  matching the 0.5 deg heading budget used elsewhere in the project.

Vertical wind is not modelled and no flight uses GNSS or any other ground-referenced sensor. The controller tracks a
commanded *air* velocity (using the true air velocity as a stand-in for an on-board estimate; idealisation).
Everything here is simulated. Nothing has been measured on a real vehicle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

G = 9.80665
DT = 0.02          # integration step, s (50 Hz)
DECIM = 5          # sensor channels are averaged to 10 Hz
FS_OUT = 10.0      # Hz


@dataclass
class VehicleParams:
    """True simulated vehicle. ``d_nom`` is what a user would take from the literature (see VDM baseline)."""

    d_x: float = 0.47          # 1/s, mass-normalised rotor drag at hover rotor speed (between Faessler's 0.236..0.544)
    d_y: float = 0.33          # 1/s (d_x > d_y, as in Faessler et al.)
    d_flight_sigma: float = 0.05   # per-flight relative spread (air density, payload) -- ASSUMPTION
    cd_a_over_m: float = 0.5 * 1.225 * 0.02 / 1.5   # 1/m: 0.5 rho Cd A / m with Cd*A = 0.02 m^2, m = 1.5 kg
    d_nom: float = 0.414       # 1/s, mean of Faessler's four identified values (the "literature" parameter)
    tau_att: float = 0.10      # s, thrust-vector lag
    tau_yaw: float = 0.30      # s
    yaw_rate_max: float = np.deg2rad(30.0)
    tilt_max: float = np.deg2rad(35.0)
    kp_h: float = 1.5          # 1/s velocity loop
    kp_z: float = 2.0
    ki_h: float = 0.6          # 1/s^2 integral action (removes the steady-state airspeed offset)
    omega_hover: float = 470.0  # rad/s rotor speed at hover (about 4500 rpm) -- ASSUMPTION
    i_hover: float = 6.0       # A per motor at hover -- ASSUMPTION
    i_idle: float = 0.3


@dataclass
class WindParams:
    speed_max: float = 8.0     # m/s, mean wind uniform on [0, speed_max]
    altitude_m: float = 100.0  # above ground, for the Dryden scales
    v_ref: float = 10.0        # m/s used for tau = L / V
    gusts: bool = True

    def dryden(self, w20: float) -> tuple[float, float]:
        """Return (sigma_u [m/s], L_u [m]) for the low-altitude Dryden model (MIL-HDBK-1797)."""
        h = self.altitude_m / 0.3048
        sigma_w = 0.1 * w20
        sigma_u = sigma_w / (0.177 + 0.000823 * h) ** 0.4
        l_u = h / (0.177 + 0.000823 * h) ** 1.2 * 0.3048
        return sigma_u, l_u


@dataclass
class SensorParams:
    acc_nd_xy: float = 160e-6 * G   # m/s^2/sqrt(Hz), BMI088
    acc_nd_z: float = 190e-6 * G
    gyro_nd: float = np.deg2rad(0.014)
    acc_bias_sigma: float = 0.02    # m/s^2 -- ASSUMPTION
    tilt_err_deg: float = 0.3       # OU sigma -- ASSUMPTION
    tilt_tau: float = 60.0
    yaw_err_deg: float = 0.5        # OU sigma (time-varying part of the heading error)
    yaw_tau: float = 600.0
    yaw_const_deg: float = 0.0      # constant heading offset (random sign), added to the OU part
    rpm_rel_noise: float = 0.01     # -- ASSUMPTION
    cur_noise: float = 0.3          # A -- ASSUMPTION
    baro_noise: float = 0.3         # m -- ASSUMPTION
    baro_bias_sigma: float = 2.0    # m, slow drift scale -- ASSUMPTION
    baro_tau: float = 300.0


@dataclass
class FlightConfig:
    n: int = 16
    duration: float = 300.0
    mode: str = "random"            # "random" manoeuvres or "route" (out and back along +x / -x)
    leg_s: float = 1800.0           # route: seconds per leg
    v_cruise: float = 10.0          # route: commanded air speed, m/s
    seed: int = 0
    vehicle: VehicleParams = field(default_factory=VehicleParams)
    wind: WindParams = field(default_factory=WindParams)
    sensors: SensorParams = field(default_factory=SensorParams)


def _rot(u: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """Body-to-world rotations, shape (N,3,3): z_b along the thrust vector u, heading psi."""
    zb = u / np.linalg.norm(u, axis=1, keepdims=True)
    xc = np.stack([np.cos(psi), np.sin(psi), np.zeros_like(psi)], axis=1)
    yb = np.cross(zb, xc)
    yb /= np.linalg.norm(yb, axis=1, keepdims=True)
    xb = np.cross(yb, zb)
    return np.stack([xb, yb, zb], axis=2)


def _ou(x, tau, sigma, rng, dt):
    a = np.exp(-dt / tau)
    return a * x + sigma * np.sqrt(1.0 - a * a) * rng.standard_normal(x.shape)


def simulate(cfg: FlightConfig) -> dict[str, np.ndarray]:
    """Simulate ``cfg.n`` independent flights in a batch. Returns arrays of shape (n, T, ...) at 10 Hz plus per-flight
    parameters. Key channels (sensor = what an on-board estimator may use; truth = labels / evaluation only):

    sensors: ``f_b`` (specific force, body), ``gyro``, ``roll_m``, ``pitch_m``, ``yaw_m`` (AHRS / compass),
    ``c_cmd`` (collective thrust command, m/s^2), ``rpm`` (mean rotor speed, rad/s), ``cur`` (mean motor current, A),
    ``baro_z``.
    truth: ``va_b`` (air velocity in body frame), ``va_L`` (horizontal air
    velocity in the yaw-aligned level frame), ``w`` (world wind), ``vg``, ``p``, ``yaw``.
    """
    vp, wp, sp = cfg.vehicle, cfg.wind, cfg.sensors
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n
    nsteps = int(round(cfg.duration / DT))
    nout = nsteps // DECIM

    # ---- per-flight draws
    spd = rng.uniform(0.0, wp.speed_max, n)
    ang = rng.uniform(0.0, 2 * np.pi, n)
    w_mean = np.stack([spd * np.cos(ang), spd * np.sin(ang)], axis=1)
    w20 = np.maximum(spd, 1.0)
    sig = np.zeros(n)
    tau_g = np.ones(n)
    for i in range(n):
        s, length = wp.dryden(float(w20[i]))
        sig[i], tau_g[i] = (s if wp.gusts else 0.0), length / wp.v_ref
    dscale = 1.0 + vp.d_flight_sigma * rng.standard_normal(n)
    dx, dy = vp.d_x * dscale, vp.d_y * dscale
    acc_bias = sp.acc_bias_sigma * rng.standard_normal((n, 3))
    yaw_c = np.deg2rad(sp.yaw_const_deg) * rng.choice([-1.0, 1.0], n)
    gust = sig[:, None] * rng.standard_normal((n, 2))   # stationary start
    tilt_e = np.deg2rad(sp.tilt_err_deg) * rng.standard_normal((n, 2))
    yaw_e = np.deg2rad(sp.yaw_err_deg) * rng.standard_normal(n)
    baro_b = sp.baro_bias_sigma * rng.standard_normal(n)

    # ---- state
    z0 = wp.altitude_m
    p = np.zeros((n, 3))
    p[:, 2] = z0
    vg = np.zeros((n, 3))
    vg[:, :2] = w_mean + gust
    u = np.zeros((n, 3))
    u[:, 2] = G
    psi = rng.uniform(-np.pi, np.pi, n) if cfg.mode == "random" else np.zeros(n)
    R = _rot(u, psi)
    # random-mode manoeuvre schedule
    v_cmd_b = np.zeros((n, 2))
    psi_cmd = psi.copy()
    next_change = np.zeros(n)

    out = {k: [] for k in ("f_b", "gyro", "roll_m", "pitch_m", "yaw_m", "c_cmd", "rpm", "cur", "baro_z",
                           "va_b", "va_L", "w", "vg", "p", "yaw")}
    acc_f = np.zeros((n, 3))
    acc_g = np.zeros((n, 3))
    sd_xy = sp.acc_nd_xy * np.sqrt(0.5 / DT)
    sd_z = sp.acc_nd_z * np.sqrt(0.5 / DT)
    sd_g = sp.gyro_nd * np.sqrt(0.5 / DT)
    r_prev = R
    integ = np.zeros((n, 2))
    cq = vp.cd_a_over_m
    zhat = np.array([0.0, 0.0, 1.0])
    for k in range(nsteps):
        t = k * DT
        # --- wind
        gust = _ou(gust, tau_g[:, None], sig[:, None], rng, DT) if wp.gusts else gust
        w = w_mean + gust
        w3 = np.concatenate([w, np.zeros((n, 1))], axis=1)
        # --- commands
        if cfg.mode == "route":
            second_leg = t >= cfg.leg_s
            psi_cmd = np.full(n, np.pi if second_leg else 0.0)
            v_cmd_b = np.tile([cfg.v_cruise, 0.0], (n, 1))
        else:
            due = t >= next_change
            if due.any():
                m = int(due.sum())
                idx = np.where(due)[0]
                psi_cmd[idx] = rng.uniform(-np.pi, np.pi, m)
                sp_ = rng.uniform(0.0, 12.0, m)
                th = rng.uniform(-np.pi / 3, np.pi / 3, m)
                wild = rng.random(m) < 0.25
                th = np.where(wild, rng.uniform(-np.pi, np.pi, m), th)
                v_cmd_b[idx, 0] = sp_ * np.cos(th)
                v_cmd_b[idx, 1] = sp_ * np.sin(th)
                next_change[idx] = t + rng.uniform(15.0, 30.0, m)
        # --- air velocity, controller
        va = vg - w3
        v_cmd_w = np.einsum("nij,nj->ni", R[:, :2, :2], v_cmd_b)
        a_cmd = np.zeros((n, 3))
        err_v = v_cmd_w - va[:, :2]
        integ = np.clip(integ + vp.ki_h * err_v * DT, -4.0, 4.0)
        a_cmd[:, :2] = vp.kp_h * err_v + integ
        a_cmd[:, 2] = vp.kp_z * (0.0 - va[:, 2])
        # feed-forward of the nominal drag (isotropic d_nom) in the propeller plane
        vb_ff = np.einsum("nji,nj->ni", R, va)
        ff_b = np.stack([vp.d_nom * vb_ff[:, 0], vp.d_nom * vb_ff[:, 1], np.zeros(n)], axis=1)
        ff_w = np.einsum("nij,nj->ni", R, ff_b)
        hmag = np.linalg.norm(a_cmd[:, :2], axis=1)
        hmax = G * np.tan(vp.tilt_max)
        a_cmd[:, :2] *= np.minimum(1.0, hmax / np.maximum(hmag, 1e-9))[:, None]
        u_cmd = a_cmd + G * zhat + ff_w
        # --- actuator lags
        u = u + (u_cmd - u) * (DT / vp.tau_att)
        dpsi = (psi_cmd - psi + np.pi) % (2 * np.pi) - np.pi
        psi = psi + np.clip(dpsi / vp.tau_yaw, -vp.yaw_rate_max, vp.yaw_rate_max) * DT
        R = _rot(u, psi)
        c = np.linalg.norm(u, axis=1)
        ratio = np.sqrt(c / G)                     # rotor-speed ratio (thrust ~ omega^2)
        # --- forces
        vrel_b = np.einsum("nji,nj->ni", R, va)    # R^T va
        sp_xy = np.linalg.norm(vrel_b[:, :2], axis=1)
        drag_b = np.zeros((n, 3))
        drag_b[:, 0] = -dx * ratio * vrel_b[:, 0] - cq * sp_xy * vrel_b[:, 0]
        drag_b[:, 1] = -dy * ratio * vrel_b[:, 1] - cq * sp_xy * vrel_b[:, 1]
        drag_w = np.einsum("nij,nj->ni", R, drag_b)
        acc = u + drag_w - G * zhat
        f_b = np.einsum("nji,nj->ni", R, u + drag_w)   # specific force, body frame
        vg = vg + acc * DT
        p = p + vg * DT
        # --- sensors (accumulate)
        noise = np.stack([sd_xy * rng.standard_normal(n), sd_xy * rng.standard_normal(n),
                          sd_z * rng.standard_normal(n)], axis=1)
        acc_f += f_b + acc_bias + noise
        rel = np.einsum("nji,njk->nik", r_prev, R)
        gy = np.stack([rel[:, 2, 1] - rel[:, 1, 2], rel[:, 0, 2] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 0, 1]],
                      axis=1) / (2 * DT)
        acc_g += gy + sd_g * rng.standard_normal((n, 3))
        r_prev = R
        if (k + 1) % DECIM == 0:
            dt_o = DECIM * DT
            tilt_e = _ou(tilt_e, sp.tilt_tau, np.deg2rad(sp.tilt_err_deg), rng, dt_o)
            yaw_e = _ou(yaw_e, sp.yaw_tau, np.deg2rad(sp.yaw_err_deg), rng, dt_o)
            baro_b = _ou(baro_b, sp.baro_tau, sp.baro_bias_sigma, rng, dt_o)
            # R = Rz(psi) Rx(roll) Ry(pitch) (the flatness convention of the thrust-vector construction)
            cps, sps = np.cos(psi), np.sin(psi)
            z_l = np.stack([cps * R[:, 0, 2] + sps * R[:, 1, 2], -sps * R[:, 0, 2] + cps * R[:, 1, 2], R[:, 2, 2]],
                           axis=1)
            roll = np.arcsin(np.clip(-z_l[:, 1], -1, 1))
            pitch = np.arctan2(z_l[:, 0], z_l[:, 2])
            om_h = vp.omega_hover
            rpm = om_h * ratio * (1 + sp.rpm_rel_noise * rng.standard_normal(n))
            th_i = (c / G) ** 1.5
            cur = vp.i_idle + (vp.i_hover - vp.i_idle) * th_i + sp.cur_noise * rng.standard_normal(n)
            out["f_b"].append(acc_f / DECIM)
            out["gyro"].append(acc_g / DECIM)
            out["roll_m"].append(roll + tilt_e[:, 0])
            out["pitch_m"].append(pitch + tilt_e[:, 1])
            out["yaw_m"].append(psi + yaw_e + yaw_c)
            out["c_cmd"].append(np.linalg.norm(u_cmd, axis=1))
            out["rpm"].append(rpm)
            out["cur"].append(cur)
            out["baro_z"].append(p[:, 2] + baro_b + sp.baro_noise * rng.standard_normal(n))
            out["va_b"].append(np.einsum("nji,nj->ni", R, va)[:, :2])
            out["va_L"].append(np.stack([cps * va[:, 0] + sps * va[:, 1], -sps * va[:, 0] + cps * va[:, 1]], axis=1))
            out["w"].append(w.copy())
            out["vg"].append(vg.copy())
            out["p"].append(p.copy())
            out["yaw"].append(psi.copy())
            acc_f[:] = 0
            acc_g[:] = 0
    res = {k: np.stack(v, axis=1) for k, v in out.items()}
    res["w_mean"] = w_mean
    res["gust_sigma"] = sig
    res["d_scale"] = dscale
    res["fs"] = np.array(FS_OUT)
    assert res["f_b"].shape[1] == nout
    return res
