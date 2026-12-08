"""Monte Carlo comparison of navigation profiles during a GNSS outage."""

from __future__ import annotations

import math
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import profiles
from .maps import AnomalyMap, synthetic_map
from .nav import FilterConfig, MapMatchingEKF, wrap
from .sensors import IMUSensor, MagnetometerSensor, NoiseIMU, NoiseMagnetometer
from .trajectory import Trajectory, survey_pattern


@dataclass
class Profile:
    """One navigation configuration: an IMU, optionally a magnetometer + map."""

    key: str
    label: str
    imu: IMUSensor
    mag: MagnetometerSensor | None = None
    compass_heading: bool = False
    color: str = "#cccccc"


@dataclass
class Scenario:
    name: str = "light-aircraft-survey"
    duration_s: float = 1800.0
    dt: float = 0.1
    speed: float = 55.0
    leg_m: float = 12_000.0
    turn_radius_m: float = 600.0
    heading_deg: float = 30.0
    mag_period_s: float = 1.0
    map_std_nt: float = 260.0                 # EMAG2v3 4 km, Ekaterinburg window (memo 2.2)
    map_corr_len_m: float = 22_000.0          # matched to median |grad| 13.8 nT/km (memo 2.2)
    map_error_nt: float = 95.0                # EMAG2v3 per-cell error over Russia (memo 2.2)
    map_error_corr_len_m: float = 15_000.0    # assumption: 10-20 km (memo 5.0)
    offset_rw_nt_rths: float = 0.2            # quiet day; storm preset: 1.0 (memo 2.5)
    runs: int = 20
    seed: int = 7
    profiles: list[str] = field(default_factory=lambda: ["mems", "mems_magnav", "quantum"])
    imu: str = "mems"                         # IMU profile key for the two MEMS profiles (profiles.IMUS)
    offset_preset: str = ""                   # "" | "quiet" | "storm"

    def __post_init__(self):
        if self.offset_preset:
            self.offset_rw_nt_rths = profiles.OFFSET_RW_PRESETS[self.offset_preset]

    @classmethod
    def from_toml(cls, path: str | Path) -> Scenario:
        data = tomllib.loads(Path(path).read_text())
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)


def build_profiles(keys: list[str], imu_key: str = "mems") -> list[Profile]:
    mems = profiles.IMUS[imu_key]
    lib = {
        "mems": Profile("mems", f"Low-cost MEMS ({mems.name.removeprefix('MEMS ')}), no correction",
                        NoiseIMU(mems), color="#8a93a6"),
        "mems_magnav": Profile("mems_magnav", "Low-cost MEMS + magnetic map (RM3100)",
                               NoiseIMU(mems),
                               NoiseMagnetometer(profiles.MAG_RM3100),
                               compass_heading=True, color="#ff6a2b"),
        "quantum": Profile("quantum", "Simulated quantum IMU (reference)",
                           NoiseIMU(profiles.QUANTUM_REFERENCE), color="#5fd1a6"),
    }
    return [lib[k] for k in keys]


@dataclass
class RunResult:
    t: np.ndarray
    est: np.ndarray
    err: np.ndarray
    updates: int = 0


def run_once(traj: Trajectory, amap: AnomalyMap, prof: Profile, sc: Scenario,
             rng: np.random.Generator, err_map: AnomalyMap | None = None) -> RunResult:
    if err_map is None:
        err_map = synthetic_map(size_m=40_000.0, spacing_m=500.0, std_nt=sc.map_error_nt,
                                corr_len_m=sc.map_error_corr_len_m, seed=sc.seed + 1)
    dt = sc.dt
    imu = prof.imu
    imu.reset(rng)
    f_meas, w_meas = imu.measure(traj.accel_body, traj.yaw_rate, dt, rng)
    spec = getattr(imu, "spec", None)
    cfg = FilterConfig(
        accel_vrw=getattr(spec, "accel_vrw_ms2_rthz", 1e-3),
        accel_bias_sigma=getattr(spec, "accel_bias_ms2", 1e-3),
        accel_bias_tau=getattr(spec, "bias_tau_s", 600.0),
        mag_sigma_nt=prof.mag.noise_nt if prof.mag else 1.0,
        map_sigma_nt=sc.map_error_nt,
        offset_rw_nt_rths=sc.offset_rw_nt_rths,
    )
    p0 = traj.pos[0] + rng.normal(0, 3.0, 2)
    v0 = traj.vel[0] + rng.normal(0, 0.05, 2)
    ekf = MapMatchingEKF(cfg, p0, v0)
    yaw = traj.yaw[0] + rng.normal(0, getattr(spec, "init_heading_sigma_rad", math.radians(0.5)))
    n = len(traj.t)
    est = np.empty((n, 2))
    est[0] = ekf.x[:2]
    mag_every = max(1, int(round(sc.mag_period_s / dt)))
    if prof.mag is not None:
        # spatially correlated map error (grid registration / interpolation), drawn once per run
        e_map = err_map.value(traj.pos[:, 0], traj.pos[:, 1])
        # temporal offset: random walk (Sq on a quiet day, storm preset)
        steps = rng.standard_normal(n) * sc.offset_rw_nt_rths * math.sqrt(dt)
        temporal = np.cumsum(steps)
        z_all = prof.mag.measure(amap.value(traj.pos[:, 0], traj.pos[:, 1]) + e_map + temporal, rng)
        compass = traj.yaw + rng.normal(0, profiles.COMPASS_HEADING_SIGMA_RAD, n)
    k_c = dt / 20.0
    for i in range(1, n):
        dyaw = w_meas[i - 1] * dt
        ekf.predict(f_meas[i - 1], yaw + 0.5 * dyaw, dt)  # midpoint attitude
        yaw += dyaw
        if prof.compass_heading:
            yaw += k_c * wrap(compass[i] - yaw)
        if prof.mag is not None and i % mag_every == 0:
            ekf.update_map(float(z_all[i]), amap)
        est[i] = ekf.x[:2]
    err = np.linalg.norm(est - traj.pos, axis=1)
    return RunResult(traj.t, est, err, ekf.updates)


@dataclass
class MonteCarloResult:
    scenario: Scenario
    traj: Trajectory
    amap: AnomalyMap
    profiles: list[Profile]
    t: np.ndarray
    median: dict[str, np.ndarray]
    p90: dict[str, np.ndarray]
    example: dict[str, np.ndarray]


def monte_carlo(sc: Scenario) -> MonteCarloResult:
    traj = survey_pattern(sc.duration_s, sc.dt, sc.speed, sc.leg_m, sc.turn_radius_m,
                          heading_deg=sc.heading_deg)
    span = float(np.abs(traj.pos).max()) * 2 + 20_000
    size = max(40_000.0, span, 6 * sc.map_corr_len_m, 6 * sc.map_error_corr_len_m)
    amap = synthetic_map(size_m=size, spacing_m=200.0, std_nt=sc.map_std_nt,
                         corr_len_m=sc.map_corr_len_m, seed=sc.seed)
    # one spatially correlated map-error field per Monte Carlo run, shared by all profiles
    err_maps = [synthetic_map(size_m=size, spacing_m=500.0, std_nt=sc.map_error_nt,
                              corr_len_m=sc.map_error_corr_len_m, seed=100_000 + sc.seed * 1000 + r)
                for r in range(sc.runs)]
    profs = build_profiles(sc.profiles, sc.imu)
    median, p90, example = {}, {}, {}
    for j, prof in enumerate(profs):
        rng = np.random.default_rng(sc.seed * 1000 + j)
        errs = []
        for r in range(sc.runs):
            res = run_once(traj, amap, prof, sc, rng, err_maps[r])
            errs.append(res.err)
            if r == 0:
                example[prof.key] = res.est
        errs = np.array(errs)
        median[prof.key] = np.median(errs, axis=0)
        p90[prof.key] = np.percentile(errs, 90, axis=0)
    return MonteCarloResult(sc, traj, amap, profs, traj.t, median, p90, example)
