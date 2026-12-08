"""Planar strapdown dead reckoning + EKF magnetic-anomaly map matching."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .maps import AnomalyMap


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rot(yaw: float) -> np.ndarray:
    """Body (forward, right) -> nav (north, east)."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


@dataclass
class FilterConfig:
    accel_vrw: float                 # m/s^2/sqrt(Hz)
    accel_bias_sigma: float          # m/s^2
    accel_bias_tau: float = 600.0
    mag_sigma_nt: float = 15.0
    map_sigma_nt: float = 95.0       # map error budget: EMAG2v3 per-cell error over Russia (memo 2.2)
    init_pos_sigma: float = 5.0
    init_vel_sigma: float = 0.1
    offset_sigma_nt: float = 30.0    # initial 1-sigma of the magnetic offset state
    offset_rw_nt_rths: float = 0.2   # offset random walk, nT/sqrt(s): quiet day (memo 2.5)
    gate_sigma: float = 4.0          # reject innovations beyond this many sigma


class MapMatchingEKF:
    """EKF with state [pN, pE, vN, vE, b_fwd, b_right, m_off].

    ``m_off`` absorbs slowly varying magnetic offsets (map datum error,
    diurnal variation, residual platform field), as in Canciani & Raquet 2017.
    """

    def __init__(self, cfg: FilterConfig, p0, v0):
        self.cfg = cfg
        self.x = np.array([p0[0], p0[1], v0[0], v0[1], 0.0, 0.0, 0.0], float)
        self.P = np.diag([cfg.init_pos_sigma**2] * 2 + [cfg.init_vel_sigma**2] * 2
                         + [cfg.accel_bias_sigma**2] * 2 + [cfg.offset_sigma_nt**2])
        self.updates = 0
        self.rejected = 0

    def predict(self, f_body: np.ndarray, yaw: float, dt: float) -> None:
        c = self.cfg
        R = rot(yaw)
        a = R @ (f_body - self.x[4:6])
        self.x[0:2] += self.x[2:4] * dt + 0.5 * a * dt * dt
        self.x[2:4] += a * dt
        phi = math.exp(-dt / c.accel_bias_tau)
        self.x[4:6] *= phi
        F = np.eye(7)
        F[0:2, 2:4] = np.eye(2) * dt
        F[2:4, 4:6] = -R * dt
        F[4:6, 4:6] = np.eye(2) * phi
        q_v = c.accel_vrw**2 * dt
        q_b = c.accel_bias_sigma**2 * (1 - phi * phi)
        q_m = c.offset_rw_nt_rths**2 * dt
        Q = np.diag([0.25 * q_v * dt * dt] * 2 + [q_v] * 2 + [q_b] * 2 + [q_m])
        self.P = F @ self.P @ F.T + Q

    def update_map(self, z_nt: float, amap: AnomalyMap) -> bool:
        n, e = self.x[0], self.x[1]
        if not amap.contains(n, e):
            return False
        h = float(amap.value(n, e)) + self.x[6]
        gn, ge = amap.gradient(n, e)
        H = np.zeros((1, 7))
        H[0, 0], H[0, 1], H[0, 6] = float(gn), float(ge), 1.0
        r = self.cfg.mag_sigma_nt**2 + self.cfg.map_sigma_nt**2
        S = float((H @ self.P @ H.T)[0, 0]) + r
        innov = z_nt - h
        if innov * innov > (self.cfg.gate_sigma**2) * S:
            self.rejected += 1
            return False
        K = (self.P @ H.T) / S
        self.x += (K * innov).ravel()
        I_KH = np.eye(7) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + (K * r) @ K.T  # Joseph form
        self.updates += 1
        return True
