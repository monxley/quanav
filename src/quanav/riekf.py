"""Right-invariant EKF on SE_2(3) with IMU biases and heading-drift bias b_ψ.

The navigation state is X = (R, v, p) ∈ SE_2(3) (Barrau & Bonnabel).
The right-invariant error η = X̂ X⁻¹ makes the IMU error dynamics
autonomous in the bias-free case: the process Jacobian

    A = [[0, 0, 0],
         [(g)×, 0, 0],
         [0, I, 0]]

does not depend on the estimated trajectory. Gyro/accel biases and the
magnetometer heading-drift bias b_ψ are estimated as Euclidean
parameters (the imperfect InEKF of Hartley et al.).

Error-state ordering (16):
    ξ_R (3), ξ_v (3), ξ_p (3), b_g (3), b_a (3), b_ψ (1)

A Euclidean error-state EKF with the same measurements is provided as
the inconsistent baseline (`EuclideanEKF`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .se23 import (
    G_NED,
    right_invariant_error,
    rot_ned_yaw,
    se23_adjoint,
    se23_exp,
    se23_make,
    se23_split,
    skew,
    so3_exp,
    so3_log,
    wrap_pi,
    yaw_of,
)

DIM = 16
IX_R, IX_V, IX_P = slice(0, 3), slice(3, 6), slice(6, 9)
IX_BG, IX_BA, IX_BPSI = slice(9, 12), slice(12, 15), 15


def _symmetrize(P: np.ndarray) -> np.ndarray:
    return 0.5 * (P + P.T)


def _joseph(P: np.ndarray, K: np.ndarray, H: np.ndarray, R: np.ndarray) -> np.ndarray:
    I_KH = np.eye(P.shape[0]) - K @ H
    return _symmetrize(I_KH @ P @ I_KH.T + K @ R @ K.T)


@dataclass
class RIEKFConfig:
    gyro_noise: float = 0.015 * math.pi / 180.0     # rad/s/√Hz
    accel_noise: float = 230e-6 * 9.80665           # m/s²/√Hz
    gyro_bias_rw: float = 1e-5                      # rad/s/√s
    accel_bias_rw: float = 5e-5                     # m/s²/√s
    heading_bias_rw: float = 1e-5                   # rad/√s
    init_att_sigma: float = math.radians(2.0)
    init_vel_sigma: float = 0.2
    init_pos_sigma: float = 3.0
    init_bg_sigma: float = math.radians(0.05)
    init_ba_sigma: float = 0.02
    init_bpsi_sigma: float = math.radians(5.0)
    pos_sigma: float = 1.0
    vel_sigma: float = 0.15
    heading_sigma: float = math.radians(1.0)
    flow_sigma: float = 0.20
    gate_chi2: float = 16.27                        # χ² 3 dof, 99.9 %; scalar uses 10.83
    gravity: np.ndarray = field(default_factory=lambda: G_NED.copy())


class RightInvariantEKF:
    """Discrete RI-EKF on SE_2(3) × R^7 (biases + heading drift)."""

    def __init__(self, cfg: RIEKFConfig, R0, v0, p0, bg0=None, ba0=None, bpsi0: float = 0.0):
        self.cfg = cfg
        self.R = np.asarray(R0, float).reshape(3, 3).copy()
        self.v = np.asarray(v0, float).reshape(3).copy()
        self.p = np.asarray(p0, float).reshape(3).copy()
        self.bg = np.zeros(3) if bg0 is None else np.asarray(bg0, float).reshape(3).copy()
        self.ba = np.zeros(3) if ba0 is None else np.asarray(ba0, float).reshape(3).copy()
        self.bpsi = float(bpsi0)
        self.P = np.diag(
            [cfg.init_att_sigma**2] * 3
            + [cfg.init_vel_sigma**2] * 3
            + [cfg.init_pos_sigma**2] * 3
            + [cfg.init_bg_sigma**2] * 3
            + [cfg.init_ba_sigma**2] * 3
            + [cfg.init_bpsi_sigma**2]
        )
        self.updates = 0
        self.rejected = 0
        self.last_innov_chi2 = 0.0

    @property
    def X(self) -> np.ndarray:
        return se23_make(self.R, self.v, self.p)

    @property
    def yaw(self) -> float:
        return yaw_of(self.R)

    def pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return self.R.copy(), self.v.copy(), self.p.copy()

    def _A(self) -> np.ndarray:
        g = self.cfg.gravity
        A = np.zeros((DIM, DIM))
        A[IX_V, IX_R] = skew(g)
        A[IX_P, IX_V] = np.eye(3)
        A[IX_R, IX_BG] = -self.R
        A[IX_V, IX_BG] = -skew(self.v) @ self.R
        A[IX_V, IX_BA] = -self.R
        A[IX_P, IX_BG] = -skew(self.p) @ self.R
        return A

    def predict(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> None:
        c = self.cfg
        w = np.asarray(gyro, float).reshape(3) - self.bg
        a = np.asarray(accel, float).reshape(3) - self.ba
        self.R = self.R @ so3_exp(w * dt)
        acc_n = self.R @ a + c.gravity
        self.p = self.p + self.v * dt + 0.5 * acc_n * dt * dt
        self.v = self.v + acc_n * dt
        A = self._A()
        F = np.eye(DIM) + A * dt + 0.5 * (A @ A) * dt * dt
        Ad = se23_adjoint(self.X)
        Qc = np.zeros((9, 9))
        Qc[0:3, 0:3] = np.eye(3) * (c.gyro_noise**2)
        Qc[3:6, 3:6] = np.eye(3) * (c.accel_noise**2)
        Q = np.zeros((DIM, DIM))
        Q[0:9, 0:9] = Ad @ Qc @ Ad.T * dt
        Q[IX_BG, IX_BG] = np.eye(3) * (c.gyro_bias_rw**2 * dt)
        Q[IX_BA, IX_BA] = np.eye(3) * (c.accel_bias_rw**2 * dt)
        Q[IX_BPSI, IX_BPSI] = c.heading_bias_rw**2 * dt
        self.P = _symmetrize(F @ self.P @ F.T + Q)

    def _update(self, y: np.ndarray, H: np.ndarray, Rm: np.ndarray, gate: float | None) -> bool:
        y = np.asarray(y, float).reshape(-1)
        S = H @ self.P @ H.T + Rm
        try:
            Sinv_y = np.linalg.solve(S, y)
        except np.linalg.LinAlgError:
            self.rejected += 1
            return False
        d2 = float(y @ Sinv_y)
        self.last_innov_chi2 = d2
        if gate is not None and d2 > gate:
            self.rejected += 1
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        self._inject(-dx)  # y ≈ H ξ  ⇒  ξ⁺ = ξ − K y, and X̂ ≈ exp(ξ) X
        self.P = _joseph(self.P, K, H, Rm)
        self.updates += 1
        return True

    def _inject(self, dxi: np.ndarray) -> None:
        """Apply a right-invariant correction X ← exp(dξ) X̂ and Euclidean biases."""
        dX = se23_exp(dxi[0:9])
        X = dX @ self.X
        self.R, self.v, self.p = se23_split(X)
        self.bg = self.bg + dxi[IX_BG]
        self.ba = self.ba + dxi[IX_BA]
        self.bpsi = float(self.bpsi + dxi[IX_BPSI])
        # re-orthonormalise
        U, _, Vt = np.linalg.svd(self.R)
        self.R = U @ Vt
        if np.linalg.det(self.R) < 0:
            U[:, -1] *= -1
            self.R = U @ Vt

    def update_position(self, z_ned: np.ndarray, sigma: float | None = None) -> bool:
        sig = self.cfg.pos_sigma if sigma is None else sigma
        z = np.asarray(z_ned, float).reshape(3)
        y = z - self.p
        H = np.zeros((3, DIM))
        H[:, IX_R] = skew(self.p)
        H[:, IX_P] = -np.eye(3)
        Rm = np.eye(3) * sig**2
        return self._update(y, H, Rm, gate=self.cfg.gate_chi2)

    def update_velocity(self, z_ned: np.ndarray, sigma: float | None = None) -> bool:
        sig = self.cfg.vel_sigma if sigma is None else sigma
        z = np.asarray(z_ned, float).reshape(3)
        y = z - self.v
        H = np.zeros((3, DIM))
        H[:, IX_R] = skew(self.v)
        H[:, IX_V] = -np.eye(3)
        return self._update(y, H, np.eye(3) * sig**2, gate=self.cfg.gate_chi2)

    def update_heading(self, z_yaw: float, sigma: float | None = None) -> bool:
        """Magnetometer / compass yaw: z = ψ + b_ψ + n."""
        sig = self.cfg.heading_sigma if sigma is None else sigma
        y = np.array([wrap_pi(z_yaw - self.yaw - self.bpsi)])
        H = np.zeros((1, DIM))
        H[0, 2] = -1.0  # world-z (down) component of the RI attitude error
        H[0, IX_BPSI] = -1.0
        return self._update(y, H, np.array([[sig**2]]), gate=10.83)

    def update_heading_bias(self, z_bpsi: float, sigma: float = math.radians(0.6)) -> bool:
        """Direct b_ψ measurement from the 90° home calibration leg."""
        # error form: ξ_bψ = bψ_hat − bψ,  y = z − bψ_hat ≈ −ξ_bψ
        y = np.array([float(z_bpsi) - self.bpsi])
        H = np.zeros((1, DIM))
        H[0, IX_BPSI] = -1.0
        return self._update(y, H, np.array([[sigma**2]]), gate=10.83)

    def update_flow_body(self, z_body: np.ndarray, sigma: float | None = None) -> bool:
        """Optical-flow / air-relative body velocity z ≈ Rᵀ v."""
        sig = self.cfg.flow_sigma if sigma is None else sigma
        z = np.asarray(z_body, float).reshape(3)
        h = self.R.T @ self.v
        y = z - h
        # z = Rᵀ v = h − R̂ᵀ ξ_v  (first-order right-invariant)
        H = np.zeros((3, DIM))
        H[:, IX_V] = -self.R.T
        return self._update(y, H, np.eye(3) * sig**2, gate=self.cfg.gate_chi2)

    def nees(self, R, v, p, bg=None, ba=None, bpsi: float = 0.0) -> float:
        """Normalised NEES using the right-invariant error (ideal mean = 1)."""
        X = se23_make(R, v, p)
        xi = right_invariant_error(self.X, X)
        e = np.zeros(DIM)
        e[0:9] = xi
        e[IX_BG] = self.bg - (np.zeros(3) if bg is None else np.asarray(bg, float).reshape(3))
        e[IX_BA] = self.ba - (np.zeros(3) if ba is None else np.asarray(ba, float).reshape(3))
        e[IX_BPSI] = self.bpsi - float(bpsi)
        try:
            raw = float(e @ np.linalg.solve(self.P, e))
        except np.linalg.LinAlgError:
            return float("nan")
        return raw / DIM

    def confidence(self) -> float:
        """Scalar in (0, 1]: high when position and heading uncertainty are small."""
        pos_sig = math.sqrt(max(float(np.trace(self.P[IX_P, IX_P]) / 3.0), 1e-12))
        yaw_sig = math.sqrt(max(float(self.P[2, 2] + self.P[IX_BPSI, IX_BPSI]), 1e-12))
        return float(1.0 / (1.0 + pos_sig / 8.0 + yaw_sig / math.radians(8.0)))


class EuclideanEKF:
    """Standard Euclidean error-state EKF (inconsistent baseline).

    State x = [p(3), v(3), rpy(3), bg(3), ba(3), b_ψ]. Jacobians are
    evaluated at the current estimate, so a large heading error makes
    the covariance disagree with the true error (NEES ≫ 1).
    """

    def __init__(self, cfg: RIEKFConfig, R0, v0, p0, bg0=None, ba0=None, bpsi0: float = 0.0):
        self.cfg = cfg
        self.p = np.asarray(p0, float).reshape(3).copy()
        self.v = np.asarray(v0, float).reshape(3).copy()
        self.R = np.asarray(R0, float).reshape(3, 3).copy()
        self.bg = np.zeros(3) if bg0 is None else np.asarray(bg0, float).reshape(3).copy()
        self.ba = np.zeros(3) if ba0 is None else np.asarray(ba0, float).reshape(3).copy()
        self.bpsi = float(bpsi0)
        self.P = np.diag(
            [cfg.init_pos_sigma**2] * 3
            + [cfg.init_vel_sigma**2] * 3
            + [cfg.init_att_sigma**2] * 3
            + [cfg.init_bg_sigma**2] * 3
            + [cfg.init_ba_sigma**2] * 3
            + [cfg.init_bpsi_sigma**2]
        )
        self.updates = 0
        self.rejected = 0

    @property
    def yaw(self) -> float:
        return yaw_of(self.R)

    def predict(self, gyro: np.ndarray, accel: np.ndarray, dt: float) -> None:
        c = self.cfg
        w = np.asarray(gyro, float).reshape(3) - self.bg
        a = np.asarray(accel, float).reshape(3) - self.ba
        self.R = self.R @ so3_exp(w * dt)
        acc_n = self.R @ a + c.gravity
        self.p = self.p + self.v * dt + 0.5 * acc_n * dt * dt
        self.v = self.v + acc_n * dt
        F = np.eye(DIM)
        # Euclidean order: p, v, rpy, bg, ba, bpsi
        F[0:3, 3:6] = np.eye(3) * dt
        F[3:6, 6:9] = -self.R @ skew(a) * dt
        F[3:6, 12:15] = -self.R * dt
        F[6:9, 9:12] = -np.eye(3) * dt
        Q = np.zeros((DIM, DIM))
        Q[3:6, 3:6] = np.eye(3) * (c.accel_noise**2 * dt)
        Q[6:9, 6:9] = np.eye(3) * (c.gyro_noise**2 * dt)
        Q[9:12, 9:12] = np.eye(3) * (c.gyro_bias_rw**2 * dt)
        Q[12:15, 12:15] = np.eye(3) * (c.accel_bias_rw**2 * dt)
        Q[15, 15] = c.heading_bias_rw**2 * dt
        self.P = _symmetrize(F @ self.P @ F.T + Q)

    def _update(self, y, H, Rm, gate) -> bool:
        y = np.asarray(y, float).reshape(-1)
        S = H @ self.P @ H.T + Rm
        d2 = float(y @ np.linalg.solve(S, y))
        if gate is not None and d2 > gate:
            self.rejected += 1
            return False
        K = self.P @ H.T @ np.linalg.inv(S)
        dx = K @ y
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        self.R = so3_exp(dx[6:9]) @ self.R
        self.bg = self.bg + dx[9:12]
        self.ba = self.ba + dx[12:15]
        self.bpsi = float(self.bpsi + dx[15])
        self.P = _joseph(self.P, K, H, Rm)
        self.updates += 1
        return True

    def update_position(self, z_ned, sigma=None) -> bool:
        sig = self.cfg.pos_sigma if sigma is None else sigma
        y = np.asarray(z_ned, float).reshape(3) - self.p
        H = np.zeros((3, DIM))
        H[:, 0:3] = np.eye(3)
        return self._update(y, H, np.eye(3) * sig**2, self.cfg.gate_chi2)

    def update_velocity(self, z_ned, sigma=None) -> bool:
        sig = self.cfg.vel_sigma if sigma is None else sigma
        y = np.asarray(z_ned, float).reshape(3) - self.v
        H = np.zeros((3, DIM))
        H[:, 3:6] = np.eye(3)
        return self._update(y, H, np.eye(3) * sig**2, self.cfg.gate_chi2)

    def update_heading(self, z_yaw, sigma=None) -> bool:
        sig = self.cfg.heading_sigma if sigma is None else sigma
        y = np.array([wrap_pi(z_yaw - self.yaw - self.bpsi)])
        H = np.zeros((1, DIM))
        H[0, 8] = 1.0  # yaw ≈ rpy z for near-level flight
        H[0, 15] = 1.0
        return self._update(y, H, np.array([[sig**2]]), 10.83)

    def update_flow_body(self, z_body, sigma=None) -> bool:
        sig = self.cfg.flow_sigma if sigma is None else sigma
        z = np.asarray(z_body, float).reshape(3)
        h = self.R.T @ self.v
        y = z - h
        H = np.zeros((3, DIM))
        H[:, 3:6] = self.R.T
        H[:, 6:9] = -skew(h)
        return self._update(y, H, np.eye(3) * sig**2, self.cfg.gate_chi2)

    def nees(self, R, v, p, bg=None, ba=None, bpsi: float = 0.0) -> float:
        e = np.zeros(DIM)
        e[0:3] = self.p - np.asarray(p, float).reshape(3)
        e[3:6] = self.v - np.asarray(v, float).reshape(3)
        e[6:9] = so3_log(self.R @ np.asarray(R, float).reshape(3, 3).T)
        e[9:12] = self.bg - (np.zeros(3) if bg is None else np.asarray(bg, float).reshape(3))
        e[12:15] = self.ba - (np.zeros(3) if ba is None else np.asarray(ba, float).reshape(3))
        e[15] = self.bpsi - float(bpsi)
        raw = float(e @ np.linalg.solve(self.P, e))
        return raw / DIM


def make_level_state(yaw: float, v_ned, p_ned):
    return rot_ned_yaw(yaw), np.asarray(v_ned, float).reshape(3), np.asarray(p_ned, float).reshape(3)
