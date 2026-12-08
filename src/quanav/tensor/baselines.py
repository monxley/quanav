"""Baselines on the same error-state model: EKF (one Gaussian, chi^2 gate) and a particle filter."""

from __future__ import annotations

import math
import time

import numpy as np

from .gridfilter import Estimate, GridLog, hpd_contains
from .model import FilterModel

CHI2_99 = {1: 6.635, 2: 9.210}


class EKF:
    """State x = (s, c, psi, k). Linear except sin(psi); closures: nearest peak, 99 % chi^2 gate."""

    name = "ekf"

    def __init__(self, model: FilterModel, dt: float = 1.0):
        self.m, self.dt = model, dt
        self.x = np.zeros(4)
        self.P = np.diag([model.init_pos_sigma_m**2, model.init_pos_sigma_m**2,
                          model.heading_sigma**2, model.k_sigma0**2])
        self.log = GridLog()
        self.rejected = 0

    def predict(self):
        t0 = time.perf_counter()
        m, dt, v = self.m, self.dt, self.m.speed
        a = m.gm_decay(dt)
        s, c, psi, k = self.x
        self.x = np.array([s + v * dt * k, c + v * dt * math.sin(psi), a * psi, k])
        F = np.array([[1, 0, 0, v * dt], [0, 1, v * dt * math.cos(psi), 0], [0, 0, a, 0], [0, 0, 0, 1]])
        q_odo = m.odo_noise_m_rts**2 * dt
        Q = np.diag([q_odo, q_odo, m.gm_q(dt), m.k_rw_per_rts**2 * dt])
        self.P = F @ self.P @ F.T + Q
        self.log.t_predict.append(time.perf_counter() - t0)

    def _kf(self, H, z, R):
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        d2 = float(y @ np.linalg.solve(S, y))
        return y, S, d2

    def update(self, comps, pi0, axes="sc"):
        t0 = time.perf_counter()
        if axes == "sc":
            H = np.zeros((2, 4))
            H[0, 0] = H[1, 1] = 1
        else:
            H = np.zeros((1, 4))
            H[0, 0] = 1
        best = None
        for w, ms, ss, mc, sc in comps:
            z = np.array([ms, mc]) if axes == "sc" else np.array([ms])
            R = np.diag([ss**2, sc**2]) if axes == "sc" else np.array([[ss**2]])
            y, S, d2 = self._kf(H, z, R)
            score = math.log(w) - 0.5 * d2 - 0.5 * math.log(np.linalg.det(S))
            if best is None or score > best[0]:
                best = (score, y, S, d2)
        _, y, S, d2 = best
        if d2 <= CHI2_99[H.shape[0]]:
            Kg = self.P @ H.T @ np.linalg.inv(S)
            self.x = self.x + Kg @ y
            I_KH = np.eye(4) - Kg @ H
            R = S - H @ self.P @ H.T
            self.P = I_KH @ self.P @ I_KH.T + Kg @ R @ Kg.T
        else:
            self.rejected += 1
        self.log.t_update.append(time.perf_counter() - t0)

    def mean_sc(self) -> np.ndarray:
        return self.x[:2].copy()

    def estimate(self) -> Estimate:
        return Estimate(self.x.copy(), self.P[:2, :2].copy(), float(self.P[2, 2]))

    def memory_bytes(self) -> int:
        return int(self.x.nbytes + self.P.nbytes)


class ParticleFilter:
    """Bootstrap PF with the same mixture likelihood; systematic resampling at ESS < N/2."""

    name = "pf"

    def __init__(self, model: FilterModel, n: int = 2000, dt: float = 1.0, seed: int = 0,
                 area_m2: float = 800 * 400, len_m: float = 800, hpd_step_m: float = 5.0,
                 rough_k: float = 1.0):
        self.m, self.dt, self.n = model, dt, n
        self.rng = np.random.default_rng(seed)
        r = self.rng
        sp = model.init_pos_sigma_m
        self.X = np.column_stack([r.normal(0, sp, n), r.normal(0, sp, n),
                                  r.normal(0, model.heading_sigma, n), r.normal(0, model.k_sigma0, n)])
        self.w = np.full(n, 1.0 / n)
        self.area, self.len, self.h = area_m2, len_m, hpd_step_m
        self.log = GridLog()
        self.rough_k = rough_k

    def predict(self):
        t0 = time.perf_counter()
        m, dt, v, r, X = self.m, self.dt, self.m.speed, self.rng, self.X
        a = m.gm_decay(dt)
        q = m.odo_noise_m_rts * math.sqrt(dt)
        X[:, 0] += v * dt * X[:, 3] + r.normal(0, q, self.n)
        X[:, 1] += v * dt * np.sin(X[:, 2]) + r.normal(0, q, self.n)
        X[:, 2] = a * X[:, 2] + r.normal(0, math.sqrt(m.gm_q(dt)), self.n)
        X[:, 3] += r.normal(0, m.k_rw_per_rts * math.sqrt(dt), self.n)
        self.log.t_predict.append(time.perf_counter() - t0)

    def update(self, comps, pi0, axes="sc"):
        t0 = time.perf_counter()
        X = self.X
        wsum = sum(c[0] for c in comps)
        if axes == "sc":
            L = np.full(self.n, pi0 / self.area)
            for w, ms, ss, mc, sc in comps:
                L += (1 - pi0) * w / wsum * np.exp(-0.5 * (((X[:, 0] - ms) / ss) ** 2 + ((X[:, 1] - mc) / sc) ** 2)) \
                    / (2 * math.pi * ss * sc)
        else:
            L = np.full(self.n, pi0 / self.len)
            for w, ms, ss, _, _ in comps:
                L += (1 - pi0) * w / wsum * np.exp(-0.5 * ((X[:, 0] - ms) / ss) ** 2) / (math.sqrt(2 * math.pi) * ss)
        self.w = self.w * L
        tot = self.w.sum()
        self.w = self.w / tot if tot > 0 and np.isfinite(tot) else np.full(self.n, 1.0 / self.n)
        ess = 1.0 / np.sum(self.w**2)
        if ess < self.n / 2:
            u = (self.rng.random() + np.arange(self.n)) / self.n
            idx = np.minimum(np.searchsorted(np.cumsum(self.w), u), self.n - 1)
            self.X = self.X[idx].copy()
            self.w = np.full(self.n, 1.0 / self.n)
            # regularised PF (Musso, Oudjane, Le Gland 2001): Gaussian kernel jitter after resampling,
            # bandwidth rough_k * h_opt * std per state, h_opt = (4 / (N (d + 2)))^(1 / (d + 4)), d = 4
            h_opt = (4 / (self.n * 6)) ** (1 / 8)
            self.X += self.rng.normal(0, 1, (self.n, 4)) * (self.rough_k * h_opt * self.X.std(axis=0))
        self.log.t_update.append(time.perf_counter() - t0)

    def mean_sc(self) -> np.ndarray:
        return self.w @ self.X[:, :2]

    def estimate(self) -> Estimate:
        w, X = self.w, self.X
        mu = w @ X
        d = X[:, :2] - mu[:2]
        cov = (d * w[:, None]).T @ d
        var_psi = float(w @ (X[:, 2] - mu[2]) ** 2)
        # HPD on a histogram with the grid filters' step, centred on the mean
        h = self.h
        s_n = mu[0] + (np.arange(160) - 79.5) * h
        c_n = mu[1] + (np.arange(80) - 39.5) * h
        i = np.floor((X[:, 0] - s_n[0]) / h + 0.5).astype(int)
        j = np.floor((X[:, 1] - c_n[0]) / h + 0.5).astype(int)
        ok = (i >= 0) & (i < 160) & (j >= 0) & (j < 80)
        H = np.zeros((160, 80))
        np.add.at(H, (i[ok], j[ok]), w[ok])
        return Estimate(mu, cov, var_psi, H, s_n, c_n)

    def memory_bytes(self) -> int:
        return int(self.X.nbytes + self.w.nbytes)


__all__ = ["EKF", "ParticleFilter", "hpd_contains"]
