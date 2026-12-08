"""Grid filters over (k, s, c, psi): the TT (tensor-train) filter and the dense reference.

Spec (math notes, 08.12.2026): grid in the teach-pass frame; s +-400 m step 5 m, c +-200 m step 5 m,
psi +-5 deg step 0.25 deg, k +-3 % step 0.25 %. Prediction: subtract the mean drift (the window moves),
advect the rest with ``dp = -v dt [(k - kbar) d/ds + (sin psi - sin psibar) d/dc] p`` as a TT-matrix
(first-order upwind by default, monotone; Lax-Wendroff optional), Strang splitting with the separable
diffusion (half advection, diffusion, half advection), then TT-SVD rounding (eps 1e-3, r_max 16, 24
when multimodal). Update: ``L(x) = pi0 u + (1 - pi0) sum_j w_j N(x; mu_j, Sigma_j)``, every Gaussian a
rank-1 TT, Hadamard product, rounding. No cross approximation.

Core order is (k, s, c, psi): the couplings k-s and psi-c sit on neighbouring cores.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import tt as T
from .model import FilterModel

K, S, C, PSI = 0, 1, 2, 3


@dataclass
class GridSpec:
    s_half_m: float = 400.0
    s_step_m: float = 5.0
    c_half_m: float = 200.0
    c_step_m: float = 5.0
    psi_half_deg: float = 5.0
    psi_step_deg: float = 0.25
    k_half: float = 0.03
    k_step: float = 0.0025

    def axis(self, half, step):
        n = int(round(2 * half / step))
        return (np.arange(n) - (n - 1) / 2) * step

    @property
    def s_rel(self):
        return self.axis(self.s_half_m, self.s_step_m)

    @property
    def c_rel(self):
        return self.axis(self.c_half_m, self.c_step_m)

    @property
    def psi(self):
        return np.radians(self.axis(self.psi_half_deg, self.psi_step_deg))

    @property
    def k(self):
        return self.axis(self.k_half, self.k_step)

    @property
    def shape(self):
        return (len(self.k), len(self.s_rel), len(self.c_rel), len(self.psi))


def tridiag_diffusion(n: int, var_cells: float) -> np.ndarray:
    """Three-point stencil with exact variance ``var_cells`` per application (needs var <= 1)."""
    v = min(max(var_cells, 0.0), 1.0)
    M = np.eye(n) * (1 - v)
    i = np.arange(n - 1)
    M[i + 1, i] += v / 2
    M[i, i + 1] += v / 2
    return M


def gaussian_diffusion(n: int, var_cells: float) -> np.ndarray:
    if var_cells <= 1.0:
        return tridiag_diffusion(n, var_cells)
    x = np.arange(n)
    M = np.exp(-0.5 * (x[:, None] - x[None, :]) ** 2 / var_cells)
    return M / M.sum(axis=0, keepdims=True)


def splat_matrix(grid: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Mass-conserving linear splatting of node j to position target[j] (clipped to the grid)."""
    n = len(grid)
    h = grid[1] - grid[0]
    M = np.zeros((n, n))
    pos = np.clip((target - grid[0]) / h, 0, n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    w = pos - lo
    for j in range(n):
        M[lo[j], j] += 1 - w[j]
        M[hi[j], j] += w[j]
    return M


def shift_matrix(n: int, m: int) -> np.ndarray:
    """New window = old window moved by +m cells: new[i] = old[i + m] (zero fill)."""
    M = np.zeros((n, n))
    for i in range(n):
        j = i + m
        if 0 <= j < n:
            M[i, j] = 1.0
    return M


def lw_mats(n: int):
    """Central difference and second difference (zero boundary) for Lax-Wendroff."""
    D1 = np.zeros((n, n))
    D2 = -2 * np.eye(n)
    i = np.arange(n - 1)
    D1[i, i + 1] = 0.5
    D1[i + 1, i] = -0.5
    D2[i, i + 1] = 1
    D2[i + 1, i] = 1
    return D1, D2


def upwind_mats(n: int):
    """Backward and forward differences (zero boundary) for first-order upwind advection."""
    Db = np.eye(n)
    Df = -np.eye(n)
    i = np.arange(n - 1)
    Db[i + 1, i] = -1
    Df[i, i + 1] = 1
    return Db, Df


def advection_terms(Cs, Cc, scheme, mats):
    """List of (coef_k_or_psi, axis_pair, matrix) for p' = p + sum coef (x) M p."""
    (D1s, D2s, Dbs, Dfs), (D1c, D2c, Dbc, Dfc) = mats
    if scheme == "lw":
        return [(K, -Cs, S, D1s), (K, Cs**2 / 2, S, D2s), (PSI, -Cc, C, D1c), (PSI, Cc**2 / 2, C, D2c)]
    # upwind: u>0 uses the backward difference, u<0 the forward one (monotone for |C| <= 1)
    return [(K, -np.clip(Cs, 0, None), S, Dbs), (K, -np.clip(Cs, None, 0), S, Dfs),
            (PSI, -np.clip(Cc, 0, None), C, Dbc), (PSI, -np.clip(Cc, None, 0), C, Dfc)]


def density_vec(x: np.ndarray, mu: float, sigma: float, h: float) -> np.ndarray:
    """Cell-averaged Gaussian density on nodes x (variance inflated by h^2/12), normalised to integrate to 1."""
    s2 = sigma**2 + h * h / 12
    g = np.exp(-0.5 * (x - mu) ** 2 / s2)
    tot = g.sum() * h
    return g / tot if tot > 0 else g


@dataclass
class Estimate:
    mean: np.ndarray          # s, c, psi, k
    cov_pos: np.ndarray       # 2x2 (s, c)
    var_psi: float
    marg_sc: np.ndarray | None = None   # dense (s, c) marginal, normalised, for HPD
    s_nodes: np.ndarray | None = None
    c_nodes: np.ndarray | None = None


def hpd_contains(marg: np.ndarray, i: int, j: int, level: float = 0.95) -> bool:
    if not (0 <= i < marg.shape[0] and 0 <= j < marg.shape[1]):
        return False
    p = np.clip(marg, 0, None).ravel()
    tot = p.sum()
    if tot <= 0:
        return False
    srt = np.sort(p)[::-1]
    cum = np.cumsum(srt) / tot
    thr = srt[min(int(np.searchsorted(cum, level)), len(srt) - 1)]
    return bool(marg[i, j] >= thr)


def count_peaks(v: np.ndarray, rel: float = 0.05, min_sep: int = 4) -> int:
    v = np.clip(v, 0, None)
    if v.max() <= 0:
        return 0
    thr = rel * v.max()
    idx = [i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] > v[i + 1] and v[i] >= thr]
    peaks = []
    for i in sorted(idx, key=lambda i: -v[i]):
        if all(abs(i - p) >= min_sep for p in peaks):
            peaks.append(i)
    return len(peaks)


@dataclass
class GridLog:
    ranks: list = field(default_factory=list)
    round_loss: list = field(default_factory=list)
    neg_mass: list = field(default_factory=list)
    edge_loss: float = 0.0
    t_predict: list = field(default_factory=list)
    t_update: list = field(default_factory=list)


class _GridBase:
    """Shared bookkeeping: the window origin (o_s, o_c) and operators."""

    def __init__(self, model: FilterModel, spec: GridSpec, dt: float):
        self.m, self.g, self.dt = model, spec, dt
        self.o_s = 0.0
        self.o_c = 0.0
        self.kbar = 0.0
        self.psibar = 0.0
        self.log = GridLog()
        n_k, n_s, n_c, n_psi = spec.shape
        self.scheme = "upwind"   # monotone; "lw" (Lax-Wendroff) is sharper but goes negative on sub-cell peaks
        self.strang = True
        self._mats = (lw_mats(n_s) + upwind_mats(n_s), lw_mats(n_c) + upwind_mats(n_c))
        self.skipped_updates = 0
        a = model.gm_decay(dt)
        h_psi = spec.psi[1] - spec.psi[0]
        Mpsi = gaussian_diffusion(n_psi, model.gm_q(dt) / h_psi**2) @ splat_matrix(spec.psi, a * spec.psi)
        h_k = spec.k[1] - spec.k[0]
        Mk = gaussian_diffusion(n_k, (model.k_rw_per_rts**2 * dt) / h_k**2)
        var_odo = model.odo_noise_m_rts**2 * dt
        self.diff = {K: Mk, S: gaussian_diffusion(n_s, var_odo / spec.s_step_m**2),
                     C: gaussian_diffusion(n_c, var_odo / spec.c_step_m**2), PSI: Mpsi}
        self.area = n_s * spec.s_step_m * n_c * spec.c_step_m
        self.len_s = n_s * spec.s_step_m

    def nodes(self):
        return self.o_s + self.g.s_rel, self.o_c + self.g.c_rel

    def courant(self):
        v, dt = self.m.speed, self.dt
        Cs = v * dt * (self.g.k - self.kbar) / self.g.s_step_m
        Cc = v * dt * (np.sin(self.g.psi) - math.sin(self.psibar)) / self.g.c_step_m
        return Cs, Cc

    def _advance_origin(self):
        v, dt = self.m.speed, self.dt
        self.o_s += v * dt * self.kbar
        self.o_c += v * dt * math.sin(self.psibar)

    def _moments(self, marg_sc, m_psi, m_k):
        s_n, c_n = self.nodes()
        p = np.clip(marg_sc, 0, None)
        tot = p.sum()
        p = p / tot
        ps, pc = p.sum(1), p.sum(0)
        ms, mc = ps @ s_n, pc @ c_n
        vs = ps @ (s_n - ms) ** 2
        vc = pc @ (c_n - mc) ** 2
        csc = (s_n - ms) @ p @ (c_n - mc)
        mp = np.clip(m_psi, 0, None)
        mp = mp / mp.sum()
        mk = np.clip(m_k, 0, None)
        mk = mk / mk.sum()
        mpsi = mp @ self.g.psi
        vpsi = mp @ (self.g.psi - mpsi) ** 2
        mkk = mk @ self.g.k
        cov = np.array([[vs, csc], [csc, vc]]) + np.eye(2) * (self.g.s_step_m**2 / 12)
        var_psi = float(vpsi + (self.g.psi_step_deg * math.pi / 180) ** 2 / 12)
        return Estimate(np.array([ms, mc, mpsi, mkk]), cov, var_psi, p, s_n, c_n)

    def _lik_factors(self, comps, pi0, axes):
        """Vectors for the mixture likelihood. comps: list of (w, mu_s, sig_s, mu_c, sig_c);
        mu_c None => no cross-track information (magnetic)."""
        s_n, c_n = self.nodes()
        hs, hc = self.g.s_step_m, self.g.c_step_m
        n_k, n_s, n_c, n_psi = self.g.shape
        ones = [np.ones(n_k), None, None, np.ones(n_psi)]
        terms = []
        if axes == "sc":
            u = pi0 / self.area
            terms.append((u, np.ones(n_s), np.ones(n_c)))
            wsum = sum(c[0] for c in comps)
            for w, ms, ss, mc, sc in comps:
                terms.append(((1 - pi0) * w / wsum, density_vec(s_n, ms, ss, hs), density_vec(c_n, mc, sc, hc)))
        else:
            u = pi0 / self.len_s
            terms.append((u, np.ones(n_s), np.ones(n_c)))
            wsum = sum(c[0] for c in comps)
            for w, ms, ss, _, _ in comps:
                terms.append(((1 - pi0) * w / wsum, density_vec(s_n, ms, ss, hs), np.ones(n_c)))
        return ones, terms

    def _recentre_shift(self, est):
        """Integer window shift so that the mean stays near the centre. Returns (m_s, m_c)."""
        hs, hc = self.g.s_step_m, self.g.c_step_m
        ms = int(round((est.mean[0] - self.o_s) / hs))
        mc = int(round((est.mean[1] - self.o_c) / hc))
        ms = ms if abs(ms) >= 2 else 0
        mc = mc if abs(mc) >= 2 else 0
        self.o_s += ms * hs
        self.o_c += mc * hc
        return ms, mc


class TTGridFilter(_GridBase):
    """4-D TT grid filter over (k, s, c, psi)."""

    name = "tt"

    def __init__(self, model: FilterModel, spec: GridSpec | None = None, dt: float = 1.0,
                 eps: float = 1e-3, rmax: int = 16, rmax_multi: int = 24):
        super().__init__(model, spec or GridSpec(), dt)
        self.eps, self.rmax_base, self.rmax_multi = eps, rmax, rmax_multi
        self.rmax = rmax
        g = self.g
        hs, hc = g.s_step_m, g.c_step_m
        pk = np.exp(-0.5 * (g.k / max(model.k_sigma0, 1e-6)) ** 2)
        ppsi = np.exp(-0.5 * (g.psi / model.heading_sigma) ** 2)
        ps = density_vec(g.s_rel, 0.0, model.init_pos_sigma_m, hs)
        pc = density_vec(g.c_rel, 0.0, model.init_pos_sigma_m, hc)
        self.tt = T.rank1([pk / pk.sum(), ps * hs, pc * hc, ppsi / ppsi.sum()])
        self._est = None
        self._refresh()

    # --- helpers
    def _normalise(self):
        z = T.total(self.tt)
        if not np.isfinite(z) or z <= 0:
            raise FloatingPointError("TT mass is not positive")
        self.tt = T.scale(self.tt, 1.0 / z)

    def _round(self):
        self.tt, loss = T.round_tt(self.tt, self.eps, self.rmax)
        self.log.ranks.append(max(T.ranks(self.tt)))
        self.log.round_loss.append(loss)

    def _refresh(self):
        m_sc = T.marginal(self.tt, [S, C])
        m_psi = T.marginal(self.tt, [PSI])
        m_k = T.marginal(self.tt, [K])
        tot = np.abs(m_sc).sum()
        self.log.neg_mass.append(float(-np.clip(m_sc, None, 0).sum() / tot) if tot > 0 else 0.0)
        self._est = self._moments(m_sc, m_psi, m_k)
        self.kbar, self.psibar = float(self._est.mean[3]), float(self._est.mean[2])
        multi = count_peaks(m_sc.sum(1)) > 1 or count_peaks(m_sc.sum(0)) > 1
        self.rmax = self.rmax_multi if multi else self.rmax_base

    def _advect(self, x, Cs, Cc):
        terms = [x] + [T.apply_modes(x, {ax: np.diag(coef), ax2: M})
                       for ax, coef, ax2, M in advection_terms(Cs, Cc, self.scheme, self._mats)]
        return T.add_many(terms)

    # --- filter interface
    def predict(self):
        t0 = time.perf_counter()
        Cs, Cc = self.courant()
        if self.strang:  # half advection, diffusion, half advection (spec sec. 2)
            self.tt = self._advect(self.tt, Cs / 2, Cc / 2)
            self._round()
            self.tt = self._advect(T.apply_modes(self.tt, self.diff), Cs / 2, Cc / 2)
        else:  # Lie splitting: advection, then diffusion
            self.tt = T.apply_modes(self._advect(self.tt, Cs, Cc), self.diff)
        self._advance_origin()
        self._round()
        self._normalise()
        self._refresh()
        self.log.t_predict.append(time.perf_counter() - t0)

    def update(self, comps, pi0, axes="sc"):
        t0 = time.perf_counter()
        ones, terms = self._lik_factors(comps, pi0, axes)
        lik = T.add_many([T.rank1([ones[0] * w, vs, vc, ones[3]]) for w, vs, vc in terms])
        new = T.hadamard(self.tt, lik)
        z = T.total(new)
        if not np.isfinite(z) or z <= 0:  # guard: keep the prior, log it
            self.skipped_updates += 1
            self.log.t_update.append(time.perf_counter() - t0)
            return
        self.tt = T.scale(new, 1.0 / z)
        self._round()
        self._normalise()
        self._refresh()
        ms, mc = self._recentre_shift(self._est)
        if ms or mc:
            n_k, n_s, n_c, n_psi = self.g.shape
            self.tt = T.apply_modes(self.tt, {S: shift_matrix(n_s, ms), C: shift_matrix(n_c, mc)})
            lost = 1 - T.total(self.tt)
            self.log.edge_loss += max(lost, 0.0)
            self._normalise()
            self._refresh()
        self.log.t_update.append(time.perf_counter() - t0)

    def estimate(self) -> Estimate:
        return self._est

    def mean_sc(self) -> np.ndarray:
        return self._est.mean[:2]

    def memory_bytes(self) -> int:
        return T.nbytes(self.tt)


class DenseGridFilter(_GridBase):
    """Same operators on a dense ndarray (no rounding): the accuracy reference for the TT filter."""

    name = "dense"

    def __init__(self, model: FilterModel, spec: GridSpec | None = None, dt: float = 1.0):
        super().__init__(model, spec or GridSpec(), dt)
        g = self.g
        pk = np.exp(-0.5 * (g.k / max(model.k_sigma0, 1e-6)) ** 2)
        ppsi = np.exp(-0.5 * (g.psi / model.heading_sigma) ** 2)
        ps = density_vec(g.s_rel, 0.0, model.init_pos_sigma_m, g.s_step_m)
        pc = density_vec(g.c_rel, 0.0, model.init_pos_sigma_m, g.c_step_m)
        self.P = np.einsum("a,b,c,d->abcd", pk / pk.sum(), ps / ps.sum(), pc / pc.sum(), ppsi / ppsi.sum())
        self._refresh()

    def _advect(self, P, Cs, Cc):
        new = P.copy()
        for ax, coef, ax2, M in advection_terms(Cs, Cc, self.scheme, self._mats):
            dP = np.moveaxis(np.tensordot(M, np.moveaxis(P, ax2, 0), axes=(1, 0)), 0, ax2)
            shape = [1, 1, 1, 1]
            shape[ax] = -1
            new += coef.reshape(shape) * dP
        return new

    def _apply(self, k, M):
        self.P = np.moveaxis(np.tensordot(M, np.moveaxis(self.P, k, 0), axes=(1, 0)), 0, k)

    def _refresh(self):
        neg = -np.clip(self.P, None, 0).sum() / np.abs(self.P).sum()
        self.log.neg_mass.append(float(neg))
        self.P = np.clip(self.P, 0, None)
        self.P /= self.P.sum()
        self._est = self._moments(self.P.sum(axis=(0, 3)), self.P.sum(axis=(0, 1, 2)), self.P.sum(axis=(1, 2, 3)))
        self.kbar, self.psibar = float(self._est.mean[3]), float(self._est.mean[2])

    def predict(self):
        t0 = time.perf_counter()
        Cs, Cc = self.courant()
        if self.strang:
            self.P = self._advect(self.P, Cs / 2, Cc / 2)
            for k, M in self.diff.items():
                self._apply(k, M)
            self.P = self._advect(self.P, Cs / 2, Cc / 2)
        else:
            self.P = self._advect(self.P, Cs, Cc)
            for k, M in self.diff.items():
                self._apply(k, M)
        self._advance_origin()
        self._refresh()
        self.log.t_predict.append(time.perf_counter() - t0)

    def update(self, comps, pi0, axes="sc"):
        t0 = time.perf_counter()
        ones, terms = self._lik_factors(comps, pi0, axes)
        L = sum(w * np.outer(vs, vc) for w, vs, vc in terms)
        self.P = self.P * L[None, :, :, None]
        self._refresh()
        ms, mc = self._recentre_shift(self._est)
        if ms or mc:
            n_k, n_s, n_c, n_psi = self.g.shape
            self._apply(S, shift_matrix(n_s, ms))
            self._apply(C, shift_matrix(n_c, mc))
            self.log.edge_loss += max(1 - self.P.sum(), 0.0)
            self._refresh()
        self.log.t_update.append(time.perf_counter() - t0)

    def estimate(self) -> Estimate:
        return self._est

    def mean_sc(self) -> np.ndarray:
        return self._est.mean[:2]

    def memory_bytes(self) -> int:
        return int(self.P.nbytes)
