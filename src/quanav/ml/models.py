"""Estimators: physical VDM baseline, dense MLP, tensor-train MLP (pure numpy, CPU, Adam).

PyTorch is not used on purpose: the networks are tiny, numpy keeps the dependency list unchanged, and the TT layer
gradients are written out by hand (checked against finite differences in ``tests/test_ml_wind.py``).

Tensor-train layer: a (m1*m2) x (n1*n2) weight matrix stored as two cores ``G1[m1, n1, r]`` and ``G2[r, m2, n2]``,
``W[(i,j),(a,c)] = sum_r G1[i,a,r] G2[r,j,c]`` (TT-matrix format, Novikov et al., *Tensorizing neural networks*,
NeurIPS 2015). Parameters: ``r (m1 n1 + m2 n2)`` instead of ``m1 m2 n1 n2``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .features import FEATURE_NAMES

# --------------------------------------------------------------------------------------------- utilities


@dataclass
class Standardizer:
    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, a: np.ndarray) -> Standardizer:
        s = a.std(0)
        s = np.where(s < 1e-9, 1.0, s)
        return cls(a.mean(0), s)

    def __call__(self, a: np.ndarray) -> np.ndarray:
        return (a - self.mean) / self.std

    def inverse(self, a: np.ndarray) -> np.ndarray:
        return a * self.std + self.mean


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - b) ** 2)))


# --------------------------------------------------------------------------------------------- VDM baseline

_I_F = [FEATURE_NAMES.index("f_last_x"), FEATURE_NAMES.index("f_last_y")]
_I_RPM = FEATURE_NAMES.index("rpm_last")
_I_RP = [FEATURE_NAMES.index("roll_last"), FEATURE_NAMES.index("pitch_last")]


@dataclass
class VDM:
    """Physical baseline: the accelerometer in the propeller plane senses the rotor drag, ``f_xy = -d_xy r v_a,xy``
    (r = rotor-speed ratio), so ``v_a,b = -f_xy / (d r)``. No wind output (wind prediction = the training mean).

    ``d`` is the literature value (isotropic, ``VehicleParams.d_nom``) or fitted by least squares on training logs.
    """

    d: np.ndarray
    wind_mean: np.ndarray
    name: str = "VDM"
    omega_hover: float = 470.0
    train_time_s: float = 0.0

    def n_params(self) -> int:
        return 2          # d_x, d_y (the literature variant has one value, but it is stored per axis)

    def flops(self) -> int:
        return 4

    def predict(self, X: np.ndarray) -> np.ndarray:
        """``X``: the 32-column feature matrix of ``features.build_windows``. Returns (M, 6) targets."""
        f_xy, rpm = X[:, _I_F], X[:, _I_RPM]
        r = rpm / self.omega_hover
        out = np.zeros((X.shape[0], 6))
        vb = -f_xy / (self.d[None, :] * r[:, None])           # air velocity in the propeller plane
        # level-frame horizontal velocity, assuming zero vertical air velocity (altitude hold, no vertical wind):
        # R = Rx(roll) Ry(pitch);  (R v)_z = 0 fixes the body-z component
        ph, th = X[:, _I_RP[0]], X[:, _I_RP[1]]
        cph, sph, cth, sth = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th)
        vbz = (cph * sth * vb[:, 0] - sph * vb[:, 1]) / (cph * cth)
        out[:, 0] = cth * vb[:, 0] + sth * vbz
        out[:, 1] = sph * sth * vb[:, 0] + cph * vb[:, 1] - sph * cth * vbz
        out[:, 2:4] = self.wind_mean
        return out

    @classmethod
    def fit(cls, X: np.ndarray, Y: np.ndarray, name="VDM-fit", omega_hover: float = 470.0) -> VDM:
        """Least-squares drag coefficients per axis from training logs (the GNSS-aided calibration flights)."""
        r = X[:, _I_RPM] / omega_hover
        # fit on the propeller-plane air velocity implied by the level-frame label and the measured tilt
        ph, th = X[:, _I_RP[0]], X[:, _I_RP[1]]
        cph, sph, cth, sth = np.cos(ph), np.sin(ph), np.cos(th), np.sin(th)
        # inverse of the level-frame map above: v_L,y = v_by / cos(roll); v_L,x = a11 v_bx + a12 v_by
        a11 = cth + sth * sth / cth
        a12 = -sth * sph / (cph * cth)
        vby = Y[:, 1] * cph
        vbx = (Y[:, 0] - a12 * vby) / a11
        vb = np.stack([vbx, vby], axis=1)
        d = np.array([-(X[:, _I_F][:, i] * r * vb[:, i]).sum() / ((r * vb[:, i]) ** 2).sum() for i in range(2)])
        return cls(d, Y[:, 2:4].mean(0), name, omega_hover)


# --------------------------------------------------------------------------------------------- layers


class Dense:
    def __init__(self, n_in: int, n_out: int, rng: np.random.Generator):
        lim = np.sqrt(6.0 / (n_in + n_out))
        self.W = rng.uniform(-lim, lim, (n_in, n_out))
        self.b = np.zeros(n_out)
        self._x = None

    params = property(lambda self: [self.W, self.b])

    def n_params(self) -> int:
        return self.W.size + self.b.size

    def flops(self) -> int:
        return self.W.size                      # multiply-adds per sample

    def forward(self, x):
        self._x = x
        return x @ self.W + self.b

    def backward(self, g):
        return g @ self.W.T, [self._x.T @ g, g.sum(0)]


class TTLinear:
    """Two-core TT-matrix layer, ``in = (m1, m2)``, ``out = (n1, n2)``, TT-rank ``r``."""

    def __init__(self, m: tuple[int, int], n: tuple[int, int], rank: int, rng: np.random.Generator):
        self.m, self.n, self.r = m, n, rank
        # variance-matched init: Var(W) ~ 2/(n_in + n_out)
        target = 2.0 / (m[0] * m[1] + n[0] * n[1])
        s = (target / rank) ** 0.25
        self.G1 = s * rng.standard_normal((m[0], n[0], rank))
        self.G2 = s * rng.standard_normal((rank, m[1], n[1]))
        self.b = np.zeros(n[0] * n[1])
        self._x = None

    params = property(lambda self: [self.G1, self.G2, self.b])

    def n_params(self) -> int:
        return self.G1.size + self.G2.size + self.b.size

    def flops(self) -> int:
        m1, m2, n1, n2, r = *self.m, *self.n, self.r
        return m1 * m2 * r * n2 + m1 * r * n1 * n2      # contract G2 first, then G1

    def dense_weight(self) -> np.ndarray:
        return np.einsum("iar,rjc->ijac", self.G1, self.G2).reshape(self.m[0] * self.m[1], -1)

    def forward(self, x):
        xb = x.reshape(x.shape[0], *self.m)
        self._x = xb
        t = np.einsum("bij,rjc->birc", xb, self.G2, optimize=True)
        y = np.einsum("birc,iar->bac", t, self.G1, optimize=True)
        return y.reshape(x.shape[0], -1) + self.b

    def backward(self, g):
        gy = g.reshape(g.shape[0], *self.n)
        xb = self._x
        t = np.einsum("bij,rjc->birc", xb, self.G2, optimize=True)
        dG1 = np.einsum("birc,bac->iar", t, gy, optimize=True)
        u = np.einsum("bac,iar->bicr", gy, self.G1, optimize=True)
        dG2 = np.einsum("bij,bicr->rjc", xb, u, optimize=True)
        dx = np.einsum("bicr,rjc->bij", u, self.G2, optimize=True)
        return dx.reshape(g.shape[0], -1), [dG1, dG2, g.sum(0)]


class Tanh:
    params: list = []

    def n_params(self) -> int:
        return 0

    def flops(self) -> int:
        return 0

    def forward(self, x):
        self._y = np.tanh(x)
        return self._y

    def backward(self, g):
        return g * (1 - self._y**2), []


class Net:
    """Sequential network with Adam, mini-batch MSE training and early stopping on a validation split."""

    def __init__(self, layers: list, name: str):
        self.layers = layers
        self.name = name
        self.x_std: Standardizer | None = None
        self.y_std: Standardizer | None = None
        self.train_time_s = 0.0
        self.history: list[float] = []

    def n_params(self) -> int:
        return sum(layer.n_params() for layer in self.layers)

    def flops(self) -> int:
        return sum(layer.flops() for layer in self.layers)

    def _forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.y_std.inverse(self._forward(self.x_std(X)))

    def fit(self, X, Y, Xv, Yv, epochs=150, lr=3e-3, batch=128, wd=1e-5, seed=0, patience=25) -> Net:
        rng = np.random.default_rng(seed)
        self.x_std, self.y_std = Standardizer.fit(X), Standardizer.fit(Y)
        Xs, Ys, Xvs, Yvs = self.x_std(X), self.y_std(Y), self.x_std(Xv), self.y_std(Yv)
        plist = [p for layer in self.layers for p in layer.params]
        m1 = [np.zeros_like(p) for p in plist]
        m2 = [np.zeros_like(p) for p in plist]
        best, best_state, bad, step = np.inf, None, 0, 0
        t0 = time.perf_counter()
        for _ep in range(epochs):
            idx = rng.permutation(len(Xs))
            for s in range(0, len(idx), batch):
                b = idx[s:s + batch]
                out = self._forward(Xs[b])
                g = 2 * (out - Ys[b]) / (len(b) * Ys.shape[1])
                grads = []
                for layer in reversed(self.layers):
                    g, gp = layer.backward(g)
                    grads = gp + grads
                step += 1
                for i, (p, gr) in enumerate(zip(plist, grads, strict=True)):
                    gr = gr + wd * p
                    m1[i] = 0.9 * m1[i] + 0.1 * gr
                    m2[i] = 0.999 * m2[i] + 0.001 * gr * gr
                    p -= lr * (m1[i] / (1 - 0.9**step)) / (np.sqrt(m2[i] / (1 - 0.999**step)) + 1e-8)
            v = float(np.mean((self._forward(Xvs) - Yvs) ** 2))
            self.history.append(v)
            if v < best - 1e-5:
                best, bad = v, 0
                best_state = [p.copy() for p in plist]
            else:
                bad += 1
                if bad >= patience:
                    break
        if best_state is not None:
            for p, bp in zip(plist, best_state, strict=True):
                p[...] = bp
        self.train_time_s = time.perf_counter() - t0
        return self


def make_mlp(n_in: int, hidden: int, n_out: int, seed: int, name: str | None = None) -> Net:
    rng = np.random.default_rng(seed)
    return Net([Dense(n_in, hidden, rng), Tanh(), Dense(hidden, hidden, rng), Tanh(), Dense(hidden, n_out, rng)],
               name or f"MLP-{hidden}")


def make_tt_mlp(hidden: tuple[int, int], rank: int, n_out: int, seed: int, name: str | None = None,
                n_in: tuple[int, int] = (4, 8)) -> Net:
    """Input 32 = 4 x 8 -> TT(hidden) -> TT(hidden -> hidden) -> dense head. ``hidden = (h1, h2)``."""
    rng = np.random.default_rng(seed)
    h = hidden[0] * hidden[1]
    return Net([TTLinear(n_in, hidden, rank, rng), Tanh(), TTLinear(hidden, hidden, rank, rng), Tanh(),
                Dense(h, n_out, rng)], name or f"TT-MLP-{h}-r{rank}")


def time_inference(predict, x1: np.ndarray, reps: int = 300) -> float:
    """Median wall time of one single-sample call, microseconds (this machine, numpy, one process)."""
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        predict(x1)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1e6)
