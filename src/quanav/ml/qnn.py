"""Variational quantum circuit (VQC) regressor with ``n_qubits`` as the only size knob (ground-side research code).

Circuit (data re-uploading, Perez-Salinas et al., Quantum 4, 226, 2020; layered ansatz as in Schuld, Bocharov,
Svore, Wiebe, *Circuit-centric quantum classifiers*, PRA 101, 032308, 2020):

    for each of L layers:   RY(phi_q) [data, fixed]  ->  RZ(a_lq)  ->  RY(b_lq)  on every qubit q,  then a ring of CZ
    read-out:  z_q = <Z_q>,   y = z @ W + b      (classical linear head, K targets)

``phi = pi * tanh(x / 2)`` with ``x`` the q-th standardised PCA component of the features. Trainable quantum
parameters: ``2 L n``; head ``n K + K``.

Two back-ends with identical maths:

* ``numpy`` (default, used for training): exact batched statevector, gradients by the parameter-shift rule
  (Mitarai et al., PRA 98, 032309, 2018; Schuld et al., PRA 99, 032331, 2019). Fast for batches.
* ``aer``: the same circuit built in Qiskit and run on ``AerSimulator(method="statevector")``. Used to validate
  the numpy path and for inference timing. It is the path to use on a big-memory server.

Memory: a statevector holds ``2**n`` complex128 amplitudes = ``16 * 2**n`` bytes (n = 28: 4 GiB, n = 30: 16 GiB).
No quantum advantage is claimed: this is a classical simulation of a model that is trained and run on the ground.
"""

from __future__ import annotations

import time

import numpy as np

from .models import Standardizer


def _cz_signs(n: int) -> np.ndarray:
    idx = np.arange(2**n)
    bits = (idx[:, None] >> np.arange(n)[None, :]) & 1
    pairs = [(q, (q + 1) % n) for q in range(n)] if n > 2 else ([(0, 1)] if n == 2 else [])
    s = np.zeros(2**n, dtype=np.int64)
    for a, b in pairs:
        s += bits[:, a] * bits[:, b]
    return (1 - 2 * (s % 2)).astype(np.float64)


def _z_signs(n: int) -> np.ndarray:
    idx = np.arange(2**n)
    return (1 - 2 * ((idx[:, None] >> np.arange(n)[None, :]) & 1)).astype(np.float64)   # (2^n, n)


def _apply1(state: np.ndarray, U: np.ndarray, q: int, n: int) -> np.ndarray:
    B = state.shape[0]
    s = state.reshape(B, 2 ** (n - q - 1), 2, 2**q)
    if U.ndim == 2:
        out = np.einsum("ij,bajc->baic", U, s, optimize=True)
    else:
        out = np.einsum("bij,bajc->baic", U, s, optimize=True)
    return out.reshape(B, 2**n)


def _ry(a):
    c, s = np.cos(a / 2), np.sin(a / 2)
    if np.ndim(a) == 0:
        return np.array([[c, -s], [s, c]], dtype=complex)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2).astype(complex)


def _rz(a):
    return np.array([[np.exp(-0.5j * a), 0], [0, np.exp(0.5j * a)]])


class VQC:
    def __init__(self, n_qubits: int, layers: int = 3, n_out: int = 6, seed: int = 0):
        self.n, self.L, self.K = n_qubits, layers, n_out
        rng = np.random.default_rng(seed)
        self.theta = rng.uniform(-np.pi, np.pi, (layers, n_qubits, 2)) * 0.5
        self.W = rng.standard_normal((n_qubits, n_out)) * 0.3
        self.b = np.zeros(n_out)
        self._cz = _cz_signs(n_qubits)
        self._zs = _z_signs(n_qubits)

    # ------------------------------------------------------------------ counts
    def n_params(self) -> int:
        return self.theta.size + self.W.size + self.b.size

    def n_quantum_params(self) -> int:
        return self.theta.size

    @staticmethod
    def encode(x: np.ndarray) -> np.ndarray:
        return np.pi * np.tanh(x / 2.0)

    # ------------------------------------------------------------------ numpy statevector
    def _layer(self, state, phi, theta_l):
        n = self.n
        for q in range(n):
            state = _apply1(state, _ry(phi[:, q]), q, n)
            state = _apply1(state, _rz(theta_l[q, 0]), q, n)
            state = _apply1(state, _ry(theta_l[q, 1]), q, n)
        return state * self._cz[None, :]

    def expectations(self, phi: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        theta = self.theta if theta is None else theta
        B = phi.shape[0]
        state = np.zeros((B, 2**self.n), dtype=complex)
        state[:, 0] = 1.0
        for layer in range(self.L):
            state = self._layer(state, phi, theta[layer])
        return (np.abs(state) ** 2) @ self._zs

    def _dz_dtheta(self, phi: np.ndarray) -> np.ndarray:
        """Parameter-shift Jacobian, shape (L, n, 2, B, n): d<Z_q'>/d theta_{l,q,j}."""
        B = phi.shape[0]
        n = self.n
        jac = np.zeros((self.L, n, 2, B, n))
        prefix = []
        state = np.zeros((B, 2**n), dtype=complex)
        state[:, 0] = 1.0
        for layer in range(self.L):
            prefix.append(state)
            state = self._layer(state, phi, self.theta[layer])
        for layer in range(self.L):
            for q in range(n):
                for j in range(2):
                    zs = []
                    for sgn in (+1, -1):
                        th = self.theta.copy()
                        th[layer, q, j] += sgn * np.pi / 2
                        st = prefix[layer]
                        for lj in range(layer, self.L):
                            st = self._layer(st, phi, th[lj])
                        zs.append((np.abs(st) ** 2) @ self._zs)
                    jac[layer, q, j] = 0.5 * (zs[0] - zs[1])
        return jac

    # ------------------------------------------------------------------ Qiskit / Aer path
    def circuit(self, phi_row: np.ndarray, theta: np.ndarray | None = None):
        from qiskit import QuantumCircuit

        from ..quantum import require_qiskit

        require_qiskit()
        theta = self.theta if theta is None else theta
        n = self.n
        qc = QuantumCircuit(n)
        for layer in range(self.L):
            for q in range(n):
                qc.ry(float(phi_row[q]), q)
                qc.rz(float(theta[layer, q, 0]), q)
                qc.ry(float(theta[layer, q, 1]), q)
            if n > 2:
                for q in range(n):
                    qc.cz(q, (q + 1) % n)
            elif n == 2:
                qc.cz(0, 1)
        return qc

    def aer_expectations(self, phi: np.ndarray, theta: np.ndarray | None = None) -> np.ndarray:
        """<Z_q> for every row of ``phi`` from Aer statevector runs (Qiskit little-endian: qubit 0 = LSB)."""
        from qiskit import transpile
        from qiskit_aer import AerSimulator

        sim = AerSimulator(method="statevector")
        circs = []
        for row in phi:
            qc = self.circuit(row, theta)
            qc.save_statevector()
            circs.append(qc)
        circs = transpile(circs, sim, optimization_level=0)
        res = sim.run(circs).result()
        out = np.zeros((len(phi), self.n))
        for i in range(len(phi)):
            sv = np.asarray(res.get_statevector(i))
            out[i] = (np.abs(sv) ** 2) @ self._zs
        return out

    # ------------------------------------------------------------------ model API
    def forward(self, phi: np.ndarray, backend: str = "numpy") -> np.ndarray:
        z = self.expectations(phi) if backend == "numpy" else self.aer_expectations(phi)
        return z @ self.W + self.b


class QNNRegressor:
    """PCA(n_qubits) -> VQC -> linear head. Same ``fit`` / ``predict`` interface as ``models.Net``."""

    def __init__(self, n_qubits: int, layers: int = 3, n_out: int = 6, seed: int = 0, name: str | None = None):
        self.vqc = VQC(n_qubits, layers, n_out, seed)
        self.name = name or f"VQC-{n_qubits}q-L{layers}"
        self.n = n_qubits
        self.train_time_s = 0.0
        self.history: list[float] = []
        self.x_std = self.y_std = None
        self.pc = None

    def n_params(self) -> int:
        return self.vqc.n_params()

    def flops(self) -> int:
        return -1   # not meaningful: a statevector simulation costs O(L n 2^n) per sample

    def _phi(self, X):
        z = self.x_std(X) @ self.pc
        return VQC.encode(z / self.pc_scale)

    def predict(self, X: np.ndarray, backend: str = "numpy") -> np.ndarray:
        out = np.zeros((len(X), self.vqc.K))
        for s in range(0, len(X), 2048):
            out[s:s + 2048] = self.vqc.forward(self._phi(X[s:s + 2048]), backend)
        return self.y_std.inverse(out)

    def fit(self, X, Y, Xv, Yv, steps=250, lr=0.05, batch=128, seed=0, patience=60) -> QNNRegressor:
        rng = np.random.default_rng(seed)
        self.x_std, self.y_std = Standardizer.fit(X), Standardizer.fit(Y)
        Xs = self.x_std(X)
        u, s, vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
        self.pc = vt[: self.n].T
        self.pc_scale = (Xs @ self.pc).std(0)
        Ys, Yvs = self.y_std(Y), self.y_std(Yv)
        phi_v = self._phi(Xv)
        q = self.vqc
        params = [q.theta, q.W, q.b]
        m1 = [np.zeros_like(p) for p in params]
        m2 = [np.zeros_like(p) for p in params]
        phi_all = self._phi(X)
        best, best_state, bad = np.inf, None, 0
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            idx = rng.choice(len(phi_all), size=min(batch, len(phi_all)), replace=False)
            phi = phi_all[idx]
            z = q.expectations(phi)
            out = z @ q.W + q.b
            g_out = 2 * (out - Ys[idx]) / (len(idx) * Ys.shape[1])
            g_W, g_b = z.T @ g_out, g_out.sum(0)
            g_z = g_out @ q.W.T
            jac = q._dz_dtheta(phi)
            g_theta = np.einsum("bk,lqjbk->lqj", g_z, jac)
            for i, (p, gr) in enumerate(zip(params, [g_theta, g_W, g_b], strict=True)):
                m1[i] = 0.9 * m1[i] + 0.1 * gr
                m2[i] = 0.999 * m2[i] + 0.001 * gr * gr
                p -= lr * (m1[i] / (1 - 0.9**step)) / (np.sqrt(m2[i] / (1 - 0.999**step)) + 1e-8)
            if step % 5 == 0 or step == steps:
                v = float(np.mean((q.forward(phi_v) - Yvs) ** 2))
                self.history.append(v)
                if v < best - 1e-5:
                    best, bad = v, 0
                    best_state = [p.copy() for p in params]
                else:
                    bad += 5
                    if bad >= patience:
                        break
        if best_state is not None:
            for p, bp in zip(params, best_state, strict=True):
                p[...] = bp
        self.train_time_s = time.perf_counter() - t0
        return self


def statevector_memory_gib(n_qubits: int, copies: int = 1) -> float:
    """Memory of ``copies`` complex128 statevectors."""
    return copies * 16.0 * 2**n_qubits / 2**30


def time_circuit(n_qubits: int, layers: int = 3, reps: int = 3, backend: str = "numpy", seed: int = 0) -> float:
    """Median wall time (s) of ONE circuit evaluation. For ``aer`` the circuits are built and transpiled outside the
    timer and the timer covers ``AerSimulator.run(...).result()`` for a batch of 4 circuits, divided by 4. A gradient
    step with the parameter-shift rule needs ``2 * 2 L n`` such circuits per training sample (about half of the
    layers are re-evaluated on average in the numpy path)."""
    vqc = VQC(n_qubits, layers, 6, seed)
    rng = np.random.default_rng(seed)
    phi = rng.uniform(-1, 1, (4, n_qubits))
    ts = []
    if backend == "numpy":
        vqc.expectations(phi[:1])
        for _ in range(reps):
            t0 = time.perf_counter()
            vqc.expectations(phi[:1])
            ts.append(time.perf_counter() - t0)
        return float(np.median(ts))
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    sim = AerSimulator(method="statevector")
    circs = []
    for row in phi:
        qc = vqc.circuit(row)
        qc.save_statevector()
        circs.append(qc)
    circs = transpile(circs, sim, optimization_level=0)
    sim.run(circs[:1]).result()    # warm-up
    for _ in range(reps):
        t0 = time.perf_counter()
        sim.run(circs).result()
        ts.append((time.perf_counter() - t0) / len(circs))
    return float(np.median(ts))
