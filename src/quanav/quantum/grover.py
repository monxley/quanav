"""Pair A: Grover over the residual as a *benchmark* (not a navigation method).

Problem: M = 2**n candidate cells of a periodic synthetic map; a short track with known
relative displacements and noisy measurements. ``r(c)`` is the chi-square residual of cell
``c``; cells with ``r <= tau`` are marked. The classical side scans all M cells
(O(M L)) and gets every weight; Grover returns one marked index per run.

Honest accounting (see docs/algorithms/grover-residual-pair.md):

* the *mask* oracle built here needs the classical scan first, so it saves nothing;
* a coherent oracle (QROM map loading) costs >= 12 (N - 1) CNOT per call -> O(N sqrt N)
  gates in total against O(N) classically (:func:`coherent_oracle_cnot_lower_bound`);
* Aer time is a classical simulation of the circuit and says nothing about speed.

The map is synthetic, in arbitrary units. Not used on board.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from . import require_qiskit

IBM_FEZ_CZ_ERROR = 2.848e-3  # median CZ error, ibm_fez, July 2024 (arXiv:2410.00916, cited in docs/algorithms)


def make_map(nx: int, ny: int, rng: np.random.Generator, amp: float = 1.0, width_frac: float = 0.12) -> np.ndarray:
    """Periodic synthetic map made of Gaussian blobs (arbitrary units)."""
    n_blobs = max(4, (nx * ny) // 64)
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    F = np.zeros((nx, ny))
    for _ in range(n_blobs):
        cx, cy = rng.uniform(0, nx), rng.uniform(0, ny)
        s = width_frac * min(nx, ny) * rng.uniform(0.5, 1.5)
        dx = np.minimum(np.abs(X - cx), nx - np.abs(X - cx))
        dy = np.minimum(np.abs(Y - cy), ny - np.abs(Y - cy))
        F += amp * rng.normal() * np.exp(-(dx**2 + dy**2) / (2 * s * s))
    return F


def residual_all(F: np.ndarray, track_d, z, sigma: float) -> np.ndarray:
    """chi-square residual r(c) for every cell, O(M L)."""
    r = np.zeros_like(F)
    for (dx, dy), zk in zip(track_d, z, strict=True):
        r += (zk - np.roll(F, shift=(-dx, -dy), axis=(0, 1))) ** 2
    return r / sigma**2


def chi2_ppf(q: float, k: int) -> float:
    """Chi-square quantile (Wilson-Hilferty approximation, no scipy needed)."""
    from statistics import NormalDist

    zq = NormalDist().inv_cdf(q)
    return k * (1 - 2 / (9 * k) + zq * math.sqrt(2 / (9 * k))) ** 3


def grover_iterations(M: int, K: int) -> int:
    return int(math.floor(math.pi / 4 * math.sqrt(M / K))) if K else 0


def grover_success_probability(M: int, K: int, iters: int) -> float:
    theta = math.asin(math.sqrt(K / M))
    return math.sin((2 * iters + 1) * theta) ** 2


def coherent_oracle_cnot_lower_bound(N: int, K: int) -> float:
    """>= 12 (N-1) CNOT per oracle call (QROM + compare, Toffoli ~ 6 CNOT, compute+uncompute)
    times the number of Grover iterations. A circuit estimate from the docs, not a minimum."""
    return 12 * (N - 1) * grover_iterations(N, K)


def ibm_fez_fidelity_upper_bound(two_qubit_gates: int) -> float:
    """F ~ (1 - eps2)^G: an optimistic bound (single-qubit, readout and routing errors ignored)."""
    return (1 - IBM_FEZ_CZ_ERROR) ** two_qubit_gates


@dataclass
class GroverProblem:
    n: int
    M: int
    K: int
    marked: np.ndarray       # indices of marked cells
    c_true: int
    true_marked: bool
    r: np.ndarray            # flat residual
    tau: float


def make_problem(n: int, seed: int, L: int = 4, sigma: float = 0.1, alpha: float = 0.01) -> GroverProblem:
    rng = np.random.default_rng(seed)
    nx, ny = 2 ** ((n + 1) // 2), 2 ** (n // 2)
    M = nx * ny
    F = make_map(nx, ny, rng)
    c_true = int(rng.integers(0, M))
    tx, ty = divmod(c_true, ny)
    steps = rng.integers(-1, 2, size=(L, 2))
    steps[0] = 0
    track_d = np.cumsum(steps, axis=0).tolist()
    z = np.array([F[(tx + dx) % nx, (ty + dy) % ny] for dx, dy in track_d]) + rng.normal(0, sigma, L)
    r = residual_all(F, track_d, z, sigma).ravel()
    tau = chi2_ppf(1 - alpha, L)
    marked = np.flatnonzero(r <= tau)
    return GroverProblem(n, M, len(marked), marked, c_true, bool(c_true in set(marked.tolist())), r, tau)


@dataclass
class GroverResult:
    n: int
    M: int
    K: int
    M_over_K: float
    iterations: int
    p_success_theory: float
    p_success_aer: float | None
    shots: int
    cx_mask_oracle_circuit: int | None
    coherent_oracle_cnot_lower_bound: float
    ibm_fez_fidelity_upper_bound: float | None
    classical_scan_evaluations: int
    classical_finds_all_marked: bool
    note: str

    def as_dict(self) -> dict:
        return asdict(self)


def _mask_oracle(n: int, marked):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import MCXGate

    qc = QuantumCircuit(n, name="O_mask")
    for c in marked:
        zeros = [q for q in range(n) if not (int(c) >> q) & 1]
        if zeros:
            qc.x(zeros)
        qc.h(n - 1)
        qc.append(MCXGate(n - 1), list(range(n)))
        qc.h(n - 1)  # multi-controlled Z
        if zeros:
            qc.x(zeros)
    return qc


def run_grover(problem: GroverProblem, shots: int = 4000, seed: int = 0) -> GroverResult:
    """Run Grover with a *mask* oracle on Aer and report it next to the classical scan."""
    require_qiskit()
    from qiskit import QuantumCircuit, transpile
    from qiskit.circuit.library import grover_operator
    from qiskit_aer import AerSimulator

    n, M, K = problem.n, problem.M, problem.K
    if K == 0:
        return GroverResult(n, M, 0, math.inf, 0, 0.0, None, 0, None, 0.0, None, M, False,
                            "K=0: the threshold marked no cell")
    iters = grover_iterations(M, K)
    oracle = _mask_oracle(n, problem.marked)
    G = grover_operator(oracle)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for _ in range(iters):
        qc.compose(G, inplace=True)
    cx = int(transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1).count_ops().get("cx", 0))
    qc.measure_all()
    sim = AerSimulator(method="statevector", seed_simulator=seed)
    counts = sim.run(transpile(qc, sim, optimization_level=1), shots=shots).result().get_counts()
    mset = set(problem.marked.tolist())
    hits = sum(v for b, v in counts.items() if int(b, 2) in mset)
    return GroverResult(
        n=n, M=M, K=K, M_over_K=M / K, iterations=iters,
        p_success_theory=grover_success_probability(M, K, iters), p_success_aer=hits / shots, shots=shots,
        cx_mask_oracle_circuit=cx,
        coherent_oracle_cnot_lower_bound=coherent_oracle_cnot_lower_bound(M, K),
        ibm_fez_fidelity_upper_bound=ibm_fez_fidelity_upper_bound(cx),
        classical_scan_evaluations=M, classical_finds_all_marked=True,
        note="mask oracle is built from the classical scan; Aer time is a classical simulation; no speed-up claimed",
    )
