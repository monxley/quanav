"""Pair B: QAOA against simulated annealing (SA) and exact Viterbi on a position chain.

Problem (a toy of profile matching): T steps, K = 2**b candidate cells per step on a periodic
1-D map. State ``s_t`` is the cell at step t. Energy

    E(s) = sum_t (z_t - map[s_t])**2 / sigma**2  +  lam * sum_t wrap(s_t - s_{t-1} - v)**2

(measurement residual + kinematic smoothness with the known INS displacement ``v``).

* **Viterbi** is exact in O(T K^2) and is what Quanav would run on board.
* **SA** is the classical heuristic baseline on the same energy.
* **QAOA** needs T*b qubits (binary encoding). Here it is simulated, so the number of qubits
  is capped (q <= 20; 28 qubits = 4 GiB is the limit of a 16 GB laptop).

The QAOA state is evolved with a fast exact numpy path for the optimiser loop and checked
against the real Qiskit circuit (``PauliEvolutionGate`` + RX mixers); the final read-out runs on Aer.
Not used on board; no quantum advantage is claimed. Viterbi is not beaten on a chain.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from . import require_qiskit


@dataclass
class ChainProblem:
    T: int
    K: int
    b: int
    unary: np.ndarray       # (T, K)
    lam: float
    v: int
    truth: np.ndarray       # (T,)

    @property
    def n_qubits(self) -> int:
        return self.T * self.b


def _wrap(d, K):
    return (d + K // 2) % K - K // 2


def make_chain(T: int, b: int, seed: int, sigma: float = 0.3, lam: float = 0.5, v: int = 1) -> ChainProblem:
    K = 2**b
    rng = np.random.default_rng(seed)
    x = np.arange(K)
    f = np.zeros(K)
    for _ in range(max(2, K // 3)):
        c, s = rng.uniform(0, K), rng.uniform(0.6, 1.6)
        d = np.minimum(np.abs(x - c), K - np.abs(x - c))
        f += rng.normal() * np.exp(-(d**2) / (2 * s * s))
    s0 = int(rng.integers(0, K))
    jitter = rng.integers(-1, 2, size=T) * (rng.random(T) < 0.25)
    truth = (s0 + v * np.arange(T) + np.cumsum(jitter)) % K
    z = f[truth] + rng.normal(0, sigma, T)
    unary = (z[:, None] - f[None, :]) ** 2 / sigma**2
    return ChainProblem(T, K, b, unary, lam, v, truth)


def pair_cost(p: ChainProblem) -> np.ndarray:
    s = np.arange(p.K)
    return p.lam * _wrap(s[None, :] - s[:, None] - p.v, p.K).astype(float) ** 2   # [prev, next]


def energy(p: ChainProblem, s: np.ndarray) -> float:
    s = np.asarray(s)
    e = p.unary[np.arange(p.T), s].sum()
    if p.T > 1:
        e += pair_cost(p)[s[:-1], s[1:]].sum()
    return float(e)


def viterbi(p: ChainProblem) -> tuple[np.ndarray, float, int]:
    """Exact MAP. Returns (path, energy, number of elementary operations ~ T K^2)."""
    pc = pair_cost(p)
    cost = p.unary[0].copy()
    back = np.zeros((p.T, p.K), dtype=int)
    for t in range(1, p.T):
        tot = cost[:, None] + pc
        back[t] = np.argmin(tot, axis=0)
        cost = tot[back[t], np.arange(p.K)] + p.unary[t]
    path = np.empty(p.T, dtype=int)
    path[-1] = int(np.argmin(cost))
    for t in range(p.T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path, float(cost.min()), p.T * p.K * p.K


def simulated_annealing(p: ChainProblem, seed: int = 0, sweeps: int = 200, t0: float = 5.0, t1: float = 0.05):
    """Single-site SA on the joint configuration. Returns (path, energy, energy evaluations)."""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, p.K, size=p.T)
    e = energy(p, s)
    best, best_e, evals = s.copy(), e, 1
    for sw in range(sweeps):
        temp = t0 * (t1 / t0) ** (sw / max(1, sweeps - 1))
        for t in rng.permutation(p.T):
            cand = s.copy()
            cand[t] = rng.integers(0, p.K)
            ec = energy(p, cand)
            evals += 1
            if ec <= e or rng.random() < math.exp(-(ec - e) / temp):
                s, e = cand, ec
                if e < best_e:
                    best, best_e = s.copy(), e
    return best, float(best_e), evals


def diagonal_energy(p: ChainProblem) -> np.ndarray:
    """Energy of every bitstring, length 2**(T b). Bit layout: step t uses bits [t b, (t+1) b)."""
    q = p.n_qubits
    x = np.arange(2**q)
    cells = np.stack([(x >> (t * p.b)) & (p.K - 1) for t in range(p.T)], axis=1)
    e = p.unary[np.arange(p.T)[None, :], cells].sum(axis=1)
    if p.T > 1:
        e = e + pair_cost(p)[cells[:, :-1], cells[:, 1:]].sum(axis=1)
    return e


def pauli_terms(diag: np.ndarray, tol: float = 1e-9) -> dict[int, float]:
    """Z-string expansion of a diagonal operator via the fast Walsh-Hadamard transform:
    diag(x) = sum_S c_S (-1)^{popcount(S & x)}. Returns {mask S: c_S} (mask bit j <-> qubit j)."""
    a = diag.astype(float).copy()
    h = 1
    while h < len(a):
        a = a.reshape(-1, 2, h)
        a = np.concatenate([(a[:, 0] + a[:, 1])[:, None], (a[:, 0] - a[:, 1])[:, None]], axis=1).reshape(-1)
        h *= 2
    a /= len(a)
    return {int(m): float(c) for m, c in enumerate(a) if abs(c) > tol}


def qaoa_state_numpy(diag_scaled: np.ndarray, gammas, betas, q: int) -> np.ndarray:
    """Exact QAOA state: |+>^q, then p times exp(-i gamma diag) and RX(2 beta) on every qubit."""
    psi = np.full(2**q, 2 ** (-q / 2), dtype=complex)
    for g, be in zip(gammas, betas, strict=True):
        psi = psi * np.exp(-1j * g * diag_scaled)
        c, s = math.cos(be), -1j * math.sin(be)
        t = psi.reshape((2,) * q)
        for ax in range(q):
            a0, a1 = np.take(t, 0, axis=ax), np.take(t, 1, axis=ax)
            t = np.stack([c * a0 + s * a1, s * a0 + c * a1], axis=ax)
        psi = t.reshape(-1)
    return psi


def qaoa_circuit(p: ChainProblem, diag_scaled: np.ndarray, gammas, betas):
    """The Qiskit circuit of the same QAOA state (Pauli-Z cost terms + RX mixers)."""
    require_qiskit()
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp

    q = p.n_qubits
    terms = pauli_terms(diag_scaled)
    labels, coeffs = [], []
    for mask, c in terms.items():
        if mask == 0:
            continue  # identity: global phase
        labels.append("".join("Z" if (mask >> j) & 1 else "I" for j in reversed(range(q))))
        coeffs.append(c)
    qc = QuantumCircuit(q)
    qc.h(range(q))
    for g, be in zip(gammas, betas, strict=True):
        if labels:
            qc.append(PauliEvolutionGate(SparsePauliOp(labels, coeffs), time=g), range(q))
        qc.rx(2 * be, range(q))
    return qc, len(labels)


@dataclass
class ChainResult:
    T: int
    K: int
    qubits: int
    layers_p: int
    viterbi_energy: float
    viterbi_ops: int
    viterbi_position_errors: int
    sa_energy: float
    sa_evals: int
    sa_found_optimum: bool
    qaoa_expected_energy: float
    qaoa_best_sampled_energy: float
    qaoa_prob_optimum: float
    random_guess_prob_optimum: float
    qaoa_found_optimum_in_shots: bool
    qaoa_cost_terms: int
    qaoa_cx_one_layer: int | None
    shots: int
    optimiser_evaluations: int
    note: str

    def as_dict(self) -> dict:
        return asdict(self)


def run_qaoa(p: ChainProblem, layers: int = 2, restarts: int = 6, shots: int = 4000, seed: int = 0,
             max_qubits: int = 20) -> dict:
    """Optimise QAOA(p) parameters (COBYLA, exact numpy path) and read out on Aer."""
    require_qiskit()
    from scipy.optimize import minimize

    q = p.n_qubits
    if q > max_qubits:
        raise ValueError(f"{q} qubits > max_qubits={max_qubits}: statevector memory is 16*2**q bytes")
    diag = diagonal_energy(p)
    lo, hi = float(diag.min()), float(diag.max())
    scaled = (diag - lo) / (hi - lo)   # in [0, 1]
    rng = np.random.default_rng(seed)
    evals = 0

    def expect(x):
        nonlocal evals
        evals += 1
        psi = qaoa_state_numpy(scaled, x[:layers], x[layers:], q)
        return float((np.abs(psi) ** 2) @ scaled)

    best = None
    for _ in range(restarts):
        x0 = np.concatenate([rng.uniform(0, math.pi, layers), rng.uniform(0, math.pi / 2, layers)])
        res = minimize(expect, x0, method="COBYLA", options={"maxiter": 200, "rhobeg": 0.4})
        if best is None or res.fun < best.fun:
            best = res
    gammas, betas = best.x[:layers], best.x[layers:]
    psi = qaoa_state_numpy(scaled, gammas, betas, q)
    prob = np.abs(psi) ** 2
    optimum = diag <= lo + 1e-9
    return dict(gammas=gammas, betas=betas, prob=prob, diag=diag, scaled=scaled, optimum=optimum,
                expected_energy=float(prob @ diag), p_optimum=float(prob[optimum].sum()),
                optimiser_evaluations=evals, psi=psi)


def aer_readout(p: ChainProblem, qa: dict, shots: int = 4000, seed: int = 0):
    """Run the QAOA circuit on Aer; returns (best sampled energy, found optimum, cx count of one layer)."""
    require_qiskit()
    from qiskit import transpile
    from qiskit_aer import AerSimulator

    layers = len(qa["gammas"])
    qc, n_terms = qaoa_circuit(p, qa["scaled"], qa["gammas"], qa["betas"])
    one, _ = qaoa_circuit(p, qa["scaled"], qa["gammas"][:1], qa["betas"][:1])
    cx = int(transpile(one, basis_gates=["cx", "rz", "sx", "x", "rx"], optimization_level=1)
             .count_ops().get("cx", 0))
    qc.measure_all()
    sim = AerSimulator(method="statevector", seed_simulator=seed)
    counts = sim.run(transpile(qc, sim, optimization_level=1), shots=shots).result().get_counts()
    energies = [qa["diag"][int(bs, 2)] for bs in counts]
    found = any(qa["optimum"][int(bs, 2)] for bs in counts)
    return float(min(energies)), bool(found), cx, n_terms, layers


def compare(p: ChainProblem, layers: int = 2, shots: int = 4000, seed: int = 0, sa_sweeps: int = 200,
            restarts: int = 6) -> ChainResult:
    """QAOA vs SA vs Viterbi on one problem. Needs Qiskit for the QAOA part."""
    path, e_v, ops = viterbi(p)
    sa_path, e_sa, sa_evals = simulated_annealing(p, seed=seed, sweeps=sa_sweeps)
    qa = run_qaoa(p, layers=layers, restarts=restarts, seed=seed)
    best_e, found, cx, n_terms, _ = aer_readout(p, qa, shots=shots, seed=seed)
    return ChainResult(
        T=p.T, K=p.K, qubits=p.n_qubits, layers_p=layers,
        viterbi_energy=e_v, viterbi_ops=ops, viterbi_position_errors=int(np.sum(path != p.truth)),
        sa_energy=e_sa, sa_evals=sa_evals, sa_found_optimum=bool(e_sa <= e_v + 1e-9),
        qaoa_expected_energy=qa["expected_energy"], qaoa_best_sampled_energy=best_e,
        qaoa_prob_optimum=qa["p_optimum"], random_guess_prob_optimum=float(qa["optimum"].sum() / len(qa["diag"])),
        qaoa_found_optimum_in_shots=found, qaoa_cost_terms=n_terms, qaoa_cx_one_layer=cx, shots=shots,
        optimiser_evaluations=qa["optimiser_evaluations"],
        note="Viterbi is exact and is not beaten; QAOA is simulated (Aer/numpy), no quantum advantage claimed",
    )
