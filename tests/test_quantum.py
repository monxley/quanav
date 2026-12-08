import numpy as np
import pytest

from quanav import quantum
from quanav.quantum import chain, grover

needs_qiskit = pytest.mark.skipif(not quantum.HAS_QISKIT, reason="qiskit / qiskit-aer not installed")


def test_disclaimer_and_flag():
    assert "No quantum advantage" in quantum.DISCLAIMER
    assert isinstance(quantum.HAS_QISKIT, bool)


# --- classical parts: no qiskit needed -----------------------------------------------------------
def test_viterbi_matches_brute_force():
    p = chain.make_chain(T=4, b=2, seed=3)
    path, e, ops = chain.viterbi(p)
    diag = chain.diagonal_energy(p)
    assert e == pytest.approx(diag.min())
    assert chain.energy(p, path) == pytest.approx(e)
    assert ops == 4 * 4 * 4


def test_sa_reaches_viterbi_on_tiny_chain():
    p = chain.make_chain(T=4, b=2, seed=5)
    _, e_v, _ = chain.viterbi(p)
    _, e_sa, evals = chain.simulated_annealing(p, seed=1, sweeps=300)
    assert e_sa >= e_v - 1e-9          # SA can never beat the exact optimum
    assert e_sa <= e_v + 0.5
    assert evals > 1


def test_pauli_expansion_reproduces_diagonal():
    p = chain.make_chain(T=3, b=2, seed=2)
    diag = chain.diagonal_energy(p)
    terms = chain.pauli_terms(diag)
    x = np.arange(len(diag))
    rebuilt = np.zeros(len(diag))
    for mask, c in terms.items():
        parity = np.array([bin(int(v) & mask).count("1") & 1 for v in x])
        rebuilt += c * (1 - 2 * parity)
    assert np.allclose(rebuilt, diag)


def test_qaoa_numpy_state_is_normalised():
    p = chain.make_chain(T=3, b=2, seed=2)
    diag = chain.diagonal_energy(p)
    scaled = (diag - diag.min()) / (diag.max() - diag.min())
    psi = chain.qaoa_state_numpy(scaled, [0.7, 1.1], [0.3, 0.5], p.n_qubits)
    assert np.linalg.norm(psi) == pytest.approx(1.0)


def test_grover_theory_and_cost_formulas():
    assert grover.grover_iterations(1024, 16) == 6
    assert grover.grover_success_probability(1024, 16, 6) > 0.99
    assert grover.coherent_oracle_cnot_lower_bound(1024, 16) == 12 * 1023 * 6
    assert grover.ibm_fez_fidelity_upper_bound(0) == 1.0
    assert grover.ibm_fez_fidelity_upper_bound(1260) < 0.05
    pr = grover.make_problem(6, seed=7)
    assert pr.M == 64 and pr.K == len(pr.marked)


def test_quantum_functions_fail_clearly_without_qiskit(monkeypatch):
    monkeypatch.setattr(quantum, "HAS_QISKIT", False)
    with pytest.raises(ImportError, match="quanav\\[quantum\\]"):
        grover.run_grover(grover.make_problem(6, seed=7))


# --- Qiskit parts: skipped when the extras are missing ---------------------------------------------
@needs_qiskit
@pytest.mark.quantum
def test_qaoa_numpy_path_matches_qiskit_circuit():
    from qiskit.quantum_info import Statevector

    p = chain.make_chain(T=3, b=2, seed=4)
    diag = chain.diagonal_energy(p)
    scaled = (diag - diag.min()) / (diag.max() - diag.min())
    g, b = [0.8, 0.4], [0.35, 0.6]
    qc, _ = chain.qaoa_circuit(p, scaled, g, b)
    sv = Statevector.from_instruction(qc).data
    ref = chain.qaoa_state_numpy(scaled, g, b, p.n_qubits)
    # equal up to the global phase dropped with the identity Pauli term
    assert abs(np.vdot(ref, sv)) == pytest.approx(1.0, abs=1e-6)


@needs_qiskit
@pytest.mark.quantum
def test_qaoa_vs_sa_vs_viterbi_small():
    p = chain.make_chain(T=3, b=2, seed=1)
    res = chain.compare(p, layers=2, shots=2000, seed=1, restarts=3)
    assert res.qubits == 6
    assert res.qaoa_best_sampled_energy >= res.viterbi_energy - 1e-9   # Viterbi is exact: never beaten
    assert res.sa_energy >= res.viterbi_energy - 1e-9
    assert res.qaoa_prob_optimum > res.random_guess_prob_optimum        # better than guessing
    assert "no quantum advantage" in res.note


@needs_qiskit
@pytest.mark.quantum
def test_grover_on_aer_matches_theory():
    pr = grover.make_problem(6, seed=7)
    assert pr.K > 0
    res = grover.run_grover(pr, shots=4000, seed=0)
    assert res.p_success_aer == pytest.approx(res.p_success_theory, abs=0.04)
    assert res.classical_scan_evaluations == 64
    assert "no speed-up" in res.note
