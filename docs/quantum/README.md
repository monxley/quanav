# quanav.quantum: ground-side benchmark (not for board use)

**This module is not used on board and shows no quantum advantage.** It lets anyone reproduce a fair comparison between textbook quantum algorithms (simulated on a classical computer with Qiskit Aer) and the classical methods Quanav would run on a Raspberry Pi. Design notes and the physics critique: [docs/algorithms/](../algorithms/README.md).

```bash
pip install -e '.[quantum]'                 # qiskit 1.4.x, qiskit-aer, scipy (optional extras)
python -m quanav.quantum grover --n 6 8 10  # pair A
python -m quanav.quantum chain --T 4 --bits 3 --layers 2 --seeds 1 2 3   # pair B
pytest -m quantum                           # Qiskit tests; they are skipped when Qiskit is missing
```

Without the extras the package and the regular tests work; `quanav.quantum.HAS_QISKIT` reports which case you are in, and the quantum functions raise a clear `ImportError`.

## A. Grover over the residual (`quanav.quantum.grover`)

Find a position cell by the measurement residual on a periodic **synthetic** map (arbitrary units). The oracle here is a *mask* oracle built from the classical scan, so it saves nothing by construction; a coherent oracle needs at least 12 (N-1) CNOT per call (an estimate, see the docs), i.e. O(N sqrt N) in total against O(N) for a classical scan.

Run of 08.12.2026 (x86 VM, qiskit 1.4.6, qiskit-aer 0.18.4, 4000 shots, seed 1+n; raw: `results-grover-08122026.json`):

| n (cells M) | marked K | iterations | P(success) theory | P(success) Aer | CX in the mask-oracle circuit | classical scan |
|---|---|---|---|---|---|---|
| 6 (64) | 4 | 3 | 0.961 | 0.960 | 1260 | 64 evaluations, finds all K |
| 8 (256) | 2 | 8 | 0.996 | 0.996 | 5280 | 256 evaluations, finds all K |
| 10 (1024) | 77 | 2 | 0.967 | 0.966 | 69264 | 1024 evaluations, finds all K |

Aer reproduces the theory, as it must. The ibm_fez fidelity bound `(1-eps)^G` for these circuits is 0.03 for n=6 and below 0.001 beyond (optimistic bound, median CZ error 2.8e-3 from the docs). The classical scan needs fewer operations and returns every marked cell.

## B. QAOA vs simulated annealing vs exact Viterbi (`quanav.quantum.chain`)

A chain of T steps with K = 2^b cells per step (binary encoding, T*b qubits). Energy = measurement residual + smoothness against the known INS displacement. Viterbi is exact in O(T K^2); SA is the classical heuristic; QAOA is optimised with COBYLA (6 restarts, p = 2) on an exact numpy statevector, checked against the real Qiskit circuit, and read out on Aer.

Run of 08.12.2026 (T=4, K=8, 12 qubits, seeds 1-3, 4000 shots; raw: `results-chain-08122026.json`):

| seed | Viterbi E (exact) | SA E (801 evals) | QAOA E[energy] | QAOA P(optimum) | uniform guess P(optimum) |
|---|---|---|---|---|---|
| 1 | 0.314 | 0.399 (missed the optimum) | 5.71 | 0.0006 | 0.0002 |
| 2 | 1.581 | 1.581 | 19.20 | 0.0023 | 0.0002 |
| 3 | 1.945 | 1.945 | 11.91 | 0.0007 | 0.0002 |

Viterbi does 256 elementary operations and is exact. QAOA at p = 2 puts only 0.06 to 0.23 % of the probability on the optimum (3 to 11 times better than guessing, with 12 qubits), and its expected energy is far above the optimum. The raw JSON also has a flag `qaoa_found_optimum_in_shots`; it is `true` only because 4000 shots over 4096 bitstrings nearly enumerate the space, so do not read it as a QAOA success. Viterbi is not beaten.

These are single small instances on synthetic data, not a statistical study.
