"""Ground-side quantum benchmarks (research only).

**This module is not used on board and shows no quantum advantage.** It exists for a
fair, reproducible comparison between textbook quantum algorithms (simulated in Qiskit
Aer) and the classical methods that Quanav would actually run on a Raspberry Pi:

* **A. Grover over the residual** (:mod:`quanav.quantum.grover`): searching a position
  cell by the measurement residual, against a classical full scan. Result of the
  analysis in ``docs/algorithms/``: a mask oracle already contains the answer, a
  coherent oracle costs O(N) gates per call (O(N sqrt N) in total against O(N)).
* **B. QAOA against SA and exact Viterbi** (:mod:`quanav.quantum.chain`): MAP estimate
  of a position chain. Viterbi is exact in O(T K^2); QAOA is a variational heuristic.

Qiskit is an optional dependency (``pip install 'quanav[quantum]'``). Everything that
does not need it (problem generators, Viterbi, simulated annealing, classical Grover
baselines) works without it; :data:`HAS_QISKIT` tells you which case you are in.
"""

from __future__ import annotations

import importlib.util

HAS_QISKIT = (
    importlib.util.find_spec("qiskit") is not None and importlib.util.find_spec("qiskit_aer") is not None
)

DISCLAIMER = (
    "Ground-side research benchmark. Not used on board. No quantum advantage is claimed: "
    "Aer time is a classical simulation."
)


def require_qiskit() -> None:
    if not HAS_QISKIT:
        raise ImportError("this function needs Qiskit: pip install 'quanav[quantum]'")


__all__ = ["DISCLAIMER", "HAS_QISKIT", "require_qiskit"]
