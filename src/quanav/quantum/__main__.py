"""``python -m quanav.quantum {grover|chain}``: ground-side benchmarks (not for board use)."""

from __future__ import annotations

import argparse
import json

from . import DISCLAIMER, HAS_QISKIT


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m quanav.quantum", description=DISCLAIMER)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grover", help="pair A: Grover over the residual on Aer")
    g.add_argument("--n", type=int, nargs="+", default=[6, 8, 10])
    g.add_argument("--seed", type=int, default=1)
    c = sub.add_parser("chain", help="pair B: QAOA vs SA vs Viterbi")
    c.add_argument("--T", type=int, default=4)
    c.add_argument("--bits", type=int, default=3, help="b: K = 2**b cells per step")
    c.add_argument("--layers", type=int, default=2)
    c.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    a = ap.parse_args(argv)
    print(DISCLAIMER)
    if not HAS_QISKIT:
        print("Qiskit is not installed: pip install 'quanav[quantum]'")
        return 2
    out = []
    if a.cmd == "grover":
        from .grover import make_problem, run_grover

        for n in a.n:
            out.append(run_grover(make_problem(n, a.seed + n)).as_dict())
    else:
        from .chain import compare, make_chain

        for s in a.seeds:
            out.append(compare(make_chain(a.T, a.bits, s), layers=a.layers, seed=s).as_dict())
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
