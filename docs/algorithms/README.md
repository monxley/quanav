# docs/algorithms: Quanav algorithms notes (v0.2, 08.12.2026, Yekaterinburg time, UTC+5)

Quanav algorithms notes: measurement model and likelihood, algorithm schemes, tensor-train (TT) grid filter, Grover/QAOA benchmarks. Numbers are given with sources `[S#]` and labelled **calculation** (a derived value), **assumption** (not confirmed by a source) or **bench** (to be measured on hardware).

**Start with `FINAL-variants.md`.**

| File | Contents |
|---|---|
| `FINAL-variants.md` | **Summary:** variants (1) TT grid filter over (N, E, δψ, offset) + KF, (2) Viterbi/TERCOM over a profile ≥20–50 km with Fisher-information gating, (3) optional magnetic field + terrain; the ground-side module `quanav.quantum` (pairs A and B); for each: inputs, state, complexity, expectations on the Pi, bench measurements, risks; plan of the first experiments |
| `likelihood-rm3100.md` | Measurement model: scalar \|B\| and vector, spatially correlated map-error covariance \(\Sigma=\sigma_w^2I+\sigma_{\mathrm{map}}^2R(d;\ell)+\sigma_{\mathrm{off}}^2\mathbf 1\mathbf 1^\top\), offset as a random walk, error budget, Student-t, calibration (preflight, online), datasheet numbers for RM3100/QMC5883L, table of closed and open questions |
| `schemes.md` | Pairs “quantum formulation + classical analogue” A, B, C with the physics critique: what was removed from the onboard side, what remains a ground-side benchmark |
| `tt-step-pi.md` | One step of the TT/MPS grid filter (predict/update/rounding/moments/modes), complexity, results of the 2D prototype on x86; Sec. 9 — 4D state (N, E, δψ, offset) |
| `grover-residual-pair.md` | Pair A: Grover over the residual in Qiskit as a ground-side benchmark vs the classical PMF; Sec. 0 — critique (41 % of cells marked, oracle cost, ibm_fez noise); comparison protocol and what must not be claimed |
| `grover_residual_demo.py`, `grover_residual_results.json` | Qiskit 1.4.6 + qiskit-aer 0.18.4 demo on a **synthetic** map and its results |
| `tt_step_proto.py`, `tt_step_proto_results.json` | 2D prototype of the low-rank filter vs the dense PMF (numpy), synthetic data, x86 VM (not a Pi) |
| `requirements-demo.txt` | Package versions to reproduce the demos |
| `refs/README.md` | Links to the PNI/QST documents (the PDFs themselves are not included for copyright reasons) |

## Running

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-demo.txt                   # numpy, qiskit==1.4.6, qiskit-aer==0.18.4
python grover_residual_demo.py --n 6 8 10 --out /tmp/grover.json   # ~10-70 s on x86
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tt_step_proto.py --out /tmp/tt.json   # ~40 s (x86); run on a Raspberry Pi for a real measurement
```
`tt_step_proto.py` needs numpy only (a Quanav dependency). Without `--out` the scripts write JSON to the current folder and overwrite `grover_residual_results.json` / `tt_step_proto_results.json` there; use `--out` or a temporary folder to keep the results stored in the repository.

## Data status

- The demo and the prototype run on **synthetic** maps in arbitrary units. They confirm the mechanics (Aer agrees with theory; the low-rank filter agrees with the dense one), not the information content of EMAG2.
- **Not measured:** run time on a Raspberry Pi; the 4D filter; real EMAG2 windows in the simulator; RM3100 noise, Allan deviation, drift and motor interference on a bench.
- **Open:** correlation length \(\ell\) of the EMAG2 error (assumption 10–20 km); no open Russian regional surveys were found; the dependence of the airframe interference on the sensor offset (nT/A) for an RM3100 on a small UAV was not found in the literature; residual scale error \(s\) (\(10^{-4}\) in the budget, assumption); \(P_\theta\) is to be taken from ArduPilot/PX4 EKF logs.
- Data licence: EMAG2v3 is marked “Not to be used for navigation” (`../sources.md`); Quanav is a research prototype.
