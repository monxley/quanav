# Quanav: mathematical schemes of the pairs “quantum formulation + classical analogue” (v0.2)

Quanav algorithms notes. Date: 08.12.2026 (Yekaterinburg time, UTC+5). v0.1 predates the physics review; v0.2 includes its critique.
Project scope: onboard (Raspberry Pi, offline) — classical code, the only “quantum” part being quantum-inspired mathematics (TT/MPS tensor networks); on the ground — the research module `quanav.quantum` on Qiskit (Aer or free IBM Quantum). Ideas come in pairs and are compared fairly.

Sensors: MEMS IMU + RM3100 (QMC5883L is not suitable for position fixing, 200 nT). Map: EMAG2v3 / WDMAM / regional. Baseline: EKF/UKF, RBPF/MPF (Canciani, MagNav.jl), TERCOM/ICCP. Parameters and numbers — `likelihood-rm3100.md`; final list of variants — `FINAL-variants.md`.

Labels: **calculation** / **assumption**. Complexity — orders of magnitude.

## Summary of changes relative to v0.1

| Pair | Was (v0.1) | Now (v0.2) | Reason |
|---|---|---|---|
| A-Q Grover over cells | ground-side benchmark | **remains** a ground-side benchmark, not for navigation | mask oracle = brute force; coherent oracle \(O(N\sqrt N)\); ibm_fez noise at \(N\gtrsim256\) |
| A-C Grover-reweighting on the Pi | onboard, mandatory pair | **removed from the onboard side**; the reference replaced by a PMF with \(L^\beta\), \(\beta\le1\) | the Bayesian step is already optimal and calibrated; reflections cost \(O(N\sqrt N)\) and give uncalibrated weights |
| B-Q QAOA/QUBO | ground-side, equal-standing pair | **ground-side comparison QAOA vs SA vs exact Viterbi** | the chain is solved exactly by Viterbi |
| B-C Viterbi/beam/SA | onboard | **onboard: Viterbi/TERCOM over a profile with FIM gating** = variant 2 | exact DP, cheap |
| C-Q CTQW | ground-side, optional | **optional research, not used onboard** | physically wrong motion model, not optimal as a search on a 2D lattice |
| C-C TT/CPD + heat kernel | onboard, TT mandatory | **onboard: TT grid filter over (N, E, δψ, offset) + KF** = variant 1; the heat kernel replaced by the INS covariance kernel | the INS error is not Brownian: variance \(\propto t^3\) (VRW), \(t^4\) (bias), anisotropic |

---

## Pair A. Position search on the map grid

### A-Q (ground, Qiskit): Grover over cells — ground-side benchmark

**Task.** Grid of \(N=n_xn_y\) cells. The oracle marks cells whose residual is consistent with the measurement window. For a single sample \(r(c)=|z-B_{\mathrm{map}}(c)|/\sigma\) (threshold \(\tau\)); for a real window — \(\chi^2_W\) with covariance \(\Sigma=\sigma_w^2I+\sigma_{\mathrm{map}}^2R(d;\ell)+\sigma_{\mathrm{off}}^2\mathbf 1\mathbf 1^\top\) and a marginalised offset (`likelihood-rm3100.md`, 1.4a), threshold \(W+3\sqrt{2W}\).
Iterations \(\approx\frac{\pi}{4}\sqrt{N/M}\), \(M\) — number of marked cells.

**What the physics critique showed (numbers are calculations; details in `grover-residual-pair.md`, Sec. 0):**
- a single sample at \(\sigma=95\) nT marks \(M/N=0.41\) of the cells (EMAG2, Yekaterinburg): no useful iteration; window \(W=25\) (51 km): \(M/N\approx0.018\) (median);
- a mask oracle costs \(O(NW)\) classically, i.e. it is already brute force;
- a fair oracle (QROM) \(\ge12(N-1)\) CNOT per call, total \(O(N\sqrt N)\) against \(O(N)\);
- on ibm_fez \(F\approx(1-2.848\cdot10^{-3})^G\) drops to guessing at \(N\approx256\)–1024 (upper bound).

**Implementation (done, `grover_residual_demo.py`):** Qiskit, mask oracle, BBHT, Dürr–Høyer, comparison with the numpy analogue. **Purpose: a tutorial benchmark** of \(P_{\mathrm{success}}\) against \(M/N\) and the CNOT budget, on a real map; a run on Aer with the backend noise model and on IBM at \(N=16\)–64.

**Do not claim:** quantum speed-up of navigation.

### A-C (was: Grover-reweighting on the Pi) → now a PMF with a tempered likelihood

Real amplitudes and reflections about the mean are implemented only as a **reference** for checking A-Q (they match Aer exactly). Onboard, one uses
\[
w_c\;\leftarrow\;w_c\cdot L(z\mid c)^{\beta},\quad\beta\le1,
\]
i.e. a point-mass filter [Bergman, Ljung, Gustafsson 1999], \(O(NW)\), which gives a calibrated posterior (unlike the Grover output — a single index).

**Novelty.** Grover for robot localisation: arXiv:2502.00077 (needs a quantum computer; the authors themselves note that hardware limitations cancel the gain). HQIRL (Adv. Robotics 40(14), 2026) — a heuristic for indoor environments. No advantage has been shown for MagNav+IMU.

---

## Pair B. Trajectory matching (measurement window)

### B-Q (ground, Qiskit): QAOA / QUBO — ground-side comparison with Viterbi

**Task.** A window of \(T\) samples, path \(c_1,\dots,c_T\) on the map graph; cost
\[
H_C=\sum_{t=1}^{T}\alpha\,r(c_t;z_t)^2+\sum_{t=1}^{T-1}\beta\,d_{\mathrm{kin}}(c_t,c_{t+1})^2+\gamma\sum_t\mathbf 1[c_t\notin\mathrm{map}].
\]
Physics remarks: (i) \(d_{\mathrm{kin}}\) must come from the covariance of the INS error (VRW \(\propto t^3\), bias \(\propto t^4\)), not be isotropic; (ii) the INS error over the window is almost a rigid shift, so the problem degenerates into a search over \((\delta N,\delta E,\delta\psi,m_{\mathrm{off}})\) (this is TERCOM/ICCP); (iii) a global offset couples all \(t\) and is marginalised analytically; (iv) a one-hot QUBO needs \(TK\) qubits and penalty terms that spoil the QAOA landscape.

**Resources (calculation):** binary encoding \(T\lceil\log_2K\rceil\): \(T=7,K=16\) — 28 qubits = 4 GiB statevector (limit of a 16 GB laptop); \(T=10,K=16\) — 40 qubits = 16 TiB, does not fit. On IBM (120–156 qubits [S55 — Heron r2/r3 156, Nighthawk 120]) one-hot up to \(TK\approx150\); no QAOA results for such a problem were found, **we do not invent numbers**.

**Purpose:** a fair bake-off “QAOA vs SA vs exact Viterbi on the same QUBO” at \(T\lceil\log_2K\rceil\le28\) on Aer. Metrics: energy gap, position error. **QAOA cannot beat an exact polynomial DP**, the expected conclusion is “QAOA is not better”.

### B-C (onboard, Pi): Viterbi / TERCOM over a profile — variant 2

State — (cell shift, offset level); exact DP in \(O(T\cdot K\cdot b)\): \(T=50,K=1600,b=9\) gives \(7.2\cdot10^5\) operations per window (calculation). A fix is issued only when the Fisher information is sufficient (CRLB along the least informed axis below a threshold, ratio of the second peak to the first \(<0.1\)); otherwise the filter only narrows the window. SA/parallel tempering are classical methods with a “quantum-inspired” name; for a chain they are worse than exact DP.

---

## Pair C. Density filter on the map

### C-Q (ground, optional research): CTQW

**Status: optional research without onboard use.** \(H=\gamma L_G+\mathrm{diag}(\text{oracle})\), \(e^{-iHt}\) on a subgraph of the window. Physics remarks:
- CTQW produces interference and ballistic spreading, which a classical density does not have; as a motion model for the INS it is physically wrong (the INS error is a classical process, Fokker–Planck);
- as a search algorithm on a 2D lattice it is not optimal [arXiv:2004.12686]; Childs–Goldstone: PRA 70, 022314 (2004);
- on a QPU it needs the same \(O(N)\) data loading; classically it is computed by Krylov/expm-mult in \(O(t\cdot\mathrm{nnz})\), trivial for \(N=1600\)–40 000.
Recommendation: do not do C-Q, or keep it as a demonstration of quantum search on a graph. **Not included in the list of mandatory pairs.**

### C-C (onboard, Pi): TT grid filter over (N, E, δψ, offset) + KF — variant 1

The posterior over \((\delta N,\delta E,\delta\psi,m_{\mathrm{off}})\) in the INS-error space is stored in TT/MPS format [Oseledets 2011; Zhao, Cui, JMLR 25(244) 2024, arXiv:2301.09891; for terrain-aided navigation: arXiv:2601.07728]. Velocity and accelerometer biases — in a shared KF (Rao–Blackwell). Prediction — convolution with a Gaussian from the INS error model (Pinson/Gauss–Markov), **not a heat kernel** (a heat kernel is acceptable only as a regulariser). Likelihood — Student-t with a correlated map error (through the offset state). Memory (calculation): full 4D float32 grid \(200\times200\times36\times20\) — 110 MB; TT of rank 16 — 250 KB, of rank 32 — 0.97 MB. **In 2D, TT is redundant** (a \(200\times200\) grid takes 0.15 MB) — it pays off in 4D. Rank \(\chi\ge\) number of modes: 16–32, monitor the truncation error; run the grid in the along-track/cross-track frame.

**Novelty (estimate): low to moderate.** TT filters and CPD for terrain-aided navigation are already published; what is new is the application to magnetic navigation on MEMS+RM3100 with a correlated map error. It is an engineering assembly of known parts.

---

## Priority (v0.2)

| # | What | Onboard (Pi) | Ground (`quanav.quantum`) | Status |
|---|---|---|---|---|
| 1 | TT grid filter (C-C) | yes, variant 1 | — | main |
| 2 | Viterbi/TERCOM with gating (B-C) | yes, variant 2 | QAOA vs SA vs Viterbi (B-Q) | main + benchmark |
| 3 | Magnetic field + terrain (joint-likelihood idea) | yes, variant 3, optional | — | optional |
| 4 | Grover over cells (A-Q) | PMF instead of A-C as a reference | yes | benchmark, not navigation |
| 5 | CTQW (C-Q) | no | optional | research |

Summary in `FINAL-variants.md`.
