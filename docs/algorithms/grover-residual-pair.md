# Grover over the residual (Qiskit) vs classical (Pi): ground-side benchmark `quanav.quantum`, pair A

Quanav algorithms notes. Date: 08.12.2026 (Yekaterinburg time, UTC+5). Status: v0.2 (revised after a physics review).
Code: `grover_residual_demo.py` (Qiskit 1.4.6 + qiskit-aer 0.18.4 + numpy), results: `grover_residual_results.json`.
Run: `pip install qiskit==1.4.6 qiskit-aer==0.18.4 numpy`, then `python grover_residual_demo.py --out /tmp/grover.json` from this folder (≈70 s).

**Bottom line of v0.2 (stated plainly).** Pair A remains only a **ground-side research benchmark** of the mechanics of amplitude amplification on a (synthetic, later real) map. For onboard navigation
it is **not needed and not recommended**: the classical Bayesian step on a grid (point-mass filter) is better in every respect. “Grover-reweighting on the Pi” as an onboard algorithm is **dropped** (Sec. 0).

---

## 0. Physics critique and what follows from it

Labels: **calculation** — a derived value, **assumption** — not confirmed by a source. [S#] — as in `likelihood-rm3100.md`.

1. **An oracle on a single sample is meaningless.** On real EMAG2v3 (Yekaterinburg, \(N=5400\) cells of 2′) at \(\sigma=95\) nT and threshold \(2\sigma\), \(M/N=0.41\) of the cells are marked (calculation): what is marked is a strip along a contour line. Then \(\theta=\arcsin\sqrt{0.41}\approx40^\circ\) and \(\lfloor\pi/(4\theta)\rfloor=1\): for \(M/N\ge1/4\) Grover has no useful iteration at all (\(\theta\ge30^\circ\)). Only a window of samples gives a fix: \(W=25\) (51 km), \(\sigma=95\) — \(M/N\approx0.018\) (median), up to \(0.08\) (p90); \(W=10\) (20 km), \(\sigma=11\) — \(M/N\approx0.0004\) (calculation). The threshold \(\tau\) makes sense only for a window ≥20–50 km and with an offset state (an offset of 30–100 nT shifts the whole strip).
2. **A mask oracle equals brute force.** Whoever built the mask has already evaluated all \(r(c)\) in \(O(NW)\) and knows the answer. The quantum part saves nothing [Aaronson 2015, Nature Phys. 11:291]. Grover returns one index per run, while a posterior needs all weights.
3. **A fair (coherent) oracle costs \(O(N)\) gates per call.** QROM map loading: \(\approx N-1\) AND gates, \(4N-4\) T gates [S50 = Babbush et al. 2018, PRX 8, 041015]. With a Toffoli \(\approx6\) CNOT and ×2 for compute/uncompute: \(\ge12(N-1)\) CNOT per call (calculation). In total
   \[
   \text{CNOT}\;\gtrsim\;12(N-1)\cdot\tfrac{\pi}{4}\sqrt{N/M},
   \]
   i.e. \(O(N\sqrt N)\) against \(O(N)\) for the classical side: **there is no speed-up even on an ideal machine.** Calculated numbers: \(N=1024,M=16\): \(7.4\cdot10^4\) CNOT; \(N=4096\): \(5.9\cdot10^5\); \(N=65\,536\): \(3.9\cdot10^7\).
   Qubits: mask — \(n+1\), \(n=\lceil\log_2N\rceil\); coherent oracle \(\approx2n+2b+1\) (a circuit estimate, \(b=10\) bits — **assumption**). Aer statevector: \(16\cdot2^q\) bytes [S52]; on a 16 GB laptop \(q\le29\), and the coherent oracle fits only for \(N=16\) (29 qubits, 8 GiB).
4. **Real hardware (ibm_fez) eats the gain.** Upper bound on fidelity \(F\approx(1-\varepsilon_2)^G\), \(\varepsilon_2=2.848\cdot10^{-3}\) — median CZ error on ibm_fez, July 2024 [S56 = arXiv:2410.00916]; \(G\) is the number of two-qubit gates (single-qubit errors, readout and SWAP routing are not included, so the bound is **optimistic**). For the mask oracle: \(N=16\): \(F\approx0.81\); \(N=64\): \(0.44\); \(N=256\): \(0.085\); \(N=1024\): \(9\cdot10^{-7}\), i.e. \(P\) drops to the guessing level \(M/N\) already at \(N\approx256\)–\(1024\) (calculation). IBM Open free plan: up to 10 minutes of QPU per 28 days [S54].
5. **Grover-reweighting on the classical side (A-C) is dropped from the onboard side.** After all \(r(c)\) are computed, the Bayesian step \(w\leftarrow w\cdot L(z\mid c)\) is already optimal at \(O(N)\); reflection iterations add \(O(N\sqrt N)\) and give **uncalibrated** weights (the amplitude can “overshoot” the target). Onboard alternative: a point-mass filter with a tempered likelihood \(L^\beta\), \(\beta\le1\), for robustness [S40 = Bergman, Ljung, Gustafsson 1999]. HQIRL [S44] is a heuristic for indoor environments.
6. **The search is at least three-dimensional.** The heading and the speed scale of the INS are also unknown: the search is at least over \((N,E,\delta\psi)\), not over cells (N,E).
7. **\(\Sigma\) in the oracle.** The 95 nT map error is correlated and must not be treated as white: one needs \(\Sigma=\sigma_w^2I+\sigma_{\mathrm{map}}^2R(d;\ell)+\sigma_{\mathrm{off}}^2\mathbf 1\mathbf 1^\top\), \(\ell\) — assumption 10–20 km (`likelihood-rm3100.md`, Sec. 1.4a). The statistic \(r(c)\) is defined through \(\chi^2_W\) with threshold \(W+3\sqrt{2W}\).

**What remains valuable.** A tutorial benchmark: (a) Aer agrees with theory; (b) the metric \(P_{\mathrm{success}}\) against \(M/N\) and the CNOT budget on a real map; (c) a run on Aer with the noise model of a real backend (`AerSimulator.from_backend`, [S53]) and on IBM at \(N=16\)–64.

**What is not representative in the tables below.** The demo runs on a **synthetic** map with \(K/M\approx0.06\)–\(0.075\) (4/64, 2/256, 77/1024), i.e. much “better” than the \(M/N=0.41\) of a real single sample. These numbers confirm the mechanics, not the information content of EMAG2.

---

## 1. Problem statement (common to both sides)

A map window of \(M=2^n\) cells \(c\) (on a grid \(n_x\times n_y\), \(n_xn_y=M\)), a short track of \(L\) measurements with INS displacements \(\mathbf d_j\):
\[
r(c) = \sum_{j=1}^{L}\frac{\big(z_j - T(c+\mathbf d_j)\big)^2}{\sigma^2},\qquad
f(c) = [\,r(c)\le\tau\,],\qquad \tau = \chi^2_{L}(1-\alpha).
\]
At the true cell \(r\sim\chi^2_L\) (if the noise model is correct), so it is marked with probability \(1-\alpha\). \(K=|\{c: f(c)=1\}|\) is not known in advance.
\(\sigma\), \(T\) and the noise model come from `likelihood-rm3100.md` (the demo uses synthetic data).

## 2. (a) Quantum side — Qiskit

### 2.1 Circuit
\[
|s\rangle=H^{\otimes n}|0\rangle,\quad O_f|c\rangle=(-1)^{f(c)}|c\rangle,\quad D = 2|s\rangle\langle s|-I,\quad G=D\,O_f .
\]
With \(\sin\theta=\sqrt{K/M}\): \(\Pr[\text{marked after }k\text{ iterations}]=\sin^2\!\big((2k+1)\theta\big)\), \(k^*=\lfloor \pi/(4\theta)\rfloor\approx\lfloor\tfrac{\pi}{4}\sqrt{M/K}\rfloor\) [Grover 1996; BBHT 1998].
In the code: `grover_operator(oracle)` (Qiskit) = oracle + standard diffuser.

### 2.2 Two oracle variants

**O-mask (implemented).** Compute \(r(c)\) classically for all \(c\), obtain the marked set, build \(O_f\) as \(K\) multi-controlled \(Z\) gates (with X wrappers).
Build cost \(O(ML)\) classically + \(K\) MCZ per iteration. **This kills the asymptotics**: whoever built the mask already knows the answer in \(O(M)\);
here Grover is only a demonstration of the mechanics and a benchmark, not a navigation algorithm.

**O-arith (theoretical).** Compute \(r(c)\) reversibly over a superposition of addresses:
\[
|c\rangle|0\rangle \xrightarrow{\text{QRAM}\times L}|c\rangle|T(c+\mathbf d_1)\rangle\cdots
\xrightarrow{\text{arith.}}|c\rangle|r(c)\rangle \xrightarrow{\text{compare}\ \le\tau}\ (-1)^{f(c)} \xrightarrow{\text{uncompute}} .
\]
Resources (symbolic; \(b\) — bits per map value, \(b'\approx 2b+\lceil\log_2 L\rceil\)): registers \(n + Lb + b' + O(b)\) logical qubits;
subtraction \(O(b)\), squaring \(O(b^2)\) Toffolis per point, summation \(O(Lb')\), comparison \(O(b')\), all ×2 for uncompute.
The bottleneck is **QRAM** [Giovannetti, Lloyd, Maccone 2008]: bucket-brigade gives query depth \(O(\log M)\) but requires \(O(M)\) physical routing elements;
without QRAM, loading a table with a multiplexer costs \(O(M)\) gates **per call**, and the total time becomes \(O(M\sqrt M)\) — worse than brute force.
General discussion of these caveats: Aaronson, “Read the fine print”, Nature Physics 11:291–293 (2015). On Aer, O-arith is realistic only for very small \(n\) and \(b\); not implemented in v0.1.

### 2.3 Unknown \(K\)

- **BBHT (implemented):** \(m\leftarrow1\); random \(j\in[0,m)\); \(j\) iterations of \(G\); measure \(c\); check \(f(c)\) classically (one evaluation of \(r(c)\)); otherwise \(m\leftarrow\min(\lambda m,\sqrt M)\), \(\lambda=6/5\).
  Expected number of iterations \(O(\sqrt{M/K})\) [Boyer, Brassard, Høyer, Tapp 1998]. If \(K=0\), a limit is needed (in the code `max_calls`).
- **Quantum counting (not implemented, described):** phase estimation on \(G\) with \(t\) control qubits, \(Q=2^t\) applications of \(G\); estimate \(\tilde K\) with
  \(|\tilde K-K|<\frac{2\pi\sqrt{K(M-K)}}{Q}+\frac{\pi^2M}{Q^2}\) with probability \(\ge 8/\pi^2\) [Brassard, Høyer, Mosca, Tapp 2002, theorem on counting solutions].
  For Quanav it is useful as a “map ambiguity indicator” (large \(K\) → the map is uninformative in the window), but a controlled \(G\) doubles the circuit cost.
- **Dürr–Høyer (implemented):** search for \(\arg\min_c r(c)\) by repeated BBHT with threshold “less than current” [Dürr, Høyer 1996, arXiv:quant-ph/9607014]; \(O(\sqrt M)\) calls,
  budget in the code \(22.5\sqrt M\). This is a fair quantum analogue of “brute-force argmin”. In our implementation the oracle of every round is again built from a mask — the same caveat.

### 2.4 Size limits on Aer (measured, x86 VM)

Statevector — \(16\cdot2^n\) bytes (complex128). `AerSimulator(method="statevector")` on this machine (15 GB RAM) reports a maximum of **29 qubits**.
The real bottleneck is not memory but depth: an MCZ on \(n\) qubits without ancillas decomposes into hundreds to thousands of CX (Table 3.2), and O-mask contains \(K\) such MCZs per iteration.
Time of one iteration on Aer up to \(n=14\) ~0.02 s, at \(n=16\) a jump to ~0.4 s (probably Aer switching on parallelisation: `statevector_parallel_threshold = 14` — a hypothesis, not checked), \(n=24\) ~1.6 s.
For free IBM: the depths in the table exceed by orders of magnitude what current devices without error correction can tolerate (the fidelity estimate with \(\varepsilon_2=2.848\cdot10^{-3}\) on ibm_fez, July 2024, is in Sec. 0, item 4; when running, check the current backend calibrations).

## 3. Demo run results (08.12.2026, actual runs)

Environment: Python 3.13.5, qiskit 1.4.6, qiskit-aer 0.18.4, numpy 2.5.5, x86_64 (Intel Xeon VM, 8 vCPU). Synthetic periodic map (sum of Gaussian blobs, arbitrary units),
\(L=4\), \(\sigma=0.1\), \(\alpha=0.01\Rightarrow\tau=\chi^2_4(0.99)=13.28\). In all three runs the true cell was among the marked ones. All parameters at their defaults (`--n 6 8 10`, `--seed 1`, `--scaling 6 8 10 12 14 16 20 24`), command:
`python grover_residual_demo.py --out /tmp/grover.json` (≈70 s).

### 3.1 Search and classical baselines

| n | M | K | iterations k* | P_succ theory | P_succ Aer (4000 shots) | P(true cell) Aer | CX of the whole circuit (basis cx/rz/sx/x) | depth | BBHT: oracle calls mean / median / max (30 runs) | √(M/K) | M/K | Dürr–Høyer (10 runs): P(argmin), calls mean | brute force: r evaluations, argmin error, cells |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 6 | 64 | 4 | 3 | 0.9613 | 0.9587 | 0.2405 | 1260 | 2437 | 1.1 / 1 / 3 | 4.00 | 16.0 | 1.0, 9.8 | 64, 0.0 |
| 8 | 256 | 2 | 8 | 0.9956 | 0.9965 | 0.4920 | 5280 | 9697 | 43.6 / 38 / 123 | 11.31 | 128.0 | 0.9, 243.3 | 256, 1.0 |
| 10 | 1024 | 77 | 2 | 0.9673 | 0.9665 | 0.0115 | 69264 | 139379 | 7.9 / 5 / 62 | 3.65 | 13.3 | 1.0, 112.1 | 1024, 1.0 |

| n | statevector, MiB (16·2^n bytes) | time of 1 iteration on Aer (100 shots), s | CX of one iteration (oracle with 1 MCZ + diffuser, no ancillas) | depth |
|---|---|---|---|---|
| 6 | 64 | 0.0009766 | 0.016 | 168 | 330 |
| 8 | 256 | 0.003906 | 0.018 | 440 | 825 |
| 10 | 1024 | 0.01562 | 0.018 | 888 | 1817 |
| 12 | 4096 | 0.0625 | 0.017 | 1464 | 3197 |
| 14 | 16384 | 0.25 | 0.018 | 2168 | 4961 |
| 16 | 65536 | 1 | 0.360 | 3000 | 7109 |
| 20 | 1048576 | 16 | 0.679 | not computed | — |
| 24 | 16777216 | 256 | 1.647 | not computed | — |

| n | likelihood-weighting: MAP error, cells; E[error], cells; p(true cell) | numpy amplitude analogue: P_succ; P(true cell) | soft-reweight: argmax error, cells | random sampling until a marked cell: expected M/K trials |
|---|---|---|---|---|
| 6 | 0.0; 0.19; 0.914 | 0.9613; 0.2403 | 0.0 | 16.0 |
| 8 | 1.0; 0.94; 0.058 | 0.9956; 0.4978 | 1.0 | 128.0 |
| 10 | 1.0; 2.91; 0.048 | 0.9673; 0.0126 | 1.0 | 13.3 |

(First table — quantum side with known \(K\), BBHT and Dürr–Høyer + brute force; second — scaling of one iteration; third — classical side.)

### 3.2 What follows from this
1. **The mechanics agree with theory:** \(P_{\text{succ}}\) on Aer matches \(\sin^2((2k^*+1)\theta)\) within sampling noise (0.9587 vs 0.9613; 0.9965 vs 0.9956; 0.9665 vs 0.9673).
   The numpy amplitude analogue gives the same probabilities **exactly** (it is the same linear algebra).
2. **Grover finds “some marked cell”, not “the true one”.** At \(K=77\) (\(n=10\)) the probability of the true cell is 0.0115 ≈ \(1/K\). Navigation needs argmin/posterior,
   i.e. Dürr–Høyer or classical likelihood-weighting. The threshold \(\tau\) sets \(K\) and reflects the map ambiguity, not the algorithm.
3. **BBHT:** mean number of iterations 1.1 / 43.6 / 7.9 against \(\sqrt{M/K}\) = 4.0 / 11.3 / 3.65 and \(M/K\) = 16 / 128 / 13.3. The order is \(\sqrt{M/K}\), with a noticeable constant and a large spread (max 123 at \(n=8\)).
   For small \(M/K\), BBHT often succeeds already at \(j=0\), i.e. on a classical random guess.
4. **Dürr–Høyer:** argmin found in 10/10, 9/10, 10/10 runs; iterations on average 9.8 / 243 / 112 against \(M\) = 64 / 256 / 1024 evaluations of \(r\) for brute force — and each oracle round is built
   from the full classical \(r\), so there is no gain by construction.
5. **Circuit cost:** the whole circuit at \(n=10\) — 69 264 CX, depth 139 379 (decomposition without ancillas in the cx/rz/sx/x basis, all-to-all connectivity; with a real chip topology it will be larger).
6. **Classical side:** brute force and likelihood-weighting for \(M\le1024\) take fractions of a millisecond and give the full posterior (MAP, expected error, \(p\) of the true cell) — information that a single Grover run does not give.

## 4. (b) Classical analogue (verification reference, not an onboard algorithm)

Same script, functions `numpy_grover_probs`, `numpy_soft_reweight`.

0. **Status after the physics review:** items 1–2 below are needed only as a reference for checking the Qiskit code and as “how not to do it onboard”; on the Pi item 3 is used (PMF / likelihood-weighting, with \(L^\beta\) if needed).
1. **Real amplitudes (exact imitation of Grover):** \(a\leftarrow\mathbf 1/\sqrt M\); repeat \(k\) times: \(a_c\leftarrow -a_c\) if \(f(c)=1\); \(a\leftarrow 2\bar a\mathbf 1 - a\). \(O(M)\) per iteration, \(O(M\sqrt{M/K})\) in total — **worse** than brute force \(O(M)\); useful only as a reference and for checking the Qiskit code.
2. **Soft-reweight (“quantum-inspired” heuristic, not recommended for the onboard side):** \(a\leftarrow a\odot e^{-\beta (r-r_{\min})/2}\), reflection about the mean, normalisation. This is neither Grover nor Bayes; in the demo argmax matched the brute-force argmin (error 0 / 1 / 1 cells). Without theory — only as a benchmark candidate.
3. **Fair baselines (mandatory):**
   - brute force \(\arg\min r\): \(O(ML)\);
   - likelihood-weighting on a grid (= one update of a point-mass filter [Bergman 1999]): \(w_c\propto e^{-\beta r(c)/2}\), \(\beta\le1\), with a log-shift, MAP/mean/covariance, \(O(ML)\); **this is the recommended onboard step**;
   - PF/RBPF (MagNav.jl `:mpf`) and TERCOM-like window correlation — on real tracks;
   - random sampling until the first marked cell: expected \(M/K\) trials (the bar that BBHT must beat in number of calls).

## 5. (c) Comparison protocol

**Data (v0.2).** Added requirement: real EMAG2v3 windows (Urals, Moscow, Kazan, Kursk magnetic anomaly (KMA)) with \(M/N\) from Sec. 0, item 1, not only synthetic data with \(K/M<0.1\). The same set: (1) synthetic maps with a controlled correlation length and \(K\); (2) real EMAG2v3 / regional map tiles with tracks simulated according to `likelihood-rm3100.md`; one seed list.
Identical \(r(c)\), \(\tau\), \(L\), windows \(M=2^n\), \(n=6..12\) (Aer), \(n\le 5..6\) (IBM, if at all).

**Metrics (all sides):**
| Metric | Quantum | Classical |
|---|---|---|
| oracle calls / evaluations of \(r\) | iterations of \(G\) + classical BBHT checks | number of evaluations of \(r(c)\) |
| \(P\)(a marked cell found), \(P\)(argmin found) | over shots/runs | 1 (deterministic) |
| position error, cells and metres | to the true cell | same |
| “oracle build cost” | **count** \(O(ML)\) for O-mask and \(\ge12(N-1)\) CNOT per call for O-arith | — |
| wall-clock time | Aer/IBM queue+run separately | Pi, ms |
| circuit resources | qubits, CX, depth after transpile for the backend | RAM, ms |

**Reporting.** Median and spread over ≥30 runs; table with \(M, K, \sqrt{M/K}, M/K\); package versions; seed.

**What must NOT be claimed:**
- “quantum speed-up of navigation” — at these sizes there is none; with O-mask there is none in principle;
- comparison of “oracle calls” without counting the oracle build cost;
- Aer time as “quantum time” (it is a classical simulation, exponential in \(n\));
- IBM results without stating backend, date, number of shots and mitigation;
- that Grover “finds the position”: it finds one of the \(K\) consistent cells;
- that pair A is suitable for onboard navigation (see Sec. 0): it is a ground-side benchmark;
- a “speed-up” by number of oracle calls without counting the \(O(N)\) per call and without ibm_fez noise (\(N\gtrsim256\) — at the guessing level).

**What can be claimed:** correctness of the implementation (agreement with theory), resource count of O-arith as a function of \(n,L,b\), comparison by number of queries in the oracle model **with an explicit caveat**.

## 6. Novelty and related work (stated plainly)
- Grover for robot localisation on a 2D map: Antero et al., arXiv:2502.00077 — splitting by axes, exact pattern matching, maps of 2×3 and 4×4 qubit cells,
  simulation and IBM; the authors claim “significant speedup” but write themselves that current hardware limitations cancel the advantage. Our variant differs by a threshold on the
  statistical residual (\(\chi^2\)) instead of exact matching and by handling unknown \(K\); there is no fundamental novelty in the quantum part.
- Spatial search by quantum walk: Childs, Goldstone, Phys. Rev. A 70, 022314 (2004), arXiv:quant-ph/0306054.
- No quantum work on MagNav with a fair comparison was found; this is not proof that none exists.

## 7. References
- Grover, “A fast quantum mechanical algorithm for database search”, STOC 1996, arXiv:quant-ph/9605043.
- Boyer, Brassard, Høyer, Tapp, “Tight bounds on quantum searching”, Fortschr. Phys. 46:493–506 (1998), arXiv:quant-ph/9605034.
- Brassard, Høyer, Mosca, Tapp, “Quantum Amplitude Amplification and Estimation”, AMS Contemp. Math. 305:53–74 (2002), arXiv:quant-ph/0005055.
- Dürr, Høyer, “A Quantum Algorithm for Finding the Minimum”, arXiv:quant-ph/9607014 (1996).
- Giovannetti, Lloyd, Maccone, “Quantum random access memory”, PRL 100, 160501 (2008), arXiv:0708.1879.
- Aaronson, “Read the fine print”, Nature Physics 11:291–293 (2015).
- Babbush et al., “Encoding Electronic Spectra in Quantum Circuits with Linear T Complexity”, PRX 8, 041015 (2018), https://doi.org/10.1103/PhysRevX.8.041015 — [S50].
- Bergman, Ljung, Gustafsson, “Terrain Navigation Using Bayesian Statistics”, IEEE Control Systems Magazine 19(3):33–40 (1999), https://doi.org/10.1109/37.768538 — [S40].
- Qiskit Aer, AerSimulator / StatevectorSimulator — https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html — [S52, S53].
- IBM Quantum Platform, Plans overview (Open Plan) — https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview — [S54].
- “IBM Quantum Computers: Evolution, Performance, and Future Directions”, arXiv:2410.00916 (ibm_fez, CZ error, July 2024) — [S56].
- AL-Jarrah, “Hybrid quantum-inspired robot localization in indoor environments (HQIRL)”, Advanced Robotics 40(14) (2026), https://doi.org/10.1080/01691864.2026.2700313 — [S44].
- Antero, Sierra, Oñativia, Ruiz, Osaba, “Robot Localization aided by Quantum Algorithms”, arXiv:2502.00077; code https://github.com/uantero/paper_2024_quantumlocalization .
