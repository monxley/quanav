# TT grid filter for teach-and-repeat (SIMULATED)

Branch `feat/tt-filter`, 08.12.2026 (Yekaterinburg time, UTC+5). Code: `src/quanav/tensor/` (TT toolkit, TT and dense grid filters, EKF, PF), `src/quanav/teach_repeat.py` (scenario and Monte Carlo), `examples/teach_repeat_*.toml` (parameters with sources), `scripts/bench_tt_step.py` (step-time benchmark), `tests/test_tt.py`. Specification: `docs/algorithms/tt-filter-spec.md` (math notes) and `docs/research/loop-closure-scheme.md` (physics notes); both are published separately from this branch.

**Every number below is a simulation on an x86 VM. Nothing is measured in flight or on a Raspberry Pi.** "Quantum-inspired" means only the tensor-train (MPS) mathematics; nothing runs on a quantum computer.

## 1. Threat model and scenario

Radio jammed, no sky, no pre-loaded maps. The drone (20 m/s, 100 m AGL) flies a route once (teach) and then repeats it without GNSS. The only corrections are loop closures against its own teach pass:

- **thermal keyframes**: (s, c) with σ ~ U(0.3, 1.2) m every 10 s, dropout 0.3, a thermal outage window (120 s by default, 300 s in the stress case), a cross-track footprint of ±54 m and an along-track search window of ±200 m, **10 % false closures** (offsets 40–300 m);
- **magnetic profile** |B| − IGRF over a 250 s (5 km) window: along-track only, multimodal. Scenario A (pessimistic): σ 100 m, 34 % gross errors (main-lobe threshold errors, the true peak kept with half weight), one side peak. Scenario B (optimistic): σ 10 m, no gross errors, side peak at 435–900 m.

State, relative to the teach pass in the teach frame: along-track s, cross-track c, heading error δψ (Gauss–Markov σ 1.4°, τ 1200 s; the spatial part of the heading error, ℓ 5 km, is common to both passes and cancels), odometry scale error k (1.2 %, variants 0.5 % and 3 %). This δψ state is the heading-bias state b_ψ that the spec makes mandatory. The repeat vehicle steers on its own estimate (ideal control), so a thermal closure is available only while the estimation error is inside the footprint; this is how a lost filter loses its closures.

## 2. Filters

- **TT** (`TTGridFilter`): 4-D grid (k, s, c, δψ) = 24 × 160 × 80 × 40, steps 0.25 % (wider for k 3 %), 5 m, 5 m, 0.25°, exactly the spec grid. Moving window that follows the mean. Predict: residual advection −vΔt[(k − k̄)∂s + (sin δψ − sin ψ̄)∂c] as a TT operator (first-order upwind, monotone), Strang splitting around separable diffusion (Gauss–Markov decay of δψ, k random walk, odometry noise), TT-SVD rounding ε = 1e-3, r_max 16 (24 when the marginal is multimodal), normalisation, logging of rank, rounding loss, negative mass and edge loss. Update: L = π0 + (1 − π0) Σ w_j N(·; μ_j, Σ_j) built from rank-1 terms, Hadamard product, rounding. No cross approximation.
- **Dense grid** (`DenseGridFilter`): the same operators on an ndarray, with clipping of negatives. Used as the accuracy reference on a coarse grid (12 × 80 × 40 × 20).
- **EKF**: one Gaussian over (s, c, δψ, k), best mixture peak by log score, 99 % χ² gate, Joseph form.
- **PF**: bootstrap PF with the same mixture likelihood, 2000 and 5000 particles, systematic resampling at ESS < N/2, regularisation kernel (Silverman bandwidth). A plain RBPF was not built: in this reduced model there are no linear sub-states left to marginalise (velocity, baro, attitude and IMU biases are not simulated).

## 3. Results (Monte Carlo, 50 runs per scenario, same seeds and trajectories for all filters)

The final error is at the end of the 1200 s (24 km) repeat pass. 95 % CI is a bootstrap of the median. NEES of a consistent filter is 2 for position (2 dof) and 1 for δψ. "Runs > 30 m" is the fraction of runs whose final error exceeds 30 m; "false lock" means some step with error > 30 m and position NEES > 50.

| Scenario | Filter | Final err median, m [95 % CI] | p90, m | runs > 30 m | RMSE median, m | NEES pos (mean / median; ideal 2) | NEES δψ (mean; ideal 1) | 95 % HPD coverage | Gaussian 95 % coverage | false lock |
|---|---|---|---|---|---|---|---|---|---|---|
| drone-A | tt16 | 1.8 [1.5, 2.4] | 5.0 | 4 % | 4.5 | 1.23 / 0.76 | 0.64 | 93.8 % | 97.9 % | 0 % |
| drone-A | tt8 | 1.8 [1.5, 2.4] | 5.0 | 4 % | 4.5 | 1.24 / 0.76 | 0.64 | 93.8 % | 97.8 % | 0 % |
| drone-A | tt4 | 2.1 [1.5, 2.5] | 4.5 | 4 % | 4.4 | 1.32 / 0.77 | 0.72 | 93.0 % | 97.1 % | 0 % |
| drone-A | pf2000 | 1.3 [0.8, 1.8] | 356.8 | 16 % | 4.3 | 8.38 / 1.36 | 1.02 | 86.2 % | 85.8 % | 6 % |
| drone-A | pf5000 | 1.1 [0.7, 1.3] | 44.5 | 10 % | 4.3 | 3.49 / 1.27 | 1.20 | 90.2 % | 88.4 % | 4 % |
| drone-A | ekf | 1.0 [0.7, 1.3] | 2.9 | 4 % | 4.3 | 2.37 / 1.45 | 1.07 | 92.3 % | 92.3 % | 0 % |
| drone-B | tt16 | 2.0 [1.6, 2.5] | 4.9 | 4 % | 4.5 | 1.25 / 0.76 | 0.64 | 93.8 % | 97.8 % | 0 % |
| drone-B | pf2000 | 1.2 [0.8, 2.0] | 307.0 | 14 % | 4.3 | 4.51 / 1.32 | 1.11 | 87.5 % | 88.8 % | 6 % |
| drone-B | ekf | 1.0 [0.7, 1.4] | 2.9 | 4 % | 4.2 | 2.25 / 1.42 | 1.07 | 92.9 % | 92.9 % | 0 % |
| drone-A-nofalse | tt16 | 1.9 [1.6, 2.1] | 4.2 | 4 % | 4.4 | 1.27 / 0.81 | 0.65 | 93.6 % | 97.7 % | 0 % |
| drone-A-nofalse | pf2000 | 1.0 [1.0, 1.3] | 308.6 | 16 % | 4.2 | 11.19 / 1.31 | 1.08 | 85.0 % | 83.7 % | 4 % |
| drone-A-nofalse | ekf | 1.0 [0.8, 1.1] | 17.8 | 10 % | 3.8 | 2.42 / 1.37 | 1.12 | 90.7 % | 90.7 % | 0 % |
| drone-A-outage300 | tt16 | 2.9 [1.8, 4.8] | 297.5 | 34 % | 11.5 | 1.71 / 0.85 | 0.80 | 91.6 % | 94.9 % | 0 % |
| drone-A-outage300 | pf2000 | 3.7 [1.5, 199.5] | 424.8 | 48 % | 35.6 | 8.66 / 1.45 | 1.08 | 77.2 % | 85.5 % | 6 % |
| drone-A-outage300 | ekf | 2.2 [1.2, 106.1] | 328.3 | 38 % | 11.4 | 2.32 / 1.37 | 1.07 | 92.5 % | 92.5 % | 0 % |
| drone-A-northseeker | tt16 | 1.8 [1.6, 2.2] | 3.8 | 0 % | 4.8 | 1.22 / 0.91 | 0.69 | 95.5 % | 98.9 % | 2 % |
| drone-A-northseeker | pf2000 | 1.2 [0.9, 1.5] | 3.0 | 6 % | 4.6 | 8.56 / 1.32 | 1.59 | 93.0 % | 90.4 % | 6 % |
| drone-A-northseeker | ekf | 1.0 [0.8, 1.4] | 2.5 | 2 % | 4.3 | 2.29 / 1.34 | 1.09 | 92.5 % | 92.5 % | 0 % |
| drone-A-k05 | tt16 | 1.6 [1.4, 2.1] | 3.7 | 4 % | 4.4 | 1.15 / 0.71 | 0.63 | 95.2 % | 98.0 % | 0 % |
| drone-A-k05 | pf2000 | 1.0 [0.7, 1.4] | 26.6 | 10 % | 4.5 | 5.63 / 1.32 | 1.03 | 90.3 % | 87.9 % | 8 % |
| drone-A-k05 | ekf | 0.9 [0.6, 1.3] | 2.9 | 2 % | 4.2 | 2.14 / 1.44 | 1.03 | 94.0 % | 94.0 % | 0 % |
| drone-A-k3 | tt16 | 1.9 [1.6, 2.3] | 4.6 | 4 % | 4.9 | 1.59 / 0.86 | 0.63 | 91.7 % | 97.0 % | 2 % |
| drone-A-k3 | pf2000 | 1.1 [0.8, 1.9] | 630.6 | 18 % | 5.3 | 8.28 / 1.32 | 1.31 | 82.8 % | 85.5 % | 8 % |
| drone-A-k3 | ekf | 1.1 [0.7, 1.4] | 3.2 | 6 % | 4.4 | 4.87 / 1.45 | 1.07 | 90.4 % | 90.4 % | 2 % |

Coarse-grid check, TT against the dense reference (same operators, 12 × 80 × 40 × 20 cells; 10 m, 10 m, 0.5°, 0.6 %):

| Scenario | Filter | Final err median, m [95 % CI] | p90, m | runs > 30 m | RMSE median, m | NEES pos (mean / median; ideal 2) | NEES δψ (mean; ideal 1) | 95 % HPD coverage | Gaussian 95 % coverage | false lock |
|---|---|---|---|---|---|---|---|---|---|---|
| drone-A-dense-check | tt16 | 4.5 [3.9, 5.4] | 8.5 | 4 % | 6.7 | 1.42 / 0.94 | 0.57 | 91.9 % | 97.6 % | 0 % |
| drone-A-dense-check | tt4 | 4.7 [3.9, 5.3] | 8.1 | 4 % | 6.7 | 1.44 / 0.96 | 0.59 | 91.9 % | 97.4 % | 0 % |
| drone-A-dense-check | dense | 3.9 [3.5, 5.1] | 7.0 | 4 % | 6.5 | 1.22 / 0.85 | 0.56 | 94.5 % | 98.4 % | 0 % |

In a single 600 s run on this coarse grid the TT mean differs from the dense mean by at most 0.93 m (median 0.08 m) at ε = 1e-3 and by at most 0.01 m at ε = 1e-5, so the TT approximation itself is accurate; the remaining Monte Carlo difference comes from rounding at ε = 1e-3 together with the closed-loop footprint decisions.

Compute and robustness (timings measured while other jobs were loading the VM, so they are upper-bound-ish and noisy):

| Scenario | Filter | predict ms (median, loaded box) | update ms | rank max | state KiB (median) | rounding loss max | negative mass max | runs lost thermal footprint | recovery after false closure: harmful / p90 / max, s |
|---|---|---|---|---|---|---|---|---|---|
| drone-A | tt16 | 2.53 | 0.85 | 11 | 4.2 | 8.8e-04 | 8.3e-03 | 4 % | 0 % / 0 / 20 |
| drone-A | tt8 | 2.66 | 0.86 | 8 | 4.2 | 1.5e-03 | 8.3e-03 | 4 % | 0 % / 0 / 20 |
| drone-A | tt4 | 2.10 | 0.81 | 5 | 4.2 | 6.3e-03 | 4.0e-01 | 4 % | 0 % / 0 / 20 |
| drone-A | pf2000 | 0.13 | 0.39 | – | 78.1 | 0.0e+00 | 0.0e+00 | 16 % | 0 % / 0 / 0 |
| drone-A | pf5000 | 0.31 | 0.88 | – | 195.3 | 0.0e+00 | 0.0e+00 | 10 % | 0 % / 0 / 0 |
| drone-A | ekf | 0.01 | 0.04 | – | 0.2 | 0.0e+00 | 0.0e+00 | 4 % | 0 % / 0 / 0 |
| drone-B | tt16 | 2.23 | 0.87 | 11 | 4.2 | 8.8e-04 | 6.1e-03 | 4 % | 0 % / 0 / 20 |
| drone-B | pf2000 | 0.13 | 0.39 | – | 78.1 | 0.0e+00 | 0.0e+00 | 16 % | 0 % / 0 / 0 |
| drone-B | ekf | 0.01 | 0.04 | – | 0.2 | 0.0e+00 | 0.0e+00 | 4 % | 0 % / 0 / 0 |
| drone-A-nofalse | tt16 | 2.10 | 0.78 | 11 | 4.2 | 8.8e-04 | 3.5e-03 | 4 % | – |
| drone-A-nofalse | pf2000 | 0.13 | 0.38 | – | 78.1 | 0.0e+00 | 0.0e+00 | 16 % | – |
| drone-A-nofalse | ekf | 0.01 | 0.04 | – | 0.2 | 0.0e+00 | 0.0e+00 | 10 % | – |
| drone-A-outage300 | tt16 | 2.28 | 0.81 | 11 | 5.4 | 8.8e-04 | 1.3e-02 | 36 % | 0 % / 0 / 20 |
| drone-A-outage300 | pf2000 | 0.13 | 0.37 | – | 78.1 | 0.0e+00 | 0.0e+00 | 52 % | 0 % / 0 / 0 |
| drone-A-outage300 | ekf | 0.01 | 0.04 | – | 0.2 | 0.0e+00 | 0.0e+00 | 40 % | 0 % / 0 / 0 |
| drone-A-northseeker | tt16 | 1.56 | 0.70 | 8 | 4.0 | 8.0e-04 | 1.3e-02 | 0 % | 0 % / 0 / 20 |
| drone-A-northseeker | pf2000 | 0.13 | 0.36 | – | 78.1 | 0.0e+00 | 0.0e+00 | 6 % | 1 % / 0 / 371 |
| drone-A-northseeker | ekf | 0.01 | 0.04 | – | 0.2 | 0.0e+00 | 0.0e+00 | 2 % | 0 % / 0 / 0 |
| drone-A-k05 | tt16 | 2.33 | 0.80 | 11 | 4.8 | 8.9e-04 | 1.8e-03 | 4 % | 0 % / 0 / 20 |
| drone-A-k05 | pf2000 | 0.13 | 0.39 | – | 78.1 | 0.0e+00 | 0.0e+00 | 10 % | 0 % / 0 / 0 |
| drone-A-k05 | ekf | 0.01 | 0.04 | – | 0.2 | 0.0e+00 | 0.0e+00 | 2 % | 0 % / 0 / 0 |
| drone-A-k3 | tt16 | 1.83 | 0.75 | 12 | 3.3 | 8.9e-04 | 4.7e-03 | 4 % | 0 % / 0 / 20 |
| drone-A-k3 | pf2000 | 0.13 | 0.37 | – | 78.1 | 0.0e+00 | 0.0e+00 | 18 % | 0 % / 0 / 0 |
| drone-A-k3 | ekf | 0.01 | 0.04 | – | 0.2 | 0.0e+00 | 0.0e+00 | 6 % | 0 % / 0 / 120 |
| drone-A-dense-check | tt16 | 1.09 | 0.55 | 8 | 1.7 | 8.2e-04 | 1.3e-03 | 4 % | 1 % / 0 / 20 |
| drone-A-dense-check | tt4 | 1.10 | 0.55 | 6 | 1.7 | 1.3e-02 | 3.5e-02 | 4 % | 1 % / 0 / 20 |
| drone-A-dense-check | dense | 60.65 | 5.57 | – | 6000.0 | 0.0e+00 | 0.0e+00 | 4 % | 1 % / 0 / 20 |

## 4. Step time and memory at fixed ranks (x86, `scripts/bench_tt_step.py`)

| forced rank | predict, ms (median / p90) | thermal update, ms | magnetic update, ms | state, KiB |
|---|---|---|---|---|
| 4 | 5.6 / 5.8 | 1.4 | 2.4 | 32 |
| 8 | 28.3 / 29.1 | 4.8 | 10.4 | 124 |
| 16 | 195.2 / 209.1 | 23.2 | 63.1 | 488 |
| 24 | 592.7 / 610.0 | 94.9 | 183.6 | 1092 |

Full spec grid 24 × 160 × 80 × 40, float64, 1 thread, state forced to the given rank with ε = 0 (worst case at that rank). VM was idle at the start (load average 0.6); single-thread matmul 71 GFLOP/s. Dense 3-D fallback (2 k cells instead of none, 1024000 cells, 7.8 MiB float64): predict 85 ms, update 6.3 ms.

## 5. Honest conclusions

1. **The TT filter works, but in this scenario it is not better than the EKF.** With a thermal closure about every 14 s the posterior is almost always unimodal, and the EKF has the lowest median final error (≈ 1.0 m against 1.6–2.9 m for TT) and a lower p90 in 5 of 7 scenarios. TT has equal or fewer runs beyond 30 m in 6 of 7 scenarios (not at k 0.5 %: 4 % against 2 %) and a much lower p90 without false closures (4.2 m against 17.8 m), but the differences of one or two runs out of 50 are within noise. The grid step of 5 m sets a resolution floor that is above the thermal σ (0.3–1.2 m).
2. **TT is the best calibrated filter.** Its 95 % HPD coverage is 91.6–95.5 %, inside the spec band 93–97 % in 5 of 7 scenarios (91.6 % with the 300 s outage, 91.7 % at k 3 %). Its NEES is *below* ideal (position 1.2–1.7 against 2; δψ 0.6–0.8 against 1): it is conservative, because upwind numerical diffusion and cell averaging add spread. The EKF is close to consistent (position NEES 2.1–2.4, 4.9 at k 3 %). The PF is over-confident (position NEES 3.5–11) and diverges in 6–18 % of runs.
3. **The PF is the weakest baseline here.** Sharp thermal likelihoods (σ 0.3–1.2 m) against a 10 m prior collapse the particle cloud, and early false closures then pull it out of the thermal footprint for good. 5000 particles help (16 % → 10 % of diverged runs) but do not fix it.
4. **False closures at 10 % are not the main risk** for TT and EKF (no TT run with a false lock in the default scenario, 2 % in two variants; after a used false closure the error is back within 1.5× or +5 m of its previous value at once in ≥ 99 % of cases). **The dominant failure is losing the thermal footprint**: in the 300 s outage case 34–48 % of runs end beyond 30 m for every filter. The magnetic profile only bounds s, so nothing pulls c back. This matches the physics note: the allowed outage is about τ_max = 54 m / (20 m/s · 1.4°) ≈ 110 s.
5. **A quantum-class north-seeker fixes that failure in simulation.** With heading 0.15° (between 0.120° and 0.185°) the same 300 s outage gives 0 % (TT), 2 % (EKF) and 6 % (PF) of diverged runs and a p90 of 2.5–3.8 m instead of 297–425 m. This is the strongest result of the branch, and it is a sensor result, not a filter result.
6. **Ranks.** Real runs stay at rank ≤ 12 (r_max 16/24 never binds), and rank 8 gives the same accuracy as 16. Rank 4 makes negative lobes of up to 40 % of the mass in a marginal (TT cannot clip), so r = 4 is not safe even when its error looks fine.
7. **Raspberry Pi budget: not measured, and probably not met by this implementation.** The Monte Carlo timings (predict ≈ 2 ms, update ≈ 0.8 ms, taken on a loaded VM at real ranks 5–11) and the forced-rank benchmark above are x86. The physics notes assume Pi 4 ≈ 1 and Pi 5 ≈ 3 GFLOP/s sustained, against 71 GFLOP/s measured here, i.e. a naive slowdown of ~24× (Pi 5) to ~71× (Pi 4). That is an **assumption**, not a measurement; applied to a predict of ≈ 2 ms it gives ≈ 47–142 ms, so the 20 ms target at 10 Hz is not safely met by float64 numpy, and at forced rank 16 (195 ms on x86) it is clearly missed. The update target (100 ms) is plausible at real ranks. Memory is far below 50 MB at every rank (0.5 MB at rank 16). Run `scripts/bench_tt_step.py` on the board before any claim; float32 and fewer, larger operations would be the first optimisations.
8. **Where TT should pay off** (not shown here): long periods with only magnetic, multimodal closures and a posterior wider than one Gaussian, e.g. re-joining a route with hundreds of metres of along-track uncertainty. The present scenario does not exercise that, so this is a hypothesis, not a result.

## 6. Limitations

- Abstract closures: the teach pass is not rendered; thermal and magnetic closures are generated from the true relative error with the stated σ, dropout and false-closure model. The GLS-χ²/(n − 1) < 1.11 gate is assumed to be inside the magnetic matcher, which is not implemented. There are no neighbouring flown lines, so the magnetic-only rule of the spec is satisfied trivially.
- Reduced state: no Kalman part (velocity, baro, roll/pitch, IMU biases, magnetometer offset), no Schuler oscillation and no tilt (velocity comes from flow/lidar odometry, not free-inertial integration), no wind. A single relative-heading Gauss–Markov process is used, because the spatial part cancels between passes; `heading_spatial_residual_deg` exists for a mismatch test but was not run.
- **Return leg not modelled.** The math notes' new result (on a 36 km out-and-back the place-bound error is 382 m at the turn and 46 m at home) needs a reverse-direction repeat with place-bound errors that change sign; this relative-error model has no such terms yet, so the effect is not reproduced here.
- The grid filters use upwind advection (monotone, conservative, extra numerical diffusion). Lax–Wendroff is available (`scheme = "lw"`) but goes negative on sub-cell peaks. Strang splitting is used; the cross term of the 2-D advection is dropped.
- When the window shifts, the new edge is filled with zeros rather than a small background, and the grid is never coarsened; edge losses were < 1e-12 in all runs.
- Timings are float64 numpy on a shared, heavily loaded x86 VM. The spec targets float32 on a Pi.
- The PF is a bootstrap/regularised PF; a better proposal (e.g. likelihood-guided) would probably do better.

## 7. Reproduce

```bash
quanav teach-repeat --scenario examples/teach_repeat_drone_A.toml --out results/tt
OMP_NUM_THREADS=1 python scripts/bench_tt_step.py > results/tt/bench.json
pytest tests/test_tt.py
```
