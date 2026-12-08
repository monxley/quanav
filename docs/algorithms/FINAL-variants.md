# Quanav: final algorithm variants, v1.0

Date: 08.12.2026 (Yekaterinburg time, UTC+5). Status: working summary of the Quanav algorithms notes, 08.12.2026.
The list of three variants and the ground-side module was agreed as a joint result of the mathematics and physics reviews of the project.

Labels: **calculation** — a derived value; **assumption** — not confirmed by a source; **bench** — to be measured; **not measured** — an estimate without a measurement. Sources [S#] with URLs — at the end of this file and in `likelihood-rm3100.md`.

## 0. Starting point

- Scope: onboard — classical code on a Raspberry Pi without internet (only the TT/MPS mathematics remains “quantum-inspired”); on the ground — the research module `quanav.quantum` (Qiskit, Aer or free IBM). Quantum sensors are an accuracy reference, not an onboard part.
- On cheap hardware the dominant errors are not the sensor noise (≈1.2 nT at 1 Hz [S5], calculation) but the **EMAG2v3 map error of 95 nT** over Russia [S17] (correlated, \(\ell\approx10\)–20 km — assumption) and the **airframe field** of 0.3–2 µT with the sensor at 2–8 cm [S32]. With the sensor next to the electronics (budget scenarios III–IV, Sec. 1.6 of `likelihood-rm3100.md`, σ ≈ 315–320 nT) fixing to EMAG2 **does not work**; a mast (dipole estimate ×0.019, calculation under a dipole assumption) and online compensation are needed.
- The observation is the **scalar** \(z=|\hat{\mathbf B}|-F_{\mathrm{IGRF}}\) (the vector is needed for calibration; an orientation better than 0.1° would be required for vector-based fixing). A single measurement marks 41 % of the window cells (calculation); only a profile gives a fix.
- The posterior is **almost always multi-peaked**: a 5 km profile — no fix (95–100 % multimodal); 20 km — 85–95 % at σ = 95–100 nT; 50 km — 33–45 % (calculation; the test is optimistic: the map is taken as truth, heading known). One Gaussian EKF is not enough.
- Measurement model and budget: `likelihood-rm3100.md` (covariance \(\Sigma=\sigma_w^2I+\sigma_{\mathrm{map}}^2R(d;\ell)+\sigma_{\mathrm{off}}^2\mathbf 1\mathbf 1^\top\), offset — random walk 0.2 / 1.0 nT/√s, Student-t with \(\nu\approx4\) as an assumption, Kp/Dst gate).
- Results achieved in the literature — only with good maps and/or quantum (OPM) magnetometers: 13 m DRMS over one hour at 1000 ft, “best case” [S26]; F-16 with online calibration 59 m against 111 m [S27]; UAV 21.9/25.1/72.0 m at 70/260/450 m (ISA 2025, magnetometer not disclosed in the abstract) [S58]. No published results for an RM3100 on a small UAV with EMAG2 were found; these figures cannot be expected from our system.

---

## Variant 1. TT grid filter over (N, E, δψ, offset) + KF (main)

Baselines for comparison: RBPF/MPF MagNav.jl [S29], full dense PMF (2D, 3D, 4D) [S40], the current Quanav EKF.

| | |
|---|---|
| **Inputs** | MEMS IMU (ICM-42688-P or BMI088: ARW 0.168 / 0.84 °/√h and VRW from the datasheets [calculation]; bias instability is not in the datasheets, to be measured), RM3100 on a mast (scalar \(|\mathbf B|\), 1 Hz after averaging), barometer, compass (1–2° [S7]), map EMAG2v3 UpCont + Error [S17], IGRF-14 (\(F=57\,042\) nT for Yekaterinburg on 08.12.2026, [S68], calculation), motor currents/throttle for compensation |
| **State** | Grid in the INS-error space: \((\delta N,\delta E,\delta\psi,m_{\mathrm{off}})=200\times200\times36\times20\) (steps and ranges — assumption). Shared KF: velocity, accelerometer/gyro biases, calibration (3 hard + 6 soft + \(3n_{\mathrm{ch}}\) for currents/throttle, bench hypothesis; the coefficients are observable only during manoeuvres, on straight legs the covariance is frozen) |
| **Prediction / update** | Convolution along the axes with a Gaussian from the INS covariance (variance \(\propto t^3\), \(t^4\); not a heat kernel); offset — convolution with \(q_{\mathrm{off}}\sqrt{\Delta t}\). Update: Student-t likelihood with a correlated map error (through the offset axis and the window covariance), TT-cross + rounding |
| **Complexity** | Dense 4D: \(2.88\cdot10^7\) cells per update, 110 MiB float32. TT of rank 16: 250 KB, rank 32: 0.97 MiB (calculation, checked independently). One TT-cross pass \(\approx d\,n\,r^3=4\cdot200\cdot16^3\approx3.3\cdot10^6\) operations (order of magnitude, **not measured**) |
| **Expectations on the Pi** | **Not measured.** Only 2D on synthetic data, x86 VM (not a Pi): dense PMF float32 on \(512^2\) ≈ 6 ms/step; TT-cross at \(n=512\) 1.5–3.7 ms, at \(n=128\) the cross lost a mode (`tt-step-pi.md`, Sec. 6). For 2D the dense grid is a fair strong baseline; TT makes sense from 3D–4D. A dense 4D grid (110 MiB) may still fit in the Pi memory, so the expected TT gain is in update time, not in memory; this is a hypothesis |
| **What to measure on a bench** | (1) RM3100 noise and Allan deviation, temperature drift (not found in open data; `quanav log-summary --fit` estimates white-noise densities from a static log, Allan deviation will need a separate script); (2) motor interference in nT/A, linearity, PWM, offset 0–30 cm (the dependence for an RM3100 on a small UAV was not found in the literature); (3) residual scale \(s\) after the ellipsoid (budget \(10^{-4}\) — assumption; 1 % gives 570 nT, 0.1 % — 57 nT, 0.01 % — 6 nT); (4) \(P_\theta\) from ArduPilot/PX4 EKF logs; (5) the real \(\ell\) of the map error, if a regional survey becomes available |
| **Open risks** | The rank \(\chi\) must be at least the number of modes (16–32): growing rank eats the gain; ACA-cross loses modes (multistart and a fallback to SVD / dense PMF are needed); correlated map error with unknown \(\ell\); the short-wavelength part of the field at low altitude is not in the map (95 nT is a lower bound away from 4 km); storm (\(q_{\mathrm{off}}\sim1\) nT/√s, over 2500 s the drift is ≈ 50 nT, comparable to the map error); novelty low to moderate (TT filters [S41] and CPD for terrain-aided navigation [S42] already exist) |

## Variant 2. Viterbi / TERCOM over a profile ≥20–50 km with offset removal and Fisher-information gating

Baselines: TERCOM/ICCP, RBPF.

| | |
|---|---|
| **Inputs** | INS track over a window of \(T\) samples (displacements \(\Delta\mathbf p\), heading), the scalar series \(z_t\), the map, a precomputed Fisher-information map (on the ground) |
| **State** | (cell shift \((\delta N,\delta E)\), offset level); if needed, \(\delta\psi\) as a third discrete coordinate. The offset is marginalised analytically (generalised mean subtraction, `likelihood-rm3100.md`, 1.4a) or is a discrete coordinate; Viterbi remains exact |
| **Complexity** | \(O(T\,K\,b)\): \(T=50,K=1600,b=9\) gives \(7.2\cdot10^5\) operations per window (calculation), memory \(T\cdot K\) back-pointers |
| **Expectations on the Pi** | **Not measured**; arithmetic of order \(10^6\) operations per window, on a Pi this should not be a bottleneck, but there is no measurement. A 20–50 km window at 20 m/s (Quanav README scenario) — 1000–2500 s without a fix, so fixes are rare |
| **Rule for issuing a fix** | Only with sufficient Fisher information: CRLB along the least informed axis below a threshold **and** the ratio of the second peak to the first \(<0.1\); otherwise the filter only narrows the window. The thresholds are **not set** (to be calibrated by the false-fix rate). In a storm, disable the fix by Kp/Dst |
| **Expected fix accuracy** | Optimistic (map = truth): the median error of the MAP shift at \(L=50\) km is 0.0 km at σ = 11 nT, 0.5–1.0 km at σ = 31, 1.1–3.0 km at σ ≈ 100; at \(L=5\) km — guessing (~8–10 km) (calculation). For small UAVs, EMAG2 gives at best a coarse correction of kilometres |
| **What to measure on a bench** | The same items (1)–(5) as for variant 1, plus the shape of the map-error correlation and \(\ell\); the false-fix rate (error \(>3\sigma\)) as the main safety metric |
| **Open risks** | A profile shorter than 20 km gives no fix; there are no open regional maps, so real tests are only on EMAG2 (Urals, Moscow, Kazan, KMA); the law \(\mathrm{FIM}\propto L^3\) [S36] gives a length threshold, but the numerical threshold is chosen from data; low novelty (CRLB gating and information-based routing exist in [S36][S37][S38][S39][S64]), the value is a fair multimodal check |

## Variant 3 (optional). Joint likelihood “magnetic field + terrain” and information-based routing

| | |
|---|---|
| **Inputs** | The same + barometer (DPS310: relative accuracy ±6 Pa ≈ 0.5 m [S8], calculation), downward rangefinder (SF11/C ±0.1 m, up to 100 m [S13]; TF-Luna up to 8 m is too short), DEM Copernicus GLO-30 (30 m step, absolute vertical <4 m LE90, this is a DSM [S14]) |
| **State** | The same grid, plus the barometer bias (one state); \(h_{\mathrm{terrain}}=h_{\mathrm{baro}}-d_{\mathrm{lidar}}\) |
| **Complexity** | +1 multiplication per cell (two independent likelihoods), the information map (FIM) is computed in advance on the ground |
| **Expectations on the Pi** | **Not measured**; the addition to variant 1 or 2 is small in arithmetic |
| **What to measure on a bench** | Pressure drift (no numerical model in the datasheets), the rangefinder over vegetation and water, route selection by \(\kappa\propto(\|\nabla B\|\cdot\|\nabla\theta\|)^2\) [S36] on real terrain and EMAG2 in one window |
| **Open risks** | Works only over rugged terrain at 30–100 m altitude; over steppe and water the terrain is empty (while the magnetic field is present), so the sources complement each other; the DEM contains forest and roofs; low novelty; a proprietary project `Comrade-rn/dronemagnav` with a similar idea already exists [S65] |

## Ground-side module `quanav.quantum` (pairs A and B) for a fair comparison

The Quanav code (`src/quanav`) does **not** contain a `quantum` subpackage yet; the demo is in `grover_residual_demo.py`. Decisions:

- **A (Grover over cells)** — a ground-side benchmark, not navigation. Critique (`grover-residual-pair.md`, Sec. 0): an oracle on a single sample marks 41 % of the cells (\(M/N\ge1/4\) — no useful iteration); a mask oracle = the brute force already done; a fair oracle with map loading \(\ge12(N-1)\) CNOT per call, total \(O(N\sqrt N)\) against \(O(N)\); on ibm_fez the fidelity \(F\approx(1-2.848\cdot10^{-3})^G\) (upper bound) reaches the guessing level already at \(N\approx256\)–1024 [S56]. Metrics: \(P_{\mathrm{success}}\) against \(M/N\) on real EMAG2 windows and against the CNOT budget; Aer with the backend noise model, IBM at \(N=16\)–64.
- **B (QAOA/QUBO)** — a ground-side comparison “QAOA vs SA vs exact Viterbi” at \(T\lceil\log_2K\rceil\le28\) on Aer (28 qubits = 4 GiB, limit of a 16 GB laptop; 40 qubits = 16 TiB does not fit). The expected conclusion is that exact Viterbi is not beaten; no QAOA results for such a problem were found, numbers are not invented.
- **C (CTQW)** — optional research without onboard use (physically wrong motion model of the INS error, not optimal as a search on a 2D lattice [arXiv:2004.12686]); not included in the mandatory pairs.
- **Honest wording.** Do not claim “quantum speed-up of navigation”; Aer time is a classical simulation; report IBM results with backend, date, number of shots and mitigation. IBM free plan: up to 10 minutes of QPU per 28 days [S54].

---

## First experiments (order, without dates)

1. **Reproduce the physics tables in the Quanav simulator on real EMAG2 windows** (Urals, Moscow, Kazan, KMA): \(M/N\) of a single sample, of 20 and 50 km windows; multimodality at \(\sigma=11/31/95\) nT. First check of the correctness of \(\Sigma\) with a correlated map error: NEES and the fraction “truth inside 95 %” for the white model versus the correlated one, sweep \(\ell=10,15,20,30\) km. Success metric: the correlated model is more consistent.
2. **Variant 2 as the cheapest** (exact DP): false-fix rate (error \(>3\sigma\)) and median error against profile length 20/50 km, \(\sigma=11/95\) nT, \(q_{\mathrm{off}}=0.2/1.0\) nT/√s; tune the FIM gate thresholds. Compare with TERCOM and RBPF MagNav.jl.
3. **Variant 1 in 3D, then 4D:** dense PMF 3D \((\delta N,\delta E,\delta\psi)\) as a reference, then TT (ranks 16/32) at an equal compute budget with RBPF; metrics DRMS, NEES, 95 % coverage. Special attention to the loss of modes by the cross (multistart, fallback to SVD).
4. **Measurement on a Raspberry Pi** (4 and 5): `tt_step_proto.py` (2D) and then a 3D/4D prototype; `OMP_NUM_THREADS=1`; medians over repetitions, record temperature/throttling.
5. **RM3100 bench** (in parallel): noise and Allan deviation (static log ≥ several hours), temperature drift, nT/A and PWM lines for each motor, offset 0/10/20/30 cm, residual scale after the ellipsoid, power-on repeatability. The results will replace the 5.7 + 5.7 nT assumptions in the budget.
6. **Ground-side `quanav.quantum`:** A on Aer with the real \(M/N\), then B (QAOA/SA/Viterbi); report with explicit caveats (section above).
7. **Variant 3** — after variant 1 or 2, if flight over terrain is needed.

## General risks and limitations

- Data licence: EMAG2v3 is marked “Not to be used for navigation” (`docs/sources.md` of the repository); Quanav remains a research prototype, not a navigation product.
- There are no open regional maps for Russia (the search gave no result); all estimates are for EMAG2 at 4 km, which describes low altitude poorly (wavelengths of 0.5–2 km are absent from the map).
- Budget terms labelled “assumption” (30 cm mast, scale \(10^{-4}\), 5 nT offset after the state, \(\ell\), \(\nu\), grid) can shift the conclusion; until the bench, numbers like “σ ≈ 95.5 nT” remain an estimate of the scale, not a measurement result.
- There is no quantum advantage in navigation at the sizes of the onboard problem, neither in theory (oracle with data loading) nor on available hardware (noise); the module is needed as a fair benchmark.

## References (key ones; full list — `likelihood-rm3100.md`, Sec. 8)

- [S5] PNI RM3100 User Manual — https://www.pnisensor.com/wp-content/uploads/RM3100-RM2100-Sensor-Suite-User-Manual-V11.0.pdf
- [S7] QST QMC5883L Datasheet Rev. B — https://www.qstcorp.com/upload/pdf/202512/13-52-04%20QMC5883L%20Datasheet%20Rev.%20B.pdf
- [S8] Infineon DPS310 — https://community.infineon.com/gfawx74859/attachments/gfawx74859/KnowledgeBaseArticles/10104/3/Infineon-DPS310-DataSheet.pdf
- [S13] LightWare SF11 Manual Rev 10 — https://lightwarelidar.com/wp-content/uploads/2025/07/SF11-Laser-Altimeter-Manual-Rev-10.pdf
- [S14] Copernicus DEM Product Handbook — https://dataspace.copernicus.eu/sites/default/files/media/files/2026-10/geo1988-copernicusdem-spe-002_producthandbook_i6.1.pdf
- [S17] EMAG2v3 data + readme — https://www.ngdc.noaa.gov/geomag/data/EMAG2/EMAG2_V3_20170530/
- [S26] Canciani, Raquet (2017), Airborne Magnetic Anomaly Navigation, IEEE TAES 53(1):67–80 — https://doi.org/10.1109/TAES.2017.2649238
- [S27] Canciani (2022), F-16 online calibration, IEEE TAES — https://doi.org/10.1109/TAES.2021.3101567
- [S29] MagNav.jl — https://github.com/MIT-AI-Accelerator/MagNav.jl
- [S32] Kuevor et al. (2023), Sensors — https://pmc.ncbi.nlm.nih.gov/articles/PMC10143074/
- [S36] O'Leary et al. (2026), Cubic Cramér–Rao Path-Length Law for Scalar-Map Localisation — https://arxiv.org/abs/2611.36872 (the arXiv page and title were checked on 08.12.2026; the content was not read)
- [S37] Ramos J. H., Shin J., Volle K., Buzaud P., Brink K., Ganesh P. (2022), Information-Aware Guidance for Magnetic Anomaly based Navigation, 2022 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pp. 6347–6354 — https://doi.org/10.1109/IROS47612.2022.9981709
- [S38] Sang Y., Ji X., Wei D., You Y., Zhang W. (2025), Cramer-Rao Lower Bound for Geomagnetic Matching and Its Approximation Method, IEEE Transactions on Aerospace and Electronic Systems 61(4):8894–8906 — https://doi.org/10.1109/TAES.2025.3549718
- [S39] Tkhorenko M., Karshakov E. (2022), Estimating the Potential Accuracy of Magnetic Navigation Based on Magnetic Survey Data, 2022 29th Saint Petersburg International Conference on Integrated Navigation Systems (ICINS), pp. 1–3 — https://doi.org/10.23919/ICINS51784.2022.9815357
- [S64] Kang J., Herrera T., Mudrik L., Kragelund S., Sciacchitano A., Kaminer I. (2026), Optimal Trajectory Generation for Improved Magnetic Navigation, arXiv:2609.27553 — https://arxiv.org/abs/2609.27553
- [S40] Bergman, Ljung, Gustafsson (1999), Terrain Navigation Using Bayesian Statistics — https://doi.org/10.1109/37.768538
- [S41] Zhao, Cui, JMLR 25(244) 2024 — https://arxiv.org/abs/2301.09891
- [S42] Tensor Decompositions for Online Grid-Based Terrain-Aided Navigation — https://arxiv.org/abs/2601.07728
- [S54] IBM Quantum Platform, Plans overview — https://quantum.cloud.ibm.com/docs/en/ibm-quantum-platform/plans-overview
- [S56] IBM Quantum Computers: Evolution, Performance, and Future Directions — https://arxiv.org/abs/2410.00916
- [S58] ISA 2025, Multi-Stage Matching-Based Inertial/Geomagnetic Integrated Navigation for UAVs — https://doi.org/10.1109/ISA67150.2025.11279287
- [S65] Comrade-rn/dronemagnav — https://github.com/Comrade-rn/dronemagnav
- [S68] ppigrf 2.2.0 — https://pypi.org/project/ppigrf/
