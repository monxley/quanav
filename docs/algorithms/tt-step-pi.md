# One step of the TT/MPS grid filter on a Raspberry Pi (Quanav, onboard)

Quanav algorithms notes. Date: 08.12.2026 (Yekaterinburg time, UTC+5). Status: v0.2 (Sec. 9 adds the 4D state after a physics review; Sec. 0–8 were written in v0.1 for 2D/3D and remain valid as the basis).
Related files: `likelihood-rm3100.md` (likelihood function), prototype `tt_step_proto.py` + `tt_step_proto_results.json`.

## 0. Idea and honest scope

The position posterior on a grid is stored not densely but in tensor-train format (TT, also called MPS) [Oseledets 2011]:
\[
P(i_1,\dots,i_d) \approx G_1[i_1]\,G_2[i_2]\cdots G_d[i_d],\qquad G_k[i_k]\in\mathbb R^{\chi_{k-1}\times\chi_k},\ \chi_0=\chi_d=1 .
\]
For \(d=2\) (only \(x,y\)) TT is simply a rank-\(\chi\) matrix: \(P\approx AB^\top\). For \(d=3\) (\(\psi,x,y\)) — three cores.
It is “quantum-inspired” only in the sense of MPS mathematics (from many-body physics); there is no quantum speed-up and none is claimed.

**What the prototype showed (Sec. 6):** for pure 2D the dense point-mass filter (PMF) on \(256^2\)–\(512^2\) is already cheap, and the low-rank version wins in time
only for \(n\gtrsim 512\) and needs a careful cross; when the cross fails it loses a mode. The TT gain is expected where the dense grid explodes:
\(d\ge3\) (heading, velocity error, map offset) — exactly the thesis of Matoušek et al. [arXiv:2601.07728] and Zhao & Cui [JMLR 2024].
Recommendation: **2D — dense PMF as the basic onboard filter; TT — for 3D+ states**, compared on the same data.

## 1. State and splitting (Rao–Blackwell)

\[
\mathbf x = (\underbrace{x,y[,\psi]}_{\mathbf x_n:\ \text{grid/TT}},\ \underbrace{\boldsymbol\ell}_{\text{KF}}),\qquad
\boldsymbol\ell=(\delta\mathbf v,\mathbf b_a,\mathbf b_g,\delta T_v,\beta,\delta\mathbf b,\dots)
\]
Strictly, RBPF/MPF (Schön–Gustafsson–Nordlund 2005; Canciani 2016) keeps its own KF for each particle. On a grid of \(10^4\)–\(10^6\) cells this is impossible, hence two approximations:

- **RB-A (shared KF).** One KF for \(\boldsymbol\ell\); at the update it is linearised at the posterior mean \(\bar{\mathbf x}_n\); the grid likelihood uses \(\hat{\boldsymbol\ell}\) and
  an inflated variance \(s^2=\sigma_z^2+H_\ell P_\ell H_\ell^\top\) (see `likelihood-rm3100.md`, Sec. 1.4). Cheap, but biased under multimodality.
- **RB-B (one KF per mode).** The mode detector (Sec. 3.6) gives \(m\le m_{\max}\) clusters; each gets its own KF (Gaussian sum over \(\boldsymbol\ell\)).
  This is the analogue of the Canciani MPF, where “particle” = mode. Recommended by default, \(m_{\max}\) — a parameter (4–8, to be tuned).

Link to the INS: \(\delta\mathbf v\) and the IMU biases are integrated in the KF; the grid prediction uses the **nominal** INS displacement \(\Delta\mathbf p^{\mathrm{INS}}\) and its covariance \(Q_p\).

## 2. Motion model

\[
\mathbf p_{k+1} = \mathbf p_k + \underbrace{R(\psi_k)\,\Delta\mathbf p^{b}_k}_{\text{INS}} + \mathbf w_k,\quad \mathbf w_k\sim\mathcal N(0,Q_p);\qquad \psi_{k+1}=\psi_k+\Delta\psi_k+w_\psi .
\]
In 2D (heading in the KF/AHRS) the transition is a **shift + Gaussian blur**, i.e. a convolution with a separable kernel if \(Q_p\) is diagonal in the grid axes
(otherwise rotate the grid axes to the principal axes of \(Q_p\), or use a sum of two rank-1 kernels).
In 3D \((\psi,x,y)\) the shift depends on \(\psi\) — each slice \(\psi_j\) has its own shift \(\mathbf s_j=R(\psi_j)\Delta\mathbf p^b\). Order of the TT cores: \(\psi\to x\to y\),
then slice \(j\) is a matrix of rank \(\le\chi\): \(P(\psi_j,\cdot,\cdot)=A_j B^\top_{(j)}\).
An alternative is the Lagrangian approach (the grid moves with the dynamics) [arXiv:2601.07728]; it avoids shift interpolation for invertible linear dynamics.

## 3. Pseudocode of one step

Notation: grid window \(n_x\times n_y\) (\(\times n_\psi\)), rank \(\chi\) (max \(\chi_{\max}\)), kernel width \(w\approx 2\lceil3\sigma/h_g\rceil+1\).
TT is stored as a list of float32 cores; the scale is a separate float64 \(\log Z\).

```text
STATE: tt = [G_psi (1×nψ×χ1), G_x (χ1×nx×χ2), G_y (χ2×ny×1)], logZ, window_origin, kf_modes[]
       (2D variant: A (nx×χ), B (ny×χ))

STEP(tt, imu_window, z_mag, map_tile):

 # 3.1 INS mechanisation (outside TT)
 Δp_b, Δψ, Q_p, Q_ψ  ← integrate_imu(imu_window, kf_modes)        # O(IMU rate)

 # 3.2 PREDICT: shift + separable Gaussian convolution, cores separately
 for j in 0..nψ-1:                           # 3D only
     s_j ← R(ψ_j) · Δp_b / h_g               # shift in cells, fractional
     # the x kernel depends on j: for 3D the x core is stored “per slice”, i.e. G_x[:, :, :] is multiplied
     # by the 1D operator K_x(s_j) along the i_x axis inside the block corresponding to slice j:
     #   this is correct if G_psi is a diagonal selector (χ1 = nψ) — see Note A
 G_x ← apply_1d(G_x, axis=i_x, K = shift_frac(s_x) ⊛ gauss(σ_x))   # O(χ1 χ2 nx w)
 G_y ← apply_1d(G_y, axis=i_y, K = shift_frac(s_y) ⊛ gauss(σ_y))   # O(χ2 ny w)
 G_psi ← apply_1d(G_psi, axis=i_ψ, K = shift(Δψ) ⊛ gauss(σ_ψ), periodic)  # O(χ1 nψ w_ψ)
 # fractional shift: linear interpolation or 1D Fourier shift (shift theorem); precompute the combined kernels

 # 3.3 UPDATE: multiply by the likelihood ℓ(i)=p(z|cell i) and compress
 r0  ← min_i r(i)    # for the log-shift; for a scalar: the map value closest to z, O(log M) on the sorted map
 option CROSS (default for n≥512 or d≥3):
     f(i) := TT_eval(tt, i) · exp(-½ (r(i)² - r0))       # O(dχ²) per element
     tt' ← TT_cross(f, ranks≤χmax, tol=ε, init=tt)         # DMRG/ALS-cross: O(d n χ³) evaluations/operations per sweep
 option WINDOW-SVD (robust, for 2D up to ~256²):
     P_w ← dense(tt) ⊙ ℓ  on a window W around the current mass    # O(|W| χ)
     tt' ← TT_SVD(P_w, χmax, ε)                             # 2D: truncated SVD; O(|W| χ) randomised
 option HADAMARD (if ℓ itself is low-rank, ℓ≈TT of rank ρ):
     tt' ← round(tt ⊙ ℓ_TT)          # ranks χρ → QR+SVD rounding: O(d n (χρ)³)

 # 3.4 ROUNDING (TT-SVD, Oseledets 2011): right-to-left QR, left-to-right truncated SVD
 tt, σ_tail ← tt_round(tt', χmax, ε)             # O(d n χ³)

 # 3.5 Normalisation and moments (all are contractions of cores with vectors)
 Z     ← contract(tt, 1, 1, 1);  tt.G_x /= Z; logZ += log Z      # O(d n χ²)
 E[x]  ← contract(tt, 1, x_grid, 1) ; E[x²], E[xy], ... similarly   # O(d n χ²) each
 neg   ← mass of negative entries (estimated on a subsample)   # TT does not guarantee P≥0
 if neg > η: switch to square-root TT (P = Q², store Q) or clip + renorm     # see Note B

 # 3.6 Multimodality detector
 coarse ← dense(tt) on a grid downsampled /8 along the axes   # O((n/8)² χ)
 peaks  ← local maxima(coarse) with NMS, peak mass ≥ μ
 H      ← entropy of the marginals p(x), p(y)                    # O(nχ)
 multimodal ← |peaks| > 1  or  det(Cov) ≫ det(Cov_main_peak)
 kf_modes ← assign/split/merge KF over the peaks (RB-B)

 # 3.7 Adaptive χ
 if multimodal or σ_tail/‖P‖ > ε_hi:  χmax ← min(2χmax, χ_cap)
 elif σ_tail/‖P‖ < ε_lo for N steps: χmax ← max(χmax/2, χ_min)

 # 3.8 Sliding map window
 if the centre of mass is closer than d_edge to the window edge  or  edge mass > ζ:
     shift the window by an integer number of cells: cut rows of the cores G_x/G_y on one side,
     append on the other (value = a small background ε_bg so that the new area is not zeroed);
     load the map tile (mmap, float32/int16)
 if the posterior is too wide for the window: coarse-to-fine (double h_g)

 # 3.9 KF update of the linear states for each mode (RB-B)
 for mode in kf_modes:  KF.update(mode, z, H_ℓ(mode.mean), s²)

 return tt, mean, Cov, multimodal, χmax
```

**Note A (3D and core order).** A shift along \(x,y\) that depends on \(\psi\) raises the rank in general. The simplest correct scheme: \(\chi_1=n_\psi\),
\(G_\psi\) — an identity selector, i.e. TT = a set of \(n_\psi\) matrices of rank \(\chi\); prediction for each slice separately (\(O(n_\psi(n_x+n_y)\chi w)\)),
while blurring along \(\psi\) mixes neighbouring slices (sum → rounding). For large \(n_\psi\) — compress \(G_\psi\) with ordinary TT rounding.
**Note B (positivity).** TT truncation can produce negative values. Options: clip+renorm for the moments; store a “square root” \(Q\), \(P=Q^2\)
(the squared-TT idea, Cui & Dolgov 2022, mentioned in Zhao & Cui 2024) — cost: the rank of \(P\) up to \(\chi^2\) in contractions.

## 4. Complexity (symbolic)

\(n=\max(n_x,n_y)\), \(d\) — number of grid dimensions, \(w\) — kernel width, \(c_\ell\) — cost of one \(\ell(i)\) (for a scalar — map interpolation, \(O(1)\); a window of \(L\) — \(O(L)\)).

| Operation | Time | Memory |
|---|---|---|
| storing TT | — | \(O(d\,n\,\chi^2)\) (2D: \(2n\chi\)) |
| predict (1D convolutions along the cores) | \(O(d\,n\,\chi^2 w)\) (2D: \(O(n\chi w)\)) | in place |
| update CROSS (one ALS/DMRG sweep) | \(O(d\,n\,\chi^2(\chi + c_\ell))\) evaluations | \(O(dn\chi^2)\) |
| update WINDOW-SVD (2D) | \(O(\lvert W\rvert\chi)\) + randomised SVD \(O(\lvert W\rvert\chi)\) | \(O(\lvert W\rvert)\) |
| rounding | \(O(d\,n\,\chi^3)\) | \(O(dn\chi^2)\) |
| moments, normalisation | \(O(d\,n\,\chi^2)\) | — |
| mode detector | \(O((n/8)^d\chi)\) or via marginals \(O(dn\chi^2)\) | \(O((n/8)^d)\) |
| **dense PMF (baseline)** | \(O(n^d (w + c_\ell))\) | \(O(n^d)\) |

Break-even point TT vs dense: \(n^d \gtrsim d\,n\,\chi^2(\chi+c_\ell)\). For \(d=2\): \(n\gtrsim 2\chi^2(\chi+c_\ell)\) in the worst case of a full sweep; 2D ACA-cross is cheaper (\(O(n\chi^2)\)), and in practice the boundary is at hundreds of cells per axis; the prototype showed a gain at \(n=512\), not at 256 (constants!).
For \(d=3\) with \(n_\psi=36\), \(n=256\): dense \(36\cdot256^2\approx2.4\cdot10^6\) cells per step against \(O(10^5)\)–\(O(10^6)\) TT operations at \(\chi\le16\) — a gain is likely, **not measured**.

## 5. Order of magnitude for Pi 4/5

**Not measured on a Pi.** Below there is only an x86 measurement (Sec. 6). No rescaling to Cortex-A72 (Pi 4) / A76 (Pi 5) is made without a measurement;
expect the Pi to be several times slower than this VM, and **always** run `tt_step_proto.py` on the target board (the script prints JSON).
The step budget is set by the magnetometer rate (RM3100 at cycle count 200 — up to 440 Hz per axis, but for navigation a few to tens of Hz after averaging is enough;
choose the filter update rate from the vehicle speed and the map grid step).

## 6. Minimal prototype: what was actually measured

Script `tt_step_proto.py` (numpy). Environment: **x86_64 VM, Intel Xeon (8 vCPU), Python 3.13.5, numpy 2.5.5, `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`**.
This is **not** a Raspberry Pi. Synthetic data (sum of 40 Gaussian blobs, arbitrary units, \(\sigma_z=0.05\)), 2D, 60 steps, scalar, no Rao–Blackwell,
integer shift + Gaussian blur (σ=0.6 cells). Modes: `cross` — ACA (partial pivoting) directly on the posterior \(f=(AB^\top)\odot\ell\), then QR+SVD rounding;
`svd` — dense multiplication by \(\ell\) and a full truncated SVD (accuracy reference for low-rank). Time — median over steps. L1 — \(\|P_{\mathrm{lr}}-P_{\mathrm{dense}}\|_1\) (2 = disjoint supports).

| mode | n | χ | dtype | dense PMF, ms | low-rank, ms | L1(low-rank, dense), median | dense error, cells | low-rank error, cells |
|---|---|---|---|---|---|---|---|---|
| cross | 128 | 8 | float64 | 0.47 | 0.75 | 2.000 | 3.2 | 33.3 |
| cross | 128 | 8 | float32 | 0.37 | 0.72 | 2.000 | 3.2 | 33.3 |
| svd | 128 | 8 | float64 | 0.47 | 2.28 | 0.097 | 3.2 | 3.4 |
| svd | 128 | 8 | float32 | 0.38 | 1.68 | 0.097 | 3.2 | 3.4 |
| cross | 128 | 16 | float64 | 0.46 | 1.16 | 1.794 | 3.2 | 18.2 |
| cross | 128 | 16 | float32 | 0.42 | 0.98 | 1.796 | 3.2 | 18.8 |
| svd | 128 | 16 | float64 | 0.51 | 2.41 | 0.048 | 3.2 | 3.5 |
| svd | 128 | 16 | float32 | 0.38 | 1.87 | 0.048 | 3.2 | 3.5 |
| cross | 128 | 32 | float64 | 0.43 | 0.62 | 2.000 | 3.2 | 57.9 |
| cross | 128 | 32 | float32 | 0.36 | 0.64 | nan | 3.2 | nan |
| svd | 128 | 32 | float64 | 0.45 | 2.21 | 0.028 | 3.2 | 3.7 |
| svd | 128 | 32 | float32 | 0.36 | 1.81 | 0.028 | 3.2 | 3.7 |
| cross | 256 | 8 | float64 | 4.01 | 1.01 | 0.017 | 7.5 | 7.5 |
| cross | 256 | 8 | float32 | 1.30 | 0.99 | 0.017 | 7.5 | 7.5 |
| svd | 256 | 8 | float64 | 1.32 | 7.39 | 0.008 | 7.5 | 7.5 |
| svd | 256 | 8 | float32 | 1.31 | 7.48 | 0.008 | 7.5 | 7.5 |
| cross | 256 | 16 | float64 | 1.23 | 1.64 | 0.010 | 7.5 | 7.4 |
| cross | 256 | 16 | float32 | 1.28 | 1.93 | 0.010 | 7.5 | 7.4 |
| svd | 256 | 16 | float64 | 1.41 | 7.80 | 0.002 | 7.5 | 7.5 |
| svd | 256 | 16 | float32 | 1.31 | 7.85 | 0.002 | 7.5 | 7.5 |
| cross | 256 | 32 | float64 | 1.26 | 3.15 | 0.000 | 7.5 | 7.5 |
| cross | 256 | 32 | float32 | 1.35 | 3.86 | 0.000 | 7.5 | 7.5 |
| svd | 256 | 32 | float64 | 1.34 | 7.55 | 0.000 | 7.5 | 7.5 |
| svd | 256 | 32 | float32 | 1.31 | 8.07 | 0.000 | 7.5 | 7.5 |
| cross | 512 | 8 | float64 | 17.45 | 1.55 | 0.011 | 21.0 | 20.9 |
| cross | 512 | 8 | float32 | 5.87 | 1.49 | 0.011 | 21.0 | 20.9 |
| svd | 512 | 8 | float64 | 6.77 | 45.37 | 0.011 | 21.0 | 20.9 |
| svd | 512 | 8 | float32 | 6.17 | 52.62 | 0.011 | 21.0 | 20.9 |
| cross | 512 | 16 | float64 | 6.34 | 2.92 | 0.000 | 21.0 | 21.0 |
| cross | 512 | 16 | float32 | 5.86 | 3.69 | 0.000 | 21.0 | 21.0 |
| svd | 512 | 16 | float64 | 6.90 | 47.05 | 0.000 | 21.0 | 21.0 |
| svd | 512 | 16 | float32 | 6.08 | 54.65 | 0.000 | 21.0 | 21.0 |
| cross | 512 | 32 | float64 | 6.15 | 3.18 | 0.000 | 21.0 | 21.0 |
| cross | 512 | 32 | float32 | 5.59 | 6.40 | 0.000 | 21.0 | 21.0 |
| svd | 512 | 32 | float64 | 6.88 | 46.78 | 0.000 | 21.0 | 21.0 |
| svd | 512 | 32 | float32 | 6.01 | 56.58 | 0.000 | 21.0 | 21.0 |

**How to read.**
1. `cross` at \(n=128\) **failed** (L1 ≈ 2, error 18–58 cells; at \(\chi=32\), float32 — NaN): ACA with partial pivoting starts from one row and does not find the second mode.
   At \(n=256, 512\) on these maps `cross` matched the dense filter (median L1 ≤ 0.017, same error) and at \(n=512\) was faster (1.5–3.7 ms against ~6 ms float32).
   Conclusion: the cross needs safeguards — several starting rows (from the peaks of the mode detector), rook/full pivoting on a subsample, a mass check (compare the cross \(Z\) with \(Z\) on a coarse grid), fallback to WINDOW-SVD.
2. `svd` is reliable (L1 0.03–0.1 at \(n=128\), ≈0 at larger sizes) but more expensive than the dense PMF — in 2D it makes no sense, only as a reference.
3. Dense PMF float32 on \(512^2\) — ~6 ms/step on this VM: for 2D **the dense grid is a fair and strong baseline**.
4. float32 vs float64: accuracy is the same (except the NaN case of the failed cross). Timing scatter is large (VM, noisy measurements): dense float32 ranges from “the same” (256², χ=16) to ~3× faster (512², first run). Conclusions need a measurement on a Pi with repetitions.
5. The error of both filters is a property of the synthetic map and of one scalar per step, not of the method; it has no relation to real navigation accuracy.

Raw results: `tt_step_proto_results.json`.

## 7. Implementation recommendations

- **Numerics:** log domain for \(\ell\), shift by \(r_0\) (in the first prototype, without it there was a loss of significance → SVD did not converge); keep the TT scale as a separate \(\log Z\) in float64; cores — float32.
- **numpy (prototype/reference):** `np.roll` + 1D convolution along an axis; `np.linalg.qr/svd` on small matrices; on a Pi install numpy with OpenBLAS (aarch64, NEON BLAS kernels).
  Limit BLAS threads explicitly (on a Pi the 4 cores are shared with the INS and I/O).
- **Rust (onboard):** `ndarray` for the cores, linear algebra — `faer` or `nalgebra` (small QR/SVD \(\le 64\times64\)); SIMD — through auto-vectorisation with `-C target-cpu=cortex-a72|cortex-a76`
  or the `pulp`/`std::simd` crates; check NEON support of specific crates on the board. 1D convolutions along the factors are the hot loop: write them by hand, float32, aligned buffers.
- **Map:** float32 tiles or int16 with a scale, mmap; precompute \(\partial_{xx},\partial_{yy}\) for \(\sigma_{\mathrm{int}}\); a sorted copy of the tile values for \(r_0\).
- **Determinism:** fixed order of reductions (otherwise a bit-exact comparison x86/ARM will not agree).
- **Tests:** (1) TT with \(\chi\to\) full rank = dense PMF to 1e-6; (2) mass conservation; (3) the same measurement log → identical moments numpy vs Rust.
- **Comparison (necessarily on the same data):** dense PMF, RBPF/MPF (MagNav.jl `:mpf`), EKF (MagNav.jl `:ekf`), TERCOM window; metrics — DRMS, fraction of lost lock (error > threshold), ms/step on the Pi, peak RAM.

## 8. References
- Oseledets, “Tensor-Train Decomposition”, SIAM J. Sci. Comput. 33(5):2295–2317, 2011, doi:10.1137/090752286.
- Zhao, Cui, “Tensor-train methods for sequential state and parameter learning in state-space models”, JMLR 25(244):1–51, 2024 — https://jmlr.org/papers/v25/23-0743.html , arXiv:2301.09891. (The authors are Yiran Zhao and Tiangang Cui; in earlier notes the paper was referred to as “Cui et al.”.)
- Matoušek, Krejčí, Duník, Zanetti, “Tensor Decompositions for Online Grid-Based Terrain-Aided Navigation”, arXiv:2601.07728 (preprint, under review at FUSION 2026), code: https://github.com/pesslovany/Matlab-LagrangianPMF . CPD format, Lagrangian time update, TAN.
- Canciani, AFIT PhD 2016, https://scholar.afit.edu/etd/251/ (MPF for MagNav).
- MagNav.jl, https://mit-ai-accelerator.github.io/MagNav.jl/stable/nav/ (EKF/MPF, CRLB).
- Schön, Gustafsson, Nordlund, “Marginalized particle filters for mixed linear/nonlinear state-space models”, IEEE TSP 53(7), 2005 (RB/MPF theory).

## 9. Alignment with the physics review (v0.2): 4D state (δN, δE, δψ, offset)

Labels: **calculation** — a derived value, **assumption**, **not measured**. This is variant 1 of `FINAL-variants.md`.

1. **State.** Grid in the INS-error space: \((\delta N,\delta E,\delta\psi,m_{\mathrm{off}})=200\times200\times36\times20\) (heading step 1° over ±18° and 20 offset levels — a design choice, **assumption**). This is \(2.88\cdot10^7\) cells: float32 = 110 MiB (calculation; check: \(2.88\cdot10^7\cdot4/2^{20}=109.9\)). TT of rank 16 — \(1\cdot200\cdot16+16\cdot200\cdot16+16\cdot36\cdot16+16\cdot20\cdot1=63\,936\) numbers ≈ 250 KB; rank 32 — 248 704 numbers ≈ 0.97 MiB (checked independently). Velocity and accelerometer biases — a shared KF (Sec. 1, RB-A/RB-B).
2. **Prediction — not a heat kernel.** The kernel is a Gaussian with the covariance of the INS error model (Pinson/Gauss–Markov): the position variance is \(\propto t^3\) (VRW) and \(\propto t^4\) (bias), anisotropic along/across the track. Along the \(m_{\mathrm{off}}\) axis the prediction is a one-dimensional convolution with \(\sigma=q_{\mathrm{off}}\sqrt{\Delta t}\), \(q_{\mathrm{off}}=0.2\) (quiet day) and \(1.0\) nT/√s (storm) (`likelihood-rm3100.md`, 1.3a). It is advantageous to run the grid in the along-track/cross-track frame, so that the modes are closer to separable.
3. **Likelihood.** Student-t (\(\nu\approx4\), **assumption**) with a correlated 95 nT map error; the correlation is accounted for by the offset axis and (for a window \(W>1\)) by the covariance \(\Sigma\) from `likelihood-rm3100.md`, 1.4a. In TT the likelihood is not separable, so the update goes through TT-cross (Sec. 3); the cost of one cross pass is estimated at \(d\,n\,r^3=4\cdot200\cdot16^3\approx3.3\cdot10^6\) operations (order of magnitude, **not benchmarked**) against \(2.9\cdot10^7\) cells of the full grid.
4. **Rank and multimodality.** On real EMAG2 at \(\sigma=95\)–100 nT the posterior is multimodal in 85–95 % of cases for a 20 km profile and in 33–45 % for 50 km; at 5 km — 95–100 % (calculation; the test is optimistic: the map is taken as truth, heading known). Hence the rank \(\chi\ge\) number of modes: take 16–32 and monitor the truncation error. Our prototype (Sec. 6, 2D, synthetic) showed that ACA-cross at \(n=128\) can lose a mode: **multistart and a fallback to SVD / dense 3D PMF are needed** if the truncation residual is large.
5. **What is not done.** There is no 4D prototype: Sec. 6 covers only 2D on synthetic data, x86, **not** a Raspberry Pi. Measurements on a Pi and on real EMAG2 windows are among the first experiments in `FINAL-variants.md`.
