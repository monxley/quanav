# Measurement model and likelihood of the magnetometer (RM3100 / QMC5883L) for Quanav

Quanav algorithms notes. Date: 08.12.2026 (Yekaterinburg time, UTC+5). Status: v0.2 (v0.1 had symbolic parameters).
The numbers come from a physics review and from datasheets; each has an external source [S#] / [R#] or a label: **calculation** — a value derived from a formula in a source,
**assumption** — not confirmed by a source, **bench** — to be measured on hardware. Sources [S#] are listed with URLs at the end of the file; [R#] — in Sec. 8.
What remains open is listed in Sec. 7.

---

## 0. Notation

| Symbol | Meaning |
|---|---|
| \(p=(\varphi,\lambda,h)\) | position (latitude, longitude, altitude); on the filter grid — \((x,y)\) in a local projection |
| \(t\) | measurement time |
| \(R = C^n_b \in SO(3)\) | orientation body→nav (NED) from the IMU/AHRS, estimate \(\hat R\) |
| \(\mathbf B_c(p,t)\) | main (core) field, IGRF-14 model [R6] |
| \(\Delta T_{\mathrm{map}}(p)\) | total-field anomaly (TMI) from the map (EMAG2v3 at 4 km [R7], WDMAM, regional) |
| \(\delta T_v(t)\) | temporal variations (diurnal, storms); onboard without a base station — a filter state |
| \(\mathbf m\in\mathbb R^3\) | raw RM3100 vector in sensor axes, nT |
| \(S\in\mathbb R^{3\times3}\) | scale / non-orthogonality / soft-iron matrix |
| \(\mathbf b\) | hard-iron + sensor offset |
| \(I_j\), \(u_j\) | current / PWM of motor \(j=1..N_m\) |
| \(\boldsymbol\varepsilon\) | white sensor noise, \(\Sigma_s=\mathrm{diag}(\sigma_x^2,\sigma_y^2,\sigma_z^2)\) |

---

## 1. Scalar model (total field \(|\mathbf B|\))

### 1.1 Physical model

The field at the sensor is the sum of the Earth's field and the platform field:
\[
\mathbf B_t = \mathbf B_e + \mathbf B_a,\qquad \mathbf B_e = \mathbf B_c(p,t) + \Delta\mathbf B_{\mathrm{lith}}(p) + \Delta\mathbf B_v(t).
\]
Anomaly maps give not the vector \(\Delta\mathbf B_{\mathrm{lith}}\) but the total-field anomaly
\[
\Delta T(p) = |\mathbf B_c + \Delta\mathbf B_{\mathrm{lith}}| - |\mathbf B_c| \;\approx\; \hat{\mathbf F}\cdot\Delta\mathbf B_{\mathrm{lith}},\qquad \hat{\mathbf F}=\mathbf B_c/|\mathbf B_c|,
\]
(linearisation for \(|\Delta\mathbf B_{\mathrm{lith}}|\ll|\mathbf B_c|\); the standard TMI approximation, Blakely 1995 [R13]).

Scalar measurement after platform compensation:
\[
\boxed{\,z_k = F_c(p_k,t_k) + \Delta T_{\mathrm{map}}(p_k;h_k) + \delta T_v(t_k) + \beta_k + e_{\mathrm{map}}(p_k) + e_{\mathrm{int}}(p_k) + e_{\mathrm{plat},k} + \varepsilon_k\,}
\]
where \(F_c=|\mathbf B_c|\) comes from IGRF-14; \(\beta_k\) — a slow residual shift (catch-all bias in MagNav.jl [R10]); in the filter \(\delta T_v+\beta\) is carried as one state \(m_{\mathrm{off}}\) (Sec. 1.3a);
\(e_{\mathrm{map}}\) — map error; \(e_{\mathrm{int}}\) — interpolation and altitude-continuation error; \(e_{\mathrm{plat}}\) — residual platform
interference after compensation; \(\varepsilon_k\) — sensor noise.

### 1.2 Where \(z_k\) comes from with a vector RM3100

The RM3100 is a vector sensor; there is no scalar output “out of the box”. After calibration (Sec. 3):
\[
\hat{\mathbf B}_k = S^{-1}\big(\mathbf m_k - \mathbf b - \mathbf B_{\mathrm{mot}}(I_k)\big),\qquad z_k = \|\hat{\mathbf B}_k\|.
\]
Variance of the magnitude noise (delta method, \(\hat{\mathbf u}=\hat{\mathbf B}/\|\hat{\mathbf B}\|\)):
\[
\sigma_{z,\mathrm{sens}}^2 \approx \hat{\mathbf u}^\top S^{-1}\Sigma_s S^{-\top}\hat{\mathbf u}\;\;\xrightarrow{S\approx I,\ \Sigma_s=\sigma^2 I}\;\; \sigma^2 .
\]
**Important:** calibration errors enter \(z\) multiplicatively. A relative scale error \(\epsilon_s\) gives
\(\delta z\approx \epsilon_s F\). For Yekaterinburg \(F=57\,042\) nT (IGRF-14 via ppigrf 2.2.0 [S68], 08.12.2026, calculation), hence:

| \(\epsilon_s\) | \(\delta z\approx\epsilon_sF\), nT (calculation) |
|---|---|
| 1 % | 570 |
| 0.1 % | 57 |
| 0.01 % | 6 |

The budget uses \(s=10^{-4}\) (**assumption**, achievability not confirmed by a source; no confirmation that 0.01 % is achievable was found) → 5.7 nT. For QMC5883L the orthogonality is only 90 ± 1° [S7] — without calibration up to \(F\epsilon/2\approx500\) nT at 1° and 50 nT at 0.1° (calculation).
For navigation by anomalies, with the sensor offset from the electronics, the budget is limited by the **map error (95 nT) and calibration/platform**, not by the sensor noise (≈1.2 nT).

RM3100 linearity in the datasheet: 0.5 % over ±200 µT (Sec. 6). How this non-linearity shows up in the magnitude after ellipsoidal
calibration does not follow from the datasheet; **open, to be measured on a bench** (the calibration has to take it into account).

### 1.3 Covariance of the scalar measurement

\[
\sigma_z^2 \;=\; \sigma_{z,\mathrm{sens}}^2 + \sigma_{\mathrm{plat}}^2 + \sigma_{\mathrm{cal}}^2 + \sigma_{\mathrm{map}}^2 + \sigma_{\mathrm{int}}^2 + \sigma_{\mathrm{alt}}^2 ,
\]
where \(\delta T_v\) is moved into the offset state (Sec. 1.3a, 1.4b). Numbers:

- \(\sigma_{\mathrm{map}}\): **95 nT** for EMAG2v3 over Russia (Error file, “Former Soviet Union” data source, code 38) [S17], calculation. The error is **spatially correlated** (grid error: alignment, interpolation), so it must not be treated as white noise (Sec. 1.4a). For a regional map ~5 nT (budget scenario II, Sec. 1.6) — **assumption**, the real error was not found.
- \(\sigma_{\mathrm{alt}}\): EMAG2v3 UpCont — 4 km above WGS84 [S17]. A drone at 100 m sees wavelengths of 0.5–2 km that are absent from the map ([S19]). Continuing the map **downward** is unstable (\(\times27\) at \(\lambda=7.4\) km, calculation) and is not done: the map is taken as is and \(\sigma_{\mathrm{map}}\) is increased by the unknown short-wavelength part. Its amplitude is **unknown**, so 95 nT is a lower bound for flights below 4 km.
- \(\sigma_{\mathrm{int}}(p)\): for bilinear interpolation on a grid of step \(h_g\), the estimate
  \(|e_{\mathrm{int}}|\le \tfrac{h_g^2}{8}\big(\max|\partial_{xx}\Delta T|+\max|\partial_{yy}\Delta T|\big)\) per cell — computed from the map itself.
- \(\sigma_{z,\mathrm{sens}}\): RM3100 \(\approx1.2\) nT when averaged to 1 Hz (15 nT at 147 Hz, \(15/\sqrt{147}\approx1.24\); calculation, white-noise assumption) [S5].
- \(\sigma_{\mathrm{plat}}\), \(\sigma_{\mathrm{cal}}\): budget assumptions (Sec. 1.6): 5.7 nT (30 cm mast, dipole) and 5.7 nT (\(s=10^{-4}\)). **A bench measurement is required.**
- For reference: MagNav.jl defaults are `fogm_sigma = 3.0` nT, `fogm_tau = 600` s [R10] — software defaults for an aircraft with an OPC magnetometer, **not** the physics of our platform.

### 1.3a Temporal variations and offset (replacing FOGM \((\sigma_v,\tau_v)\))

Without a base station, \(\delta T_v(t)+\beta\) is carried as one state \(m_{\mathrm{off}}\) — a **random walk**
\[
\dot m_{\mathrm{off}}=w,\qquad \mathbb E\,w(t)w(t')=q_{\mathrm{off}}^2\,\delta(t-t'),\quad q_{\mathrm{off}}\approx A/\sqrt{T}
\]
(\(A\) — range over an interval \(T\); calculation).

| regime | input data | \(q_{\mathrm{off}}\), nT/√s |
|---|---|---|
| quiet day (Sq) | \(A=30\) nT over 6 h (**assumption** based on [S25]: “several tens of nT” at Mikhnevo/Borok) | **0.2** |
| storm, K=5 | 70–120 nT over 3 h [S24] (120 used) | **≈1.15 (rounded to 1.0)** |

(Check: \(30/\sqrt{21600}=0.204\); \(120/\sqrt{10800}=1.155\).) Quanav 0.1.0 had `offset_rw_nt_rths = 0.05` — 4 times lower than needed even for a quiet day; in the working copy of `src/quanav/nav.py` and `sim.py` the value is already 0.2 (quiet day), a 1.0 preset is provided for storms, `map_sigma_nt = 95`, `map_error_corr_len_m = 15 000` (middle of the 10–20 km assumption).
**Kp/Dst gate.** Without internet, Kp is unknown onboard: use either a conservative \(q_{\mathrm{off}}\) or an adaptive estimate of \(q\) from the innovations; in a storm the fix is **disabled** (a map-based position is issued only at a predefined Kp, otherwise the filter only narrows the window).

### 1.3b Note on discrete grid steps

Cell and window size (**assumption** \(\Delta\approx\min(\text{map step},\text{peak width})/5\ldots10\)): for EMAG2 \(\Delta=0.5\) km, window \(R=3\sigma_{\mathrm{INS}}\approx10\) km, \(N=(2R/\Delta)^2=1600\). The width of the posterior peak from one sample is \(\approx\sigma/|\nabla B|=95/14\approx7\) km (calculation; \(|\nabla B|\) — median over Yekaterinburg, 13.8 nT/km).

### 1.4 Log-likelihood (Gaussian)

For a grid cell \(c\), conditioned on the linear states \(\boldsymbol\ell\) (Rao–Blackwell, see `tt-step-pi.md`):
\[
r_k(c) = z_k - \big(F_c(c,t_k) + \Delta T_{\mathrm{map}}(c) + \delta\hat T_{v,k} + \hat\beta_k\big),
\]
\[
\log p(z_k\mid c,\hat{\boldsymbol\ell}) = -\tfrac12\Big(\frac{r_k(c)^2}{s_k^2(c)} + \log 2\pi s_k^2(c)\Big),\qquad
s_k^2(c) = \sigma_z^2(c) + H_\ell P_\ell H_\ell^\top,
\]
where \(H_\ell\) is the Jacobian row with respect to the linear states (ones for \(\delta T_v,\beta\)), \(P_\ell\) — their covariance from the KF.
A window of \(L\) track points with INS displacements \(\mathbf d_j\): for independent residuals \(\log p = \sum_j \log p(z_{k-j}\mid c+\mathbf d_j)\), **but for EMAG2 the residuals are not independent** (the map error is correlated, Sec. 1.4a): the correct window likelihood is \(-\tfrac12\mathbf r^\top\Sigma_L^{-1}\mathbf r\) with \(\Sigma_L\) from Sec. 1.4a, and subtraction of a common offset enters \(\Sigma_L\) through the term \(\sigma_{\mathrm{off}}^2\mathbf 1\mathbf 1^\top\).

**Numerics:** always compute in the log domain and subtract \(\min_c r^2/s^2\) before the exponential (in the TT prototype, without this there was an overflow, see `tt-step-pi.md`).

### 1.4a Correlated map error: window covariance

For a window of \(W\) samples along the track (distances \(d_{ij}\) between samples \(i,j\)) the map error is not white noise. Model adopted here:
\[
\boxed{\;\Sigma=\sigma_w^2 I+\sigma_{\mathrm{map}}^2\,R(d;\ell)+\sigma_{\mathrm{off}}^2\,\mathbf 1\mathbf 1^\top\;},\qquad R_{ij}=e^{-d_{ij}/\ell},
\]
- \(\sigma_w^2=\sigma_{z,\mathrm{sens}}^2+\sigma_{\mathrm{plat}}^2+\sigma_{\mathrm{cal}}^2\) — the white part (≈ 1.2, 5.7, 5.7 nT, Sec. 1.6);
- \(\sigma_{\mathrm{map}}=95\) nT [S17], calculation;
- \(\ell\approx10\)–\(20\) km — **assumption**: the correlation length of the EMAG2 error was not found in the literature; sweep it as a sensitivity parameter, do not fix it;
- the exponential form of \(R\) — **assumption** (exponential correlation with distance along the track; no justification of the shape was found);
- \(\sigma_{\mathrm{off}}\) — spread of the common offset (Earth's field, calibration, airframe).

Window log-likelihood: \(-\tfrac12\mathbf r^\top\Sigma^{-1}\mathbf r-\tfrac12\log|2\pi\Sigma|\), \(\mathbf r=\mathbf z-\mathbf h(c)\).

**Offset marginalisation.** Let \(\Sigma_0=\sigma_w^2I+\sigma_{\mathrm{map}}^2R\) and \(\sigma_{\mathrm{off}}\to\infty\) (flat prior). By the Sherman–Morrison formula
\[
\mathbf r^\top\Sigma^{-1}\mathbf r\;\to\;\mathbf r^\top\Sigma_0^{-1}\mathbf r-\frac{(\mathbf 1^\top\Sigma_0^{-1}\mathbf r)^2}{\mathbf 1^\top\Sigma_0^{-1}\mathbf 1}.
\]
For a white \(\Sigma_0\) this is “mean subtraction”; for a correlated one — a generalised subtraction of a weighted mean. In the rigid-shift model of the track, \(d_{ij}\) do not depend on the cell \(c\) (they are set by the INS), so \(\Sigma_0^{-1}\) and \(\mathbf 1^\top\Sigma_0^{-1}\mathbf 1\) are computed **once per window**, \(O(W^3)\); \(O(W^2)\) remains per cell (or \(O(W)\) if \(\sigma_{\mathrm{map}}^2R\) is written as an OU process in state-space form and a KF is run over the window: the exponential kernel is Markovian).

**Why a white model is dangerous (our derivation, not simulated).** For a process with correlation \(e^{-d/\ell}\) and window length \(L\gg\ell\), the variance of the mean is \(\approx2\ell\sigma^2/L\) (integral scale), i.e. the effective number of independent samples is \(N_{\mathrm{eff}}\approx L/(2\ell)\). With a 1 km step and a white model, the filter takes the variance of the mean to be \(\sigma^2/W=\sigma^2/L\) (in km), i.e. it underestimates the standard deviation by a factor \(\sqrt{2\ell/1\,\text{km}}\): **4.5 for \(\ell=10\) km and 6.3 for \(\ell=20\) km**. This agrees with the physics remark that “a long window becomes falsely confident”. The check is NEES and the fraction of time “truth inside the 95 % region” in a simulation with a real EMAG2 window (Sec. 5).

### 1.4b Offset as a state and as a term of the covariance

Two ways that serve the same purpose: (i) marginalise analytically (Sec. 1.4a); (ii) carry \(m_{\mathrm{off}}\) as a discrete grid coordinate or a KF state (for the TT filter this is the fourth axis, \(\delta\psi,\,m_{\mathrm{off}}\), see `tt-step-pi.md`, Sec. 9). The temporal drift of the offset (Sec. 1.3a) adds a Brownian term \(q_{\mathrm{off}}^2\min(t_i,t_j)\) to \(\Sigma\) (counted from the start of the window). Example (our calculation): a 50 km window at 20 m/s (the “fixed-wing” scenario in the Quanav README) lasts 2500 s, and \(q_{\mathrm{off}}\sqrt{T}\) is 10 nT at \(q=0.2\) and 50 nT at \(q=1.0\) (storm): in the second case the offset drift is comparable to the 95 nT map error, which justifies giving up the fix in a storm.

### 1.5 Robust variant (Student-t)

Outliers (motor interference, map error at tile edges, thunderstorms) — heavy tails. Multivariate \(t\) with \(\nu\) degrees of freedom:
\[
\log p_t(\mathbf r\mid c) = \log\Gamma\!\big(\tfrac{\nu+d}{2}\big)-\log\Gamma\!\big(\tfrac{\nu}{2}\big)-\tfrac d2\log(\nu\pi)-\tfrac12\log|\Sigma|
-\tfrac{\nu+d}{2}\log\!\Big(1+\tfrac{\mathbf r^\top\Sigma^{-1}\mathbf r}{\nu}\Big),
\]
\(d=1\) for the scalar, \(d=3\) for the vector. Properties: Gaussian as \(\nu\to\infty\); the gradient with respect to \(\mathbf r\) is bounded, the outlier weight
\(w=(\nu+d)/(\nu+\mathbf r^\top\Sigma^{-1}\mathbf r)\) — this gives an IRLS form for the Kalman part. \(\nu\) is a hyperparameter: we take \(\nu\approx4\) (**assumption**) for the \(\pm3\) µT outliers of a stationary RM3100 [S32]; to be refined from flight logs.
For a grid/TT filter, Student-t costs nothing: the likelihood is computed pointwise anyway.

### 1.6 Error budget of the scalar measurement (nT, 1σ, averaged to 1 Hz)

All components are treated as independent, the total is RSS (root sum of squares); the total does not reflect the correlation structure (Sec. 1.4a), so σ_tot is only an estimate of the scale. Recomputed by us.

| Scenario | sensor | airframe | calibration | temporal (Sq) | map | σ_tot (RSS) |
|---|---|---|---|---|---|---|
| I. RM3100, 30 cm mast, EMAG2 4 km, quiet day | 1.2 [S5], calculation | 5.7 (dipole, **assumption**) | 5.7 (\(s=10^{-4}\), **assumption**) | ≈5 after the offset state (**assumption**) | **95** [S17] | **≈95.5** (check: \(\sqrt{1.2^2+5.7^2+5.7^2+5^2+95^2}\)) |
| II. Same, regional aeromagnetic survey ~1 km | 1.2 | 5.7 | 5.7 | 5 | 5 (**assumption**, real error not found) | ≈10.8 (physics-review estimate: ≈11) |
| III. RM3100 at 2–8 cm from the electronics | 1.2 | **300** (lower bound from [S32]) | — | — | 95 | ≈315 |
| IV. QMC5883L in the airframe | 14 (200 nT\(/\sqrt{200}\), calculation) | 300 | 57 (\(s=10^{-3}\)) | — | 95 | ≈320 |

Conclusions: scenarios III and IV **do not work** for fixing to EMAG2: the airframe noise (≥300 nT) exceeds the anomaly itself (σ 180–585 nT at 4 km over four regions of Russia, calculation). Only a design with the sensor offset and online compensation is viable. In scenario I the map error dominates; in scenario II the airframe, calibration and offset are roughly comparable.

---

## 2. Vector model

### 2.1 Measurement

\[
\boxed{\,\mathbf m_k = S\,\hat R_k^{\top}\exp(-[\delta\boldsymbol\theta_k]_\times)\,\mathbf B_e(p_k,t_k) + \mathbf b + \mathbf B_{\mathrm{mot}}(I_k,u_k) + \mathbf B_{\mathrm{TL}}(\cdot) + \boldsymbol\varepsilon_k\,}
\]
with \(R_k=\hat R_k\exp([\delta\boldsymbol\theta_k]_\times)\) (orientation error in body axes, \(\delta\boldsymbol\theta\sim\mathcal N(0,P_\theta)\) from the AHRS/INS).

**What the map gives for the vector.** Global maps (EMAG2v3, WDMAM) contain only the scalar \(\Delta T\). The vector \(\Delta\mathbf B_{\mathrm{lith}}\)
cannot be uniquely recovered from \(\Delta T\) alone without assumptions (equivalent sources / magnetisation along the field direction).
Working approximation: \(\mathbf B_e \approx \mathbf B_c(p,t) + \Delta T_{\mathrm{map}}(p)\,\hat{\mathbf F}(p)\). The error of this approximation is second order, \(\approx|\Delta\mathbf B_\perp|^2/(2F)\): for a 300 nT anomaly and \(F\approx57\,000\) nT this is \(\approx0.8\) nT (calculation), negligible against the 95 nT map error. Consequence: **the position information of the vector is almost the same as that of the scalar**,
while the additional components mostly inform the orientation (heading) through the direction of \(\mathbf B_c\) from IGRF. The physics review reaches the same conclusion: on cheap hardware the observation used for fixing is the scalar \(|\mathbf B|-F_{\mathrm{IGRF}}\); the vector is needed for calibration and compensation. A gradiometer of two RM3100 with a 0.5 m baseline: noise \(\sqrt2\cdot1.2/0.5\approx3.4\) nT/m against \(\approx0.014\) nT/m for the anomaly at 4 km (calculation), not usable.

### 2.2 Linearisation in orientation

\[
\mathbf h(c,\hat R) = S\hat R^\top\mathbf B_e(c) + \mathbf b + \mathbf B_{\mathrm{mot}},\qquad
\frac{\partial\mathbf m}{\partial\delta\boldsymbol\theta} = S\,[\hat R^{\top}\mathbf B_e]_\times,
\]
(the sign depends on the convention; check by numerical differentiation in tests).

### 2.3 Covariance

\[
\Sigma_m(c) = S\Sigma_s S^\top \;+\; S[\hat R^\top\mathbf B_e]_\times\,P_\theta\,[\hat R^\top\mathbf B_e]_\times^\top S^\top \;+\; \Sigma_{\mathrm{map},3}(c) \;+\; \Sigma_{\mathrm{mot}} \;+\; \Sigma_{\mathrm{cal}},
\]
where \(\Sigma_{\mathrm{map},3}\approx (\sigma_{\mathrm{map}}^2+\sigma_{\mathrm{int}}^2+\sigma_{\mathrm{alt}}^2)\,S\hat R^\top\hat{\mathbf F}\hat{\mathbf F}^\top\hat R S^\top\) (rank 1, along the field),
\(\Sigma_{\mathrm{cal}}\) — uncertainty of \(S,\mathbf b\) (from the fit covariance).
**Order of magnitude:** the orientation term is \(\approx |\mathbf B_e|^2\,\sigma_\theta^2\) per axis: a 1° error gives \(F\sin1^\circ\approx1000\) nT at \(F=57\,042\) nT (Yekaterinburg, IGRF-14, 08.12.2026, [S68], calculation), while a cheap compass gives 1–2° heading [S7]. For the vector, an orientation better than 0.1° is needed. The real \(P_\theta\) is to be taken from ArduPilot/PX4 EKF logs; we do not set a number (whether `quanav log-summary` supports extracting the orientation covariance was not checked).

Log-likelihood: \(\log p(\mathbf m\mid c) = -\tfrac12\big(\mathbf r^\top\Sigma_m^{-1}\mathbf r + \log|2\pi\Sigma_m|\big)\), \(\mathbf r=\mathbf m-\mathbf h(c,\hat R)\); robust — Student-t with \(d=3\).

### 2.4 Scalar or vector in the filter

Recommendation (v0.1): feed the positional grid/TT filter with the **scalar** \(z=\|\hat{\mathbf B}\|\) (invariant to orientation, \(P_\theta\) does not enter),
and use the vector in the AHRS/INS part for heading. Keep the full vector likelihood as an option for comparison (FIM, Sec. 5).

---

## 3. Calibration: preflight and online

### 3.1 Preflight: ellipsoidal fit (hard/soft iron)

In a uniform field, when the vehicle rotates, \(\|S^{-1}(\mathbf m-\mathbf b)\|=F\). This is a quadric
\[
(\mathbf m-\mathbf b)^\top Q(\mathbf m-\mathbf b)=F^2,\qquad Q=S^{-\top}S^{-1}\succ0 .
\]
Algebraic least-squares fit of the 9(10) quadric parameters with the ellipsoid constraint, then \(S^{-1}=Q^{1/2}\) (symmetric square root; the rotation
of the sensor relative to the IMU is **not determined** by the ellipsoid). Literature: Renaudin, Afzal, Lachapelle 2010 [R11].
\(F\) is set from IGRF-14 + the map at the calibration point (GPS is available on the ground).

Alignment of the magnetometer and IMU axes (rotation \(R_{mi}\)): invariant \(\hat{\mathbf g}^\top\hat{\mathbf B} = \sin I\) (inclination \(I\) is constant at a point);
fitting \(R_{mi}\) over many orientations — a small nonlinear least-squares problem.

### 3.2 Motor compensation using current / PWM

Model (linear in the currents; the quadratic term is optional):
\[
\mathbf B_{\mathrm{mot}} = \sum_{j=1}^{N_m} \big(\mathbf g_j I_j + \mathbf q_j I_j^2\big)\quad\text{or}\quad \sum_j \mathbf g'_j\,u_j .
\]
Bench calibration without propellers (or on a tether): step/sinusoidal sweep of each motor separately, then together;
linear regression \(\mathbf m - \mathbf m_0 = G\mathbf I\), \(G\in\mathbb R^{3\times N_m}\) (ridge if the currents are collinear).
Check: residual on an independent run; frequency analysis (PWM/commutation give narrow lines — filter before decimation).
Interference magnitude: 0.3–2 µT with the sensor at 2–8 cm from the electronics (Kuevor et al. 2023 [S32]; flight-to-flight offsets up to >1.8 µT on the z axis, a floor of about 0.3–0.5 µT at 2/4/6/8 cm offset). 30 cm mast: by the dipole estimate \(B\propto r^{-3}\) the factor is \((8/30)^3\approx0.019\), i.e. 300 nT → 5.7 nT and 2000 nT → 38 nT — this is a **calculation under a dipole assumption, not a measurement**. The interference frequency is linear in throttle, the amplitude is not, and several motors produce beats [S33]. The dependence on the RM3100 offset in nT/A, the linearity and the PWM effect for a small UAV were not found in the literature: **to be measured on a bench** (Sec. 5).

### 3.3 Tolles–Lawson

Classical model of the platform field (permanent + induced + eddy currents) [R8, R9, R12]:
\[
B_{\mathrm{scalar}} - |\mathbf B_e| = \mathbf A(t)\boldsymbol\beta,\qquad \mathbf A=\big[\underbrace{\cos X,\cos Y,\cos Z}_{3\text{ perm}},\ \underbrace{F\cos_i\cos_j}_{\text{induced}},\ \underbrace{F\cos_i\,\tfrac{d}{dt}\cos_j}_{9\text{ eddy}}\big],
\]
direction cosines — from the vector sensor. In MagNav.jl: `create_TL_A`, `create_TL_coef` (band-pass filter 0.1–0.9 Hz by default, ridge) [R10].
**Caveat for Quanav:** TL historically calibrates a *scalar* (OPC) magnetometer against a vector one. We have no scalar sensor; one can use
“modified TL” (`create_TL_A` has an argument `Bt` — the magnitude of the vector or scalar measurement [R10]), but then TL and the ellipsoid partly
duplicate each other (permanent term ↔ \(\mathbf b\), induced term ↔ \(S\)). For a small drone with electric motors the main source is
currents, not eddy currents in an aluminium airframe. Conclusion of the physics review: the 18 TL terms are redundant (no estimates of eddy currents for drones were found); instead, 9 hard/soft-iron parameters and 3 coefficients per current/throttle channel (**a hypothesis for the bench**, not tested on drones).

### 3.4 Online states

Parameters that are linear in the measurement (at fixed orientation) are conveniently carried in the Kalman part of the Rao–Blackwell filter:
\[
\boldsymbol\ell = (\delta\mathbf v,\ \mathbf b_a,\ \mathbf b_g,\ \delta T_v,\ \beta,\ \delta\mathbf b,\ \operatorname{vec}\delta G,\ \delta\boldsymbol\beta_{\mathrm{TL}}),
\]
all as random walks (offset, Sec. 1.3a) or FOGM (sensor biases). \(S\) (multiplicative) — preflight, online only a slow scale with a strong prior.
\(\delta\mathbf b,\delta G\) and the current coefficients are observable **only during manoeuvres** (diversity of orientations, banks, turns); on straight legs their covariance is **frozen**. The coefficients correlate with position on the map, so without a strong map, calibration and fixing interfere with each other. Size of the online block for a drone (hypothesis): 3 (hard) + 6 (symmetric soft) + \(3n_{\mathrm{ch}}\) (current/throttle) states instead of 18 TL; precedents: `ekf_online` [S29], F-16 with DRMS 59 m against 111 m for batch calibration [S27] (aircraft, not a drone).

| | Preflight | Online |
|---|---|---|
| \(S\), \(\mathbf b\) | ellipsoid [R11] | \(\delta\mathbf b\) RW, \(S\) — no / slowly |
| \(R_{mi}\) | inclination invariant | no |
| \(G\) of the motors | bench, regression | \(\delta G\) RW (weak) |
| TL \(\boldsymbol\beta\) | calibration flight with GPS (Leliak manoeuvres [R9]) | \(\delta\boldsymbol\beta\) (as `TL_sigma` in MagNav.jl [R10]) |
| \(m_{\mathrm{off}}=\delta T_v+\beta\) | — | random walk \(q_{\mathrm{off}}\) (Sec. 1.3a) |

---

## 4. Summary for code (`quanav.core.likelihood`)

```text
loglik_scalar(c, z, ell_hat, P_ell, map, igrf, params) -> float32
    pred  = Fc(c,t) + dT_map(c) + ell_hat.m_off          # m_off = dTv + beta, RW q_off (Sec. 1.3a)
    s2    = sig_w^2 + sig_map^2 + sig_int(c)^2 + H P_ell H^T   # single sample; for a window see loglik_window
    r     = z - pred
    return  gauss: -0.5*(r^2/s2 + log(2*pi*s2))
            t:     lgamma((nu+1)/2)-lgamma(nu/2)-0.5*log(nu*pi*s2) - (nu+1)/2*log1p(r^2/(nu*s2))
loglik_window(c, z[0..W), d[0..W), params)
    # Sigma0 = sig_w^2 I + sig_map^2 exp(-|d_i-d_j|/ell), computed ONCE per window (d do not depend on c)
    # r_tilde: offset marginalised by the generalised subtraction (Sec. 1.4a); Student-t (nu~4, assumption) on top
    # O(W^2) per cell via Cholesky of Sigma0, or O(W) via an OU state + KF
```
Vectorise over all cells of the window; store the map as float32 (or int16 with a scale), \(\sigma_{\mathrm{map}}\) — uint8/float16.

## 5. What to check numerically before flight
1. FIM/CRLB for position for the scalar and the vector on a real map tile (gradients \(\nabla\Delta T\)); MagNav.jl supports CRLB (`run_crlb`) [R10]. Fix gating by FIM — variant 2 in `FINAL-variants.md`.
2. Sensitivity to \(\ell\) (10, 15, 20 km and wider), \(\sigma_{\mathrm{map}}\) (11 and 95 nT), \(q_{\mathrm{off}}\) (0.2 and 1.0 nT/√s), \(\epsilon_s\) (\(10^{-2}\ldots10^{-4}\)), \(\sigma_\theta\), \(G\).
3. Fraction of outliers in the logs → choice of \(\nu\) (assumption \(\nu\approx4\)).
4. Consistency calibration: NEES and the fraction of time the truth is inside the 95 % region, white map model versus correlated (Sec. 1.4a).

## 6. Datasheet values (checked 08.12.2026)

**PNI RM3100**, User Manual (PDF downloaded and read, Table 3-1 “Magnetic Sensor Performance”, typical values at 3.0 V, room temperature)
URL: https://www.pnisensor.com/wp-content/uploads/RM3100-RM2100-Sensor-Suite-User-Manual-V11.0.pdf (the file at this URL is titled “User Manual V16.0”):

| Cycle count | 50 | 100 | 200 |
|---|---|---|---|
| Gain, LSB/µT | 20 | 38 | 75 |
| Sensitivity (resolution), nT | 50 | 26 | 13 |
| Noise, nT | 30 | 20 | 15 |
| Repeatability over ±200 µT, nT | 15 | 8 | 8 |
| Max single-axis rate, Hz (3 axes — divide by 3) | 1600 | 850 | 440 |

Also: range −800…+800 µT; noise density 1.2 nT/√Hz “@ max single-axis sample rate”; hysteresis 15 nT; linearity 0.5 % over ±200 µT;
−40…+85 °C. Default cycle count 200; useful range ~30–400 (Breakout Board manual: https://www.pnisensor.com/wp-content/uploads/RM3100-Breakout-Board-User-Manual-r07.pdf).
**Discrepancies between sources:** the Sales Sheet (https://www.pnisensor.com/wp-content/uploads/PNI-Sensor-RM3100-Sales-Sheet.pdf, 2020) gives a range of ±1100 µT and max 3-axis rate 534/284/147 Hz;
the product page https://www.pnisensor.com/rm3100/ states “noise floor of 4 pT/√Hz at 1Hz” — this does not agree with 1.2 nT/√Hz from the User Manual, and the measurement conditions are not given.
**Use the User Manual in the model**; do not use the marketing figure. What exactly “Noise” in the table means (σ of one sample? peak-to-peak?) is not disclosed in the document; we take it as σ per axis, **[check on a bench]**.

**QST QMC5883L** (backup sensor), Datasheet Rev. B, Table 2: https://www.qstcorp.com/upload/pdf/202512/13-52-04%20QMC5883L%20Datasheet%20Rev.%20B.pdf
— range ±2/±8 G (±200/±800 µT); sensitivity 12000/3000 LSB/G; **field resolution 2 mG = 200 nT** (σ over 100 samples, FS ±2 G);
offset ±10 mG; linearity 0.1 %FS; hysteresis 0.3 %FS; ODR 10–200 Hz; sensitivity tempco ±0.05 %/°C.
Conclusion: by datasheet resolution the QMC5883L is an order of magnitude worse than the RM3100 (200 vs 13–50 nT). In the airframe it gives \(\sigma_{\mathrm{tot}}\approx320\) nT (budget scenario IV, Sec. 1.6) against EMAG2 anomalies of \(\sigma=180\)–585 nT and a 95 nT map error: **not suitable for position fixing**, acceptable only as a heading compass; the RM3100 is recommended. Additionally: orthogonality 90 ± 1° [S7] would give up to \(F\epsilon/2\approx500\) nT at 1° without calibration (calculation).

## 7. Closed and open questions

Status as of 08.12.2026 (Yekaterinburg time, UTC+5). “Calculation” — a derived value; “assumption” — not confirmed by a source.

| # | Question | Answer | Status |
|---|---|---|---|
| 1 | Anomaly spectrum at flight altitude, loss of short wavelengths in EMAG2 | Upward continuation \(\times e^{-2\pi\Delta h/\lambda}\) [S19]: a drone at 100 m sees wavelengths of 0.5–2 km that are absent from EMAG2/WDMAM; downward continuation is not allowed (noise \(\times27\) at \(\lambda=7.4\) km, \(\times3.4\) at 20 km, calculation). The short-wavelength part enters the map error with unknown amplitude | closed; \((\sigma_{\mathrm{sw}},\tau_{\mathrm{sw}})\) removed, the map error is treated through \(\sigma_{\mathrm{map}}R(d;\ell)\) |
| 2 | Regional maps | No open Russian regional surveys were found; for the Urals, Moscow, Kazan and the Kursk magnetic anomaly (KMA) only EMAG2 is available | open (no data) |
| 3 | \(\sigma_{\mathrm{map}}\) of EMAG2v3 | 95 nT over Russia (Error file, “Former Soviet Union” data source, code 38) [S17], calculation; the error is spatially correlated | closed; **the correlation length \(\ell\) was not found**, assumption 10–20 km, sensitivity parameter |
| 4 | Temporal variations without a base station | Sq “several tens of nT” [S25]; K=5: 70–120 nT over 3 h [S24]; model — random walk 0.2 nT/√s (quiet day) and 1.0 nT/√s (storm), calculation with the assumption Sq=30 nT over 6 h | closed; Kp/Dst gate, without internet Kp is unknown |
| 5 | Platform interference | 0.3–2 µT with the sensor at 2–8 cm [S32]; 30 cm mast: \(\times0.019\) (dipole \(r^{-3}\), **assumption**) → 5.7–38 nT (calculation) | **open**: nT/A, linearity and PWM for an RM3100 on a small UAV were not found in the literature, to be measured on a bench |
| 6 | Tolles–Lawson for an electric drone | the 18 coefficients are redundant; bench hypothesis: 3 hard + 6 soft + \(3n_{\mathrm{ch}}\) for currents/throttle, online (`ekf_online` [S29]; F-16: 59 m against 111 m [S27]) | hypothesis, not tested on drones |
| 7 | \(\Delta\mathbf B\approx\Delta T\hat{\mathbf F}\) | Second-order error \(\approx|\Delta\mathbf B_\perp|^2/(2F)\): for 300 nT and \(F=57\,042\) nT this is \(\approx0.8\) nT (calculation) | closed, negligible |
| 8 | RM3100 “Noise”, Allan deviation, temperature drift | Noise 15 nT at 147 Hz (3 axes) \(\approx1.2\) nT/√Hz, \(\approx1.2\) nT when averaged to 1 Hz (calculation, white-noise assumption) [S5]; “4 pT/√Hz” [S60] contradicts the manual, not used | Allan deviation and drift were not found in open data, to be measured on a bench |
| 9 | Residual scale error | \(\approx s\,F\): 570 / 57 / 6 nT at \(s=1\,\%/0.1\,\%/0.01\,\%\) (calculation); the budget uses \(s=10^{-4}\) (**assumption**) | **open**: measure the achievable \(s\) |
| 10 | \(P_\theta\) of the MEMS AHRS | Does not enter the scalar to first order; for the vector better than 0.1° is needed (\(F\sin1^\circ\approx1000\) nT, calculation); take the number from ArduPilot/PX4 EKF logs, do not invent it | **open**: from logs |

Additionally: the QMC5883L (200 nT [S7]) is not suitable for position fixing, only as a heading compass (budget scenario IV, Sec. 1.6); the RM3100 is recommended.

## 8. References
- [R1] PNI RM3100 & RM2100 User Manual — https://www.pnisensor.com/wp-content/uploads/RM3100-RM2100-Sensor-Suite-User-Manual-V11.0.pdf
- [R2] PNI RM3100 Breakout Board User Manual r07 — https://www.pnisensor.com/wp-content/uploads/RM3100-Breakout-Board-User-Manual-r07.pdf
- [R3] PNI RM3100 Sales Sheet (2020) — https://www.pnisensor.com/wp-content/uploads/PNI-Sensor-RM3100-Sales-Sheet.pdf
- [R4] PNI RM3100 product page — https://www.pnisensor.com/rm3100/
- [R5] QST QMC5883L Datasheet Rev. B — https://www.qstcorp.com/upload/pdf/202512/13-52-04%20QMC5883L%20Datasheet%20Rev.%20B.pdf
- [R6] Beggan et al., “International geomagnetic reference field: the fourteenth generation”, Earth Planets Space (2026) — https://link.springer.com/article/10.1186/s40623-025-02360-0 (released by IAGA in November 2024, valid 1900.0–2030.0)
- [R7] Meyer, Saltus, Chulliat, EMAG2v3 (NOAA NCEI 2017), doi:10.7289/V5H70CVX; Meyer et al., G-Cubed 2017, doi:10.1002/2017GC007280 — https://www.ncei.noaa.gov/products/earth-magnetic-model-anomaly-grid-2
- [R8] Tolles, Lawson, “Magnetic compensation of MAD equipped aircraft”, Airborne Instruments Lab. Rept. 201-1, 1950.
- [R9] Leliak, IRE Trans. Aeronaut. Navig. Electron. ANE-8(3):95–105, 1961, doi:10.1109/TANE3.1961.4201799.
- [R10] MagNav.jl docs: compensation https://mit-ai-accelerator.github.io/MagNav.jl/stable/comp/ , filters https://mit-ai-accelerator.github.io/MagNav.jl/stable/nav/
- [R11] Renaudin, Afzal, Lachapelle, “Complete triaxis magnetometer calibration in the magnetic domain”, J. Sensors 2010, Art. 967245, doi:10.1155/2010/967245.
- [R12] Gnadt et al., “Derivation and Extensions of the Tolles-Lawson Model for Aeromagnetic Compensation”, arXiv:2212.09899.
- [R13] Blakely, *Potential Theory in Gravity and Magnetic Applications*, Cambridge UP, 1995 (TMI approximation, field continuation).
- [R14] Canciani, *Absolute Positioning Using the Earth's Magnetic Anomaly Field*, AFIT PhD 2016, https://scholar.afit.edu/etd/251/ (MPF; 13 m DRMS with an OPC magnetometer, a good map, low altitude — this is **not** an expectation for the RM3100).


### Sources for the physics part (the [S#] numbering is shared with the physics review and has gaps)
- [S5] PNI RM3100 & RM2100 User Manual — see [R1]
- [S7] QST QMC5883L Datasheet Rev. B — see [R5]
- [S17] EMAG2v3 data + readme (UpCont 4 km above WGS84, Error, Code) — https://www.ngdc.noaa.gov/geomag/data/EMAG2/EMAG2_V3_20170530/
- [S19] Blakely, Potential Theory in Gravity and Magnetic Applications (upward continuation \(e^{-|k|\Delta z}\)) — https://www.eoas.ubc.ca/academics/courses/eosc450/ewExternalFiles/Blakely_PotentialFieldsText.pdf
- [S24] NOAA SWPC, The K-index (K → nT table, Boulder) — https://www.spaceweather.gov/sites/default/files/images/u2/TheK-index.pdf
- [S25] Riabova, Spivak (2018), Sq at Mikhnevo and Borok, EGU2018-4674 — https://meetingorganizer.copernicus.org/EGU2018/EGU2018-4674-4.pdf
- [S27] Canciani (2022), Magnetic Navigation on an F-16 Aircraft Using Online Calibration, IEEE TAES — https://doi.org/10.1109/TAES.2021.3101567
- [S29] MagNav.jl (`ekf_online`, CRLB) — https://github.com/MIT-AI-Accelerator/MagNav.jl
- [S32] Kuevor et al. (2023), Fast and Noise-Resilient Magnetic Field Mapping on a Low-Cost UAV Using GPR, Sensors — https://pmc.ncbi.nlm.nih.gov/articles/PMC10143074/
- [S33] Flying optically pumped magnetometers for navigation and sensing, Proc. SPIE (2025) — https://doi.org/10.1117/12.3069292
- [S60] Regoli et al. (2018), GI 7:129–142 (quotes “4 pT/√Hz”; contradicts the manual) — https://gi.copernicus.org/articles/7/129/2018/
- [S68] ppigrf 2.2.0 (IGRF-14) — https://pypi.org/project/ppigrf/

Every number in this document is given together with an external source [S#] / [R#] or a label **calculation** / **assumption**.
