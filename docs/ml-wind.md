# Passive ML wind and air-velocity estimation (synthetic benchmark)

Status: research prototype, ground side. **Everything below comes from a simulator. Nothing was measured on a real
vehicle.** No camera, lidar, radar or GNSS is used by the passive estimators; the radar mode (section 7) is an explicit
add-on. Code: `src/quanav/ml/`, tests: `tests/test_ml_wind.py`, raw results: `docs/ml-wind-results/`.

## 1. Bottom line

1. **Horizontal wind (its level) cannot be estimated passively from IMU, attitude, thrust command, rotor speed, motor
   current and barometer.** Every estimator (physical, MLP, TT-MLP, quantum) returns the training-mean wind: test RMSE
   3.23-3.27 m/s against 3.24 m/s for "predict the mean". This is a property of the physics, not of the model size
   (section 3). Dead reckoning without a ground reference therefore carries the full wind drift: median home error
   **16.6 km** after 3600 s at a mean wind of 4.5 m/s (about 3.7 km per 1 m/s of unmodelled wind, in line with the
   "about +5 km per 1 m/s" of the research notes at their 10 m/s ground-speed basis).
2. What the sensors *do* observe is the **air velocity** (rotor drag in the accelerometer). A least-squares calibrated
   physical formula (VDM-fit) gets 0.24 m/s RMSE. Learned models do not beat it: best MLP 0.31-0.49 m/s, TT-MLP 0.31 m/s.
   They only fix the *uncalibrated* literature coefficient (VDM-literature: 1.01 m/s).
3. **No quantum advantage.** The variational quantum regressors (4/6/8 qubits, 54-102 parameters) are the worst
   air-velocity estimators (2.3-2.7 m/s) and 15-300x slower to train than a classical net of the same input size.
4. **Radar mode** (wind = radar ground velocity - estimated air velocity, held while the radar is off): the air-velocity
   estimator matters little as long as the radar is on every few minutes (gusts dominate); it matters when the radar
   is used once only (calibrated VDM or a net: 1.4-1.8 km at home; uncalibrated literature VDM: 9.5 km).

## 2. Simulator and sources (`flight.py`)

Point-mass quadrotor, 50 Hz integration, sensors averaged to 10 Hz, thrust-vector lag 0.1 s, yaw lag 0.3 s. The
controller tracks a commanded *air* velocity (it uses the true air velocity as a stand-in for an on-board estimate:
idealisation). Training flights: random manoeuvres (new air-velocity and heading commands every 15-30 s), 300 s.
Route flights: out along +x for 1800 s at 10 m/s commanded air speed, yaw turn, back for 1800 s.

| element | model | source / status |
|---|---|---|
| rotor drag | `F_b/m = -diag(d_x, d_y, 0) v_rel_b`, `d` scales with rotor speed ratio | Faessler, Franchi, Scaramuzza, IEEE RA-L 3(2), 2018 (identified `d_x` 0.544/0.491, `d_y` 0.386/0.236 1/s); Abeywardena, Kodagoda, Dissanayake, Munasinghe, IEEE RAM 20(4), 2013 (`k1 = lambda1 * sum(omega)`); Martin and Salaun, ICRA 2010. Simulated vehicle `d_x = 0.47`, `d_y = 0.33` 1/s, +-5 % per flight: **chosen inside the literature range, not a measurement** |
| parasitic body drag | quadratic, `Cd*A = 0.02 m^2`, m = 1.5 kg | Leishman (flat-plate area); the value is an **assumption** |
| mean wind | uniform 0-8 m/s, uniform direction, constant per flight | **assumption** |
| gusts | first-order Gauss-Markov, Dryden low-altitude `sigma_u = 0.1 W20 / (0.177 + 0.000823 h)^0.4`, `L_u = h / (0.177 + 0.000823 h)^1.2`, h = 100 m, `tau = L/10 m/s` | MIL-HDBK-1797; `W20` := mean-wind speed (floor 1 m/s) is an **assumption**; the Dryden v-component is second order, simplified here |
| accelerometer / gyro noise | 160 / 190 ug/sqrt(Hz), 0.014 deg/s/sqrt(Hz) | Bosch BMI088 data sheet rev. 1.9 |
| accelerometer bias | 0.02 m/s^2 per axis per flight | **assumption** (raw zero-g offset is +-20 mg) |
| roll/pitch error | OU, 0.3 deg, 60 s | **assumption** |
| heading error | OU 0.5 deg, tau 600 s (main case); also constant 0.5 deg and none | 0.5 deg as requested |
| rotor speed, current, baro | hover 470 rad/s, 6 A per motor, baro noise 0.3 m | **assumptions** |

Not modelled: vertical wind, turbulence-induced rotor effects, battery sag, vibration, rotor-speed dependence of the
current model beyond `T^1.5`, per-motor channels (collapsed to the mean).

## 3. Is the wind observable in this generator? (explicit check)

The parent task asked to check whether the generator accidentally makes wind observable. It does not, and here is why.

* The accelerometer senses `f_xy = -d r v_a,xy` (+ small quadratic term), a function of the **air** velocity
  `v_a = v_g - w` only (Martin and Salaun; Abeywardena et al.). The controller tracks an air-velocity command, so
  attitude and thrust also depend on `v_a` only. Rotor speed and current depend on the thrust magnitude only.
  Nothing measured depends on `v_g` separately: the ground velocity enters only through integration of the
  accelerometer, and a constant `w` changes `v_g` without changing any sensor (Galilean invariance, the same
  conclusion as `docs/research/ground-velocity-no-camera*.md` (internal note, not yet published); their reported Jacobian of about 1e-11 and the
  Khaghani and Skaloud reference were not recomputed here).
* Where wind estimation from quadrotor motion works in the literature (Gonzalez-Rocha et al., JGCD 42(4), 2019), the
  vehicle hovers or its inertial velocity is otherwise known, i.e. a ground reference exists. A passive vehicle has none.
* Empirical checks in this repo: (a) all learned and physical models give wind RMSE equal to the "mean" predictor
  (table 6.1); (b) `tests/test_ml_wind.py::test_wind_level_is_not_observable_from_window_features`
  (ridge regression on all features, wind RMSE >= 0.7 x prior); (c) the oracle rows of the route benchmark: with the
  *true* wind the home error drops from 16.6 km to 58 m, so the wind is the whole problem and the sensors do not provide it.
* The wind *change* over a 10 s window (`dw`, third column of the targets) is also not recovered (0.44-0.46 vs 0.46 m/s
  prior). Side check `scripts/ml_wind_dw_check.py` (`docs/ml-wind-results/dw_check.txt`): a linear model fails even with
  a 0.02 deg tilt error. Diagnosis (not fully resolved): in steady cruise the INS velocity change over 10 s has an error
  of 0.51 m/s (about `g x 0.3 deg x 10 s`) against a signal of 0.58 m/s; in manoeuvres the error is 1.2 m/s, partly an
  artefact of my 10 Hz window pipeline (attitude sampled at 10 Hz). So "gusts are partly observable with better
  attitude and 50 Hz integration" is neither shown nor excluded here.
* **Artefacts that would make wind look observable** and that were deliberately avoided: giving the model the commanded
  ground velocity, controlling on ground velocity, a wind-dependent sensor offset, or `window start == takeoff` with a
  known zero ground velocity.

## 4. Models (`models.py`, `qnn.py`)

* **VDM-literature**: `v_a = -f_xy / (d_nom r)` with `d_nom = 0.414` 1/s (mean of Faessler's four values), isotropic,
  then tilt-corrected to the level frame (zero vertical air velocity assumed). Wind output = training mean.
* **VDM-fit**: same formula, `d_x`, `d_y` fitted by least squares on the training logs (the "GNSS-aided calibration flight").
* **Prior**: training mean of all targets (no information).
* **MLP-64 / MLP-256**: numpy, tanh, 2 hidden layers, Adam, early stopping. PyTorch is not used (not installed, not needed).
* **TT-MLP**: the two hidden dense layers are replaced by two-core TT-matrix layers (Novikov et al., 2015),
  64 = 8x8 with rank 4, 256 = 16x16 with rank 8; hand-written gradients, finite-difference tested.
* **MLP-PCAn-h**: MLP on the first n principal components, the same input as the quantum model (fair comparison).
* **VQC-nq-L3**: data re-uploading circuit, RY(data) - RZ - RY per qubit per layer, CZ ring, `<Z_q>` read-out and a
  linear head; PCA to n components. Trained with parameter-shift gradients on an exact numpy statevector; the same circuit
  in Qiskit/Aer agrees to 5e-15 on 16 test windows per model (`aer_check`), and Aer is the back-end for big-memory runs
  (`QNNRegressor.predict(X, backend="aer")`). `n_qubits` is the only size parameter (up to 29, the number of real features).

Targets (6): horizontal air velocity in the yaw-aligned level frame (2), world wind (2), wind change over the window (2).
Features (29, padded to 32): last-second and window statistics of specific force, gyro, roll/pitch, yaw, thrust command,
rotor speed, motor current, barometric altitude slope, INS velocity change over the window.

## 5. Protocol

* Training 160 flights x 300 s (9280 windows, stride 5 s), validation 40, test 40, flights are disjoint, seeds fixed.
* Test RMSE with a 95 % bootstrap CI over flights (1000 resamples).
* Route: 30 Monte Carlo runs, separate seed. Ground velocity = `R(heading_measured) v_a_hat + w_hat`, integrated at 1 Hz.
  Position error at the turn (1800 s) and at the end (3599 s), median with a 95 % bootstrap CI (2000 resamples).
  Heading error 0.5 deg OU (tables below); constant 0.5 deg and none are in `docs/ml-wind-results/report.md`.
  Actual path: air 32.6 km, ground 36.0 km (means), mean wind 4.5 m/s.
* Turn-around errors include the heading error and do not cancel; home errors do cancel the errors that flip sign on the
  retrace (constant scale error of the air velocity, body-frame biases).

## 6. Results

### 6.1 Models (synthetic, OU 0.5 deg heading)

Columns: held-out RMSE (random manoeuvres) of air velocity and wind level; parameters and multiply-adds per inference
(dense/TT counted per layer; n/a for a statevector simulation); single-sample inference and training time on this box
(numpy, one thread, **load average 35-55 on 8 cores during the run, so times are inflated and noisy**); route position
errors, median [95 % CI].

| model | air vel. RMSE, m/s | wind RMSE, m/s | params | MAC/sample | infer, us | train, s | turn-around err, m (true wind) | home err, m (no wind est.) | home err, m (model wind) | home err, m (true wind) |
|---|---|---|---|---|---|---|---|---|---|---|
| VDM-literature | 1.01 [0.94, 1.08] | 3.24 [2.76, 3.71] | 2 | 4 | 12 | 0 | 4511 [4196, 4677] | 16554 [9783, 22754] | - | 85 [49, 134] |
| VDM-fit (LS on train logs) | 0.24 [0.21, 0.27] | 3.24 [2.76, 3.71] | 2 | 4 | 12 | 0 | 470 [294, 604] | 16567 [9791, 22776] | - | 61 [37, 97] |
| Prior (train mean) | 3.88 [3.69, 4.08] | 3.24 [2.76, 3.71] | 0 | 0 | 1 | 0 | 9749 [9724, 9780] | 16596 [9808, 22833] | - | 29 [19, 36] |
| MLP-64 | 0.49 [0.46, 0.53] | 3.27 [2.80, 3.71] | 6662 | 6528 | 10 | 8 | 549 [422, 667] | 16702 [10365, 22356] | 17222 [10912, 21863] | 613 [562, 638] |
| TT-MLP-64 (r=4) | 0.38 [0.35, 0.41] | 3.24 [2.76, 3.67] | 1414 | 6528 | 70 | 47 | 648 [541, 787] | 16615 [9673, 22683] | 16551 [10133, 22586] | 389 [321, 480] |
| MLP-256 | 0.36 [0.33, 0.38] | 3.24 [2.76, 3.68] | 75782 | 75264 | 20 | 33 | 708 [591, 793] | 16424 [9444, 23014] | 16608 [10523, 21996] | 500 [473, 521] |
| TT-MLP-256 (r=8) | 0.31 [0.28, 0.34] | 3.23 [2.75, 3.68] | 7686 | 79360 | 83 | 174 | 404 [327, 478] | 16507 [9660, 22892] | 16818 [10536, 22412] | 255 [238, 279] |
| MLP-PCA4-h8 | 0.91 [0.87, 0.96] | 3.23 [2.75, 3.69] | 94 | 80 | 11 | 3 | 638 [474, 944] | 16574 [9914, 22783] | 16842 [10144, 22500] | 147 [96, 171] |
| MLP-PCA4-h32 | 0.87 [0.82, 0.91] | 3.24 [2.75, 3.69] | 358 | 320 | 9 | 3 | 487 [347, 659] | 16580 [9912, 22778] | 17001 [10614, 22245] | 144 [95, 169] |
| MLP-PCA6-h8 | 0.84 [0.80, 0.88] | 3.23 [2.75, 3.68] | 110 | 96 | 10 | 2 | 464 [362, 803] | 16496 [9619, 22902] | 16714 [9680, 22416] | 254 [225, 277] |
| MLP-PCA6-h32 | 0.77 [0.72, 0.81] | 3.23 [2.75, 3.68] | 422 | 384 | 10 | 4 | 665 [548, 817] | 16616 [9746, 22645] | 16748 [9969, 22474] | 282 [260, 309] |
| MLP-PCA8-h8 | 0.80 [0.77, 0.84] | 3.24 [2.75, 3.69] | 126 | 112 | 10 | 2 | 505 [295, 581] | 16584 [9833, 22693] | 16578 [9680, 22577] | 213 [192, 228] |
| MLP-PCA8-h32 | 0.82 [0.78, 0.86] | 3.23 [2.74, 3.69] | 486 | 448 | 10 | 2 | 453 [388, 777] | 16669 [10189, 22579] | 16575 [10087, 22633] | 431 [392, 472] |
| VQC-4q-L3 | 2.65 [2.47, 2.83] | 3.22 [2.74, 3.66] | 54 | n/a | 886 | 47 | 4707 [4630, 4790] | 16688 [9799, 22617] | 16761 [9183, 22476] | 325 [313, 344] |
| VQC-6q-L3 | 2.41 [2.24, 2.57] | 3.23 [2.75, 3.69] | 78 | n/a | 1347 | 99 | 1887 [1603, 2438] | 16741 [10252, 22513] | 17281 [11013, 22322] | 530 [497, 591] |
| VQC-8q-L3 | 2.32 [2.14, 2.50] | 3.23 [2.74, 3.69] | 102 | n/a | 1888 | 753 | 2393 [2288, 2571] | 16730 [10132, 22542] | 17030 [10349, 22369] | 517 [484, 561] |

Reading:

* Wind level: nobody beats the prior (section 3). "Home error, model wind" is not better than "no wind estimate" for any model.
* Air velocity: VDM-fit is the best (0.24); nets 0.31-0.49 at 6.7k-76k parameters; PCA-input nets 0.77-0.91; quantum 2.3-2.7.
  On the route windows themselves the best net (TT-MLP-256: 0.21 m/s) and VDM-fit (0.23 m/s) tie.
* With an **oracle wind anchor** the nets lose to VDM-fit at home (255-613 m vs 61 m): their errors depend on the heading
  features and do not cancel on the retrace, which the body-frame physical formula gets for free.
* **TT layers**: parameters 6.7k -> 1.4k (64 units) and 75.8k -> 7.7k (256 units, 9.9x), but multiply-adds are unchanged at
  rank 8 (79k vs 75k) and the numpy einsum is slower (83 vs 20 us inference, 174 vs 33 s training). Accuracy is equal or
  slightly better (0.31 vs 0.36 m/s, overlapping CIs). A 76k-parameter float32 MLP is 300 kB, so it fits a Raspberry Pi anyway;
  TT matters only for much wider layers. Inference on a real Pi was **not measured**.

### 6.2 Quantum vs classical, honestly

* At equal input (n principal components) and a comparable parameter count the quantum model is much worse than the MLP:
  VQC-8q (102 parameters) 2.32 m/s vs MLP-PCA8-h8 (126) 0.80 m/s; VQC-4q 2.65 vs MLP-PCA4-h8 0.91.
  Gain from 4 -> 8 qubits: 2.65 -> 2.32 m/s, still 3x worse.
* Training 47 s (4q), 99 s (6q), 753 s (8q) against 2-4 s for the PCA nets; inference 0.9-1.9 ms against 10 us.
* No wind information is extracted by any model, quantum or classical, because there is none (section 3).
* Limits of this comparison: one architecture, 3 layers, 250 parameter-shift steps, early stopping, no hyper-parameter
  search; the conclusion is "no advantage found in this setting", in line with Bowles, Ahmed and Schuld (2024), who find
  out-of-the-box classical models outperforming quantum ones on small tasks. No advantage is claimed or expected.

### 6.3 Statevector scaling (ground side)

Measured: Aer `statevector`, one circuit, L = 3, one thread, loaded box. Memory = 16 x 2^n bytes per statevector.

| qubits | statevector | Aer, 1 circuit | gradient: circuits per sample (4 L n) |
|---|---|---|---|
| 8 | 4 KiB | 2.2 ms | 96 |
| 16 | 1 MiB | 16 ms | 192 |
| 20 | 16 MiB | 0.28 s | 240 |
| 22 | 64 MiB | 1.3 s | 264 |
| 24 | 256 MiB | 5.3 s | 288 |
| 26 | 1 GiB | ~21 s (extrapolated, x4 per +2 qubits) | 312 |
| 28 | 4 GiB | ~85 s (extrapolated) | 336 |
| 30 | 16 GiB | ~340 s (extrapolated) | 360 |
| 31 | 32 GiB | does not fit | - |

See section 9 for what this means for the 32 GB server.

## 7. Radar mode: wind = radar - VDM

Added on request. A downward Doppler radar gives the ground velocity `v_g` (level frame); the estimator gives `v_a`;
the wind estimate is `w_hat = v_g,radar - v_a_hat` averaged over the current radar-on segment and **held while the radar
is off** (the radar emits, so duty cycling matters). While the radar is on, the ground velocity is the radar's.
Radar error model: **taken from `docs/research/ground-velocity-no-camera.md` (internal note, not yet published; assumptions there, not measurements)**:
white 0.05 m/s per 10 Hz sample and 0.5 % scale error per run ("chip"), or 0.2 m/s and 2 % ("poor"); heading error
unchanged (0.5 deg OU). Schedules: always on; 60 s every 600 s; 60 s every 1800 s; a single 60 s anchor at the start.
Median home error (m) [95 % CI], chip radar, 30 runs, the other estimators and the "poor" radar are in `radar.md`:

| air-velocity estimator | always on: home, m | 10 % duty: home, m | 3.3 % duty: home, m | one 60 s anchor: home, m | wind RMSE while off (10 % duty), m/s |
|---|---|---|---|---|---|
| oracle: true air velocity | 97 [71, 125] | 810 [511, 1076] | 1203 [776, 1756] | 1341 [891, 1688] | 0.86 |
| VDM-literature | 97 [71, 125] | 864 [516, 1085] | 1207 [768, 1764] | 9488 [8838, 10351] | 2.02 |
| VDM-fit (LS on train logs) | 97 [71, 125] | 843 [514, 1070] | 1188 [798, 1731] | 1419 [1089, 2483] | 0.90 |
| Prior (train mean) | 97 [71, 125] | 790 [525, 1077] | 1142 [787, 1681] | 19428 [19123, 19798] | 3.94 |
| MLP-64 | 97 [71, 125] | 856 [485, 1076] | 1121 [784, 1813] | 1822 [1374, 2177] | 0.93 |
| MLP-256 | 97 [71, 125] | 792 [506, 1058] | 1137 [836, 1737] | 1714 [1354, 2319] | 0.91 |
| TT-MLP-256 (r=8) | 97 [71, 125] | 823 [517, 1083] | 1144 [833, 1775] | 1406 [925, 2292] | 0.90 |
| MLP-PCA8-h32 | 97 [71, 125] | 896 [551, 1125] | 1190 [868, 1692] | 1822 [1198, 2517] | 0.95 |
| VQC-4q-L3 | 97 [71, 125] | 838 [548, 1118] | 1130 [811, 1851] | 9519 [9195, 10171] | 2.09 |
| VQC-6q-L3 | 97 [71, 125] | 752 [594, 1185] | 1146 [877, 1828] | 4296 [3047, 5139] | 1.27 |
| VQC-8q-L3 | 97 [71, 125] | 772 [562, 1203] | 1253 [820, 1785] | 5406 [4856, 5617] | 1.35 |

Reading:

* **Always on**: 97 m at home for every estimator (the air-velocity estimate is not used); radar scale error and heading
  dominate. This is the heading-limited floor of this model at 0.5 deg.
* **Duty cycled (10 % / 3.3 %)**: 0.8-0.9 km / 1.1-1.3 km for *every* estimator including the oracle: the wind changes
  by about 0.9 m/s RMS between radar windows (gusts, `sigma_u` about 1 m/s) and no air-velocity estimate can predict that.
  The ML estimator brings nothing here.
* **One anchor only**: the estimator quality now matters: oracle 1.3 km, VDM-fit 1.4 km, TT-MLP-256 1.4 km, other nets
  1.4-2.0 km, VQC 4-9 km, uncalibrated VDM-literature 9.5 km, no information 19 km. Calibrated VDM is as good as the best net.
* So "ML as a wind estimate = radar - VDM" is sound, but the ML part is replaceable by a calibrated formula, and what
  limits the result is the radar duty cycle and the heading, not the model.
* Wind RMSE while the radar is off (10 % duty): oracle 0.86, VDM-fit 0.90, nets 0.91-0.96, VQC 1.3-2.1, VDM-literature 2.0 m/s.

## 8. Limitations

* Simulation only; the generator and the estimators share the same assumptions (point mass, linear + quadratic drag,
  Gaussian noise). Real vehicles have blade flapping, rotor-speed-dependent coefficients, vibration, battery effects,
  and non-Gaussian bias drift; the net advantage over a fitted formula could be larger or smaller there.
* Single simulated vehicle: the nets are trained and tested on the same vehicle (as in the "learn from this drone's GNSS
  logs" scenario). Cross-vehicle generalisation was not tested.
* Vertical wind, mean-wind change over an hour (this is the largest real effect; the sim holds the mean constant per
  flight), and rain/ground effects are not modelled.
* Route length is defined by time (2 x 1800 s at 10 m/s command): air path 32.6 km, ground path 36.0 km on average.
* The heading error is an OU process fitted to the 0.5 deg budget, not to RM3100 data.
* TT inference on a Raspberry Pi and any quantum hardware run were not measured. IBM hardware was not used.
* The quantum model's input is a PCA projection; other encodings and ansatze may differ.
* The full benchmark run (`docs/ml-wind-results/run.log`) predates the radar stage; radar results come from
  `python -m quanav.ml --radar-only` on the saved models and the same route seed. The statevector timings are from a heavily
  loaded machine.

## 9. Running it, and what the 32 GB server can do

```bash
pip install -e '.[quantum,dev]'
OMP_NUM_THREADS=1 python -m quanav.ml --out results/ml-wind            # full benchmark, ~25 min on this box
python -m quanav.ml --quick --out /tmp/ml-quick                          # smoke run, ~1-2 min
python -m quanav.ml --radar-only results/ml-wind/models.pkl --out results/ml-wind-radar
# or: quanav ml-wind --quick --out /tmp/ml-quick
```

Server (32 GB RAM) with `--qubits 12,16,20 --vqc-batch 32 --layers 3`:

* **Memory**: one statevector is 16 x 2^n bytes. Aer `save_statevector` holds the simulator state and a copy: use
  n <= 29 (8 GiB x 2) on 32 GB and keep other jobs off; n = 30 (16 GiB x 2) does not fit with `save_statevector`
  (an Aer expectation-value / probability save instruction avoids the copy; not tested here). The numpy path in `qnn.py`
  holds `batch x 2^n` complex amplitudes plus about 8 working copies: n = 16, batch 128 is about 1 GiB; n = 20, batch 32
  is about 4 GiB (estimates, not measured at those sizes).
* **Time**: parameter-shift training needs `4 L n` circuits per sample per gradient step (360 at n = 30, L = 3). With
  Aer at 5.3 s per circuit at n = 24 (measured, one thread), one gradient step for one sample is about 25 min.
  **Training above n of about 16-18 is impractical with this method**; n = 24-30 is realistic only for evaluating a
  trained circuit or for a few gradient steps. A proper "up to 30 qubits" training would need adjoint differentiation or a
  GPU back-end, which are not implemented.
* **Inputs**: PCA gives at most 29 components, so n <= 29. For n > 8 the information in the classical features is the
  limit, not the circuit.
* Nothing was deployed to the server and no remote job was started.

## 10. References

Checked in this session (search results or datasheet): Faessler, Franchi, Scaramuzza, RA-L 3(2), 2018 (arXiv 1712.02402);
Abeywardena, Kodagoda, Dissanayake, Munasinghe, IEEE RAM 2013 (arXiv 1509.03388); Bosch BMI088 data sheet rev. 1.9;
Gonzalez-Rocha, Woolsey, Sultan, De Wekker, JGCD 42(4), 836-852, 2019; Bowles, Ahmed, Schuld, arXiv 2403.07059.

Cited from memory, **not re-checked here**: MIL-HDBK-1797 (1997) Dryden model; Leishman, *Principles of Helicopter
Aerodynamics*, 2nd ed.; Martin and Salaun, ICRA 2010; Novikov et al., NeurIPS 2015; Perez-Salinas et al., Quantum 4, 226,
2020; Schuld, Bocharov, Svore, Wiebe, PRA 101, 032308, 2020; Mitarai et al., PRA 98, 032309, 2018; Schuld et al.,
PRA 99, 032331, 2019. Radar and observability statements follow `docs/research/ground-velocity-no-camera*.md` (internal note, not yet published; written by
other agents, uncommitted when this was written).
