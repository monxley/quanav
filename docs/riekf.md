# Right-invariant EKF, heading-bias calibration, robust loops, replay

**Every number on this page is simulated.** Quanav is a research prototype, not flight software.

## Architecture

```
IMU (gyro, accel) ──► RI-EKF on SE_2(3)  ──► local pose (R, v, p)
mag heading, flow ──►   + b_g, b_a, b_ψ
                              │
                              ├─ confidence drop ──► TT grid filter (multimodal recovery)
                              └─ keyframes ──► pose graph (χ² gate + Huber/Cauchy)
                                                    │
recorded / synthetic log ──► quanav replay ──► ATE, RPE, NEES
```

The existing map-matching EKF (`quanav.nav.MapMatchingEKF`) and the teach-and-repeat TT filter are unchanged. The new stack is additive:

| Module | Role |
|---|---|
| `quanav.se23` | SO(3) / SE_2(3) exp, log, adjoint |
| `quanav.riekf` | Right-invariant EKF; Euclidean EKF baseline |
| `quanav.heading_cal` | 90° home calibration leg and observability |
| `quanav.posegraph` | Robust SE(2) loop closure |
| `quanav.recovery` | TT filter as a lost-track detector |
| `quanav.replay` | Deterministic `quanav replay` and ATE/RPE/NEES |

## Right-invariant error on SE_2(3)

The navigation state is the extended pose

\[
X = \begin{bmatrix} R & v & p \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} \in SE_2(3),
\]

with \(R\) mapping body vectors into NED. The right-invariant error is \(\eta = \hat X X^{-1}\). For bias-free IMU kinematics the log-error Jacobian

\[
A = \begin{bmatrix} 0 & 0 & 0 \\ (g)_\times & 0 & 0 \\ 0 & I & 0 \end{bmatrix}
\]

does not depend on the estimated trajectory (Barrau & Bonnabel). Gyro bias, accelerometer bias and the magnetometer heading-drift bias \(b_\psi\) are Euclidean parameters (imperfect InEKF). The discrete filter injects the correction as \(\hat X \leftarrow \exp(-\widehat{\delta\xi})\,\hat X\).

A Euclidean error-state EKF with the same measurements is the inconsistent baseline: its Jacobians are evaluated at the current estimate, so a heading error makes the covariance disagree with the true error.

**Consistency (simulated).** Normalised NEES is \(\mathrm{NEES}/\dim\), target \(1.0\). Sixteen Monte Carlo runs, 10 s, position + heading + optical-flow updates, initial error drawn from \(P_0\):

| Filter | Mean normalised NEES |
|---|---|
| RI-EKF on \(SE_2(3)\) | 0.74 |
| Euclidean EKF | \(1.3\times 10^3\) |

## Rank-1 magnetic degeneracy and the 90° leg

A magnetometer heading \(z = \psi + b_\psi\) observes only the sum \(\psi + b_\psi\). The stacked Jacobian of \((\psi, b_\psi)\) has **rank 1**. Optical-flow course on a single heading still leaves \(b_\psi\) entangled with crab / wind (condition number \(\sim 10^5\) on the one-heading Gramian).

The home calibration mode flies a short north leg, a 90° right turn, and an east leg. Gyro yaw tracks the nose; \(b_\psi = \mathrm{mean}(z_{\mathrm{mag}} - \psi_{\mathrm{gyro}})\) on that two-heading window. The one-heading condition number drops from \(1.0\times 10^5\) to \(1.2\times 10^4\).

Home mission, heading bias \(4^\circ\), seed 3 (simulated):

| | \(b_\psi\) error | Error at the far point | Home-return error |
|---|---|---|---|
| Single-heading, \(b_\psi\) uncalibrated | 5.25° | 47.2 m | 7.3 m |
| After the 90° leg | 0.50° | 6.4 m | 5.1 m |

## Robust pose-graph loop closure

Keyframes live in \(SE(2)\). A candidate optical / magnetic closure is accepted only if its residual passes a Mahalanobis \(\chi^2\) gate (3 dof, 99 %) against the loop noise **plus** the accumulated odometry covariance, including yaw-to-position leak. Surviving loops are optimised with a Huber or Cauchy M-estimator so a late outlier cannot drag the trajectory.

Square loop, drifting odometry, three injected false closures of 55–70 m (simulated, seed 4):

| | RMSE after optimisation |
|---|---|
| Before any loop | 5.33 m |
| Huber + \(\chi^2\) gate (3 false rejected, 1 true accepted) | 1.63 m |
| Cauchy + \(\chi^2\) gate | 1.63 m |

## TT filter as recovery detector

When RI-EKF position / heading uncertainty grows, `RecoveryDetector` runs the existing TT grid filter on a local \((s, c)\) window. Two separated likelihood peaks are reported as a multimodal posterior (`tt_peaks ≥ 2` in the unit test). The TT mathematics in `quanav.tensor` is unchanged.

## `quanav replay`

```bash
quanav replay flight.qnav.npz --out results/replay
quanav replay results/demo.qnav.npz --write-synthetic --scenario calibrated-home --seed 5
```

The same log always produces the same ATE, RPE and NEES. Synthetic calibrated-home replay, seed 5, RI-EKF:

| Metric | Value |
|---|---|
| ATE RMSE | 0.43 m |
| RPE (1 s) | 0.30 m |
| Normalised NEES | 3.39 |
| Euclidean ATE RMSE | 1103 m |

Replay NEES is higher than the consistency Monte Carlo because the log carries IMU biases and a residual \(b_\psi\) error after calibration. CI runs this replay and `pytest tests/test_riekf.py`.
