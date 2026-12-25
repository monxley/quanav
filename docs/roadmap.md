# Roadmap

1. **Real-map example:** EMAG2v3 window over a public area, with the download script (data stays out of the repo).
2. **Particle filter** for multi-modal map matching and recovery after loss of lock.
3. **Live MAVLink reader** on a Raspberry Pi companion (`HIGHRES_IMU`, `SCALED_IMU`, mag messages).
4. **Platform compensation** (Tolles–Lawson style) using the DAF-MIT open flight data, respecting its non-commercial data agreement.
5. **Airspeed and baro aiding**, wind.
6. **Quantum sensors as drop-in profiles:** when quantum magnetometers or cold-atom IMUs become affordable, they plug in as another `MagnetometerSensor` / `IMUSensor`. Their profiles stay labelled *simulated* until someone contributes real logs.

7. **v0.3:** RI-EKF on \(SE_2(3)\) with online \(b_\psi\), 90° home calibration, robust pose-graph loops, TT recovery, and deterministic `quanav replay` ([riekf.md](riekf.md)). The TT/grid filter remains the multimodal layer ([tt-filter.md](tt-filter.md)). Still open: Viterbi-based position fix ([docs/algorithms/](algorithms/README.md)); runtime on a Raspberry Pi and an RM3100 bench are **not yet measured**. Next for the TT filter: the return leg (reverse direction), magnetic-only re-joining with a wide prior, float32, a Pi measurement.
8. **Ground-side quantum benchmark** (`quanav.quantum`, done in 0.2.x): Grover and QAOA against classical baselines, not for board use ([docs/quantum/](quantum/README.md)).
