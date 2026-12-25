[Русский](README.ru.md)

<p align="center">
  <img src="https://img.shields.io/badge/status-research%20prototype%20%C2%B7%20simulation%2C%20not%20certified%20for%20flight%20use-ff6a2b?style=for-the-badge" alt="research prototype / simulation, not certified for flight use">
</p>

<p align="center">
  <img src="assets/banner.svg" alt="Quanav — GPS-free navigation for drones and light aircraft on low-cost sensors and open magnetic maps" width="100%">
</p>

<p align="center">
  <a href="https://github.com/monxley/quanav/actions/workflows/ci.yml"><img src="https://github.com/monxley/quanav/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-1B2A4A" alt="Python 3.11–3.13">
  <img src="https://img.shields.io/badge/license-Apache--2.0-1F4D3A" alt="Apache-2.0">
  <img src="https://img.shields.io/badge/ArduPilot%20%7C%20PX4-log%20readers-1B2A4A" alt="ArduPilot and PX4 log readers">
  <img src="https://img.shields.io/badge/maps-EMAG2v3%20loader-1F4D3A" alt="EMAG2v3 loader">
</p>

**GPS-free navigation for drones and light aircraft on low-cost sensors and open magnetic maps — benchmarked against simulated quantum sensors.**

Quantum sensors are the reference; this project measures how close low-cost hardware can get.

<p align="center">
  <img src="assets/error_vs_time.svg" alt="Simulated horizontal error after GNSS loss: low-cost MEMS without correction, low-cost MEMS with magnetic-map correction, simulated quantum IMU reference" width="92%">
  <br><sub><b>Simulated.</b> Light aircraft on a survey pattern, 30-minute GNSS outage, 30 Monte Carlo runs over a synthetic anomaly map. Median line, band to the 90th percentile. Not flight data.</sub>
</p>

| What this is | What this isn't |
|---|---|
| A Python simulator that compares a low-cost MEMS IMU with and without magnetic-anomaly map matching against a **simulated quantum IMU** reference | A navigation product, a certified avionics component, or anything you should fly with |
| A pluggable sensor interface plus readers for real **ArduPilot** (`.bin`) and **PX4** (`.ulg`) logs, so you can characterise your own hardware | A claim of real-world accuracy: every error figure here comes from simulation |
| A starting point for drone makers, integrators, the ArduPilot/PX4 community, light aviation and universities to test GNSS-backup ideas cheaply | A replacement for GNSS: the goal is an extra layer next to GNSS, not instead of it |

## Hardware reference (public prices)

The cheapest way to try the idea on real data: a flight controller you may already have, an external magnetometer and a Raspberry Pi as companion computer. Prices are list prices from the linked shop pages, checked on **2026-12-08**, in USD, before shipping and taxes. A dash means there is no public price we could verify.

| Part | Role | Example | Public price | Source |
|---|---|---|---|---|
| Flight controller (option A) | IMU, logging, ArduPilot/PX4 | Matek H743-WING V3 | $130.99 | [RaceDayQuads](https://www.racedayquads.com/products/matek-h743-wing-v3-flight-controller) |
| Flight controller (option B) | IMU, logging, PX4/ArduPilot | Holybro Pixhawk 6C (plastic, no power module) | $199.00 | [Holybro](https://holybro.com/products/pixhawk-6c) |
| External magnetometer | Map matching, heading | Holybro DroneCAN RM3100 | $65.99 | [Holybro](https://holybro.com/products/dronecan-rm3100-compass) |
| Companion computer | Runs Quanav next to the autopilot | Raspberry Pi Zero 2 W | $19.05 (out of stock when checked) | [Adafruit](https://www.adafruit.com/product/5291) |
| Bench IMU (DIY) | Desk experiments without a flight controller | ICM-20948 breakout | $19.95 | [Adafruit](https://www.adafruit.com/product/4554) |
| Bench magnetometer (DIY) | Desk experiments | MMC5983MA breakout | $18.50 | [SparkFun](https://www.sparkfun.com/sparkfun-micro-magnetometer-mmc5983ma-qwiic.html) |
| Quantum magnetometer / quantum IMU | Reference only (simulated here) | e.g. commercial cold-atom or quantum MagNav units | — | no public price |

Totals from the rows above (same caveats): **option A** Matek + RM3100 + Pi Zero 2 W = **$216.03**; **option B** Pixhawk 6C + RM3100 + Pi Zero 2 W = **$284.04**; **DIY bench kit** Pi Zero 2 W + ICM-20948 + MMC5983MA = **$57.50**. Cables, GNSS module, airframe and power are not included.

> The simulated MEMS profile uses the ICM-20948 datasheet. Flight controllers carry other IMUs (the Matek H743-WING V3 page lists ICM-42688-P / ICM-42605), so measure your own board with `quanav log-summary --fit` before trusting any profile.

## Quick start

```bash
git clone https://github.com/monxley/quanav && cd quanav
python -m venv .venv && . .venv/bin/activate
pip install -e ".[logs]"          # numpy, matplotlib (+ pymavlink, pyulog for real logs)

quanav simulate --scenario examples/light_aircraft_survey.toml --out results/aircraft --gif
quanav simulate --scenario examples/drone_agro_mapping.toml   --out results/drone
quanav replay results/demo.qnav.npz --write-synthetic --scenario calibrated-home --out results/replay
quanav profiles                   # every sensor number and where it comes from
quanav log-summary my_flight.bin --fit   # ArduPilot DataFlash, or a PX4 .ulg
```

`simulate` prints a table, writes `error_vs_time.svg/png`, `trajectory.svg/png`, an optional animated GIF (`--gif`) and a `summary.json` with `"simulated": true`.

## Results (simulated)

Same seeds as in `examples/`, reproducible with the commands above.

Median horizontal error at the end of the GNSS outage, 30 Monte Carlo runs per scenario.
**v0.2 uses realistic map parameters** from the team's physics review: synthetic map tuned to
EMAG2v3 at 4 km altitude (σ 260 nT, median gradient ≈ 14 nT/km), a spatially correlated map error
of 95 nT (EMAG2v3 per-cell error over Russia, correlation length 15 km, assumption) and a temporal
offset random walk of 0.2 nT/√s (quiet day). v0.1 used an optimistic synthetic map (100 nT, 3 km)
and a constant 10 nT map error.

| Scenario | Outage | Profile | v0.1 (optimistic) | v0.2 (realistic map) |
|---|---|---|---|---|
| Light aircraft, survey pattern, 55 m/s | 30 min | MEMS (ICM-20948), no correction | 866 | 866 |
| | | MEMS + magnetic map (RM3100) | 49 | 788 |
| | | Simulated quantum IMU (reference) | 102 | 102 |
| Fixed-wing mapping drone, 20 m/s | 20 min | MEMS (ICM-20948), no correction | 311 | 311 |
| | | MEMS + magnetic map (RM3100) | 105 | 176 |
| | | Simulated quantum IMU (reference) | 73 | 73 |

What changed with the realistic map:

- **Light aircraft, 30 min:** the advantage of MEMS + magnetic map over MEMS alone went from
  ≈ 17× to ≈ **1.1×** by median at 30 min. The map correction still helps in the middle of the outage
  (309 → 135 at 10 min, 510 → 270 at 15 min) and in the 90th percentile at 30 min (2405 → 1589),
  but by the end of the outage the two median curves meet again (see plot).
- **Mapping drone, 20 min:** ≈ 3× became ≈ **1.8×** (311 → 176).
- **Simulated quantum IMU reference** is now well ahead of MEMS + magnetic map in both scenarios
  (102 vs 788 for the aircraft, 73 vs 176 for the drone).
- With a geomagnetic-storm preset (offset random walk 1.0 nT/√s) the drone result is 187 instead of 176.

In short: with a global map like EMAG2 at 4 km altitude, an EKF on low-cost sensors gives only a
modest correction, and the gap to the simulated quantum reference is large. Better maps
(regional aeromagnetic surveys) and a multi-modal filter are the next things to test.

<details>
<summary>Drone scenario plot and one trajectory</summary>
<p align="center">
  <img src="assets/drone_error_vs_time.svg" alt="Simulated drone scenario" width="88%"><br>
  <img src="assets/trajectory.svg" alt="One simulated run over a synthetic anomaly map" width="62%">
</p>
</details>

These numbers depend on modelling assumptions listed in [docs/model.md](docs/model.md): a synthetic map tuned to EMAG2v3 at 4 km, a spatially correlated 95 nT map error, perfect platform compensation (no aircraft field), roll/pitch held by the autopilot, and a single-Gaussian EKF that cannot represent a multi-modal posterior. Read them as "where the idea is worth testing", not as performance.

## v0.3 navigation stack (simulated)

The planar map-matching EKF remains the baseline. v0.3 adds a local tracker and the tools around it:

1. **Right-invariant EKF on \(SE_2(3)\)** (`quanav.riekf`) — rotation, velocity and position on the Lie group, plus gyro/accel bias and heading-drift bias \(b_\psi\). The process Jacobian of the bias-free error is independent of the estimated trajectory, which is why the filter stays consistent where a Euclidean EKF diverges.
2. **90° home calibration leg** (`quanav.heading_cal`) — a short transverse leg near takeoff. Magnetometer heading alone has rank-1 observability of \((\psi, b_\psi)\); the second heading makes \(b_\psi\) observable.
3. **Robust pose-graph loop closure** (`quanav.posegraph`) — Mahalanobis \(\chi^2\) gate against loop noise plus accumulated odometry covariance, then Huber or Cauchy M-estimators.
4. **TT recovery** (`quanav.recovery`) — when local RI-EKF confidence drops, the existing tensor-train grid filter is the multimodal relocalization detector.
5. **`quanav replay <log>`** — deterministic replay with ATE, RPE and NEES in JSON and Markdown. CI regenerates a synthetic log and checks the reports.

Math and the simulation protocol: [docs/riekf.md](docs/riekf.md).

| Benchmark (simulated) | Result |
|---|---|
| RI-EKF normalised NEES (target 1.0), 16-run consistency MC | 0.74 |
| Euclidean EKF normalised NEES, same measurements | \(1.3\times 10^3\) |
| Mag-only observability rank of \((\psi, b_\psi)\) | 1 |
| \(b_\psi\) error, single heading → after 90° leg | 5.25° → 0.50° |
| Far-point error, single heading → after 90° leg | 47.2 m → 6.4 m |
| Pose-graph RMSE, false loops gated (Huber) | 5.33 m → 1.63 m |
| `quanav replay` ATE / RPE, calibrated-home seed 5 | 0.43 m / 0.30 m |

## How it works

```mermaid
flowchart LR
    subgraph Sensors["Pluggable sensors (quanav.sensors)"]
        IMU["IMUSensor<br/>MEMS · simulated quantum · log replay"]
        MAG["MagnetometerSensor<br/>RM3100 · MMC5983MA · your own"]
    end
    subgraph Maps["Anomaly maps (quanav.maps)"]
        SYN["synthetic_map()"]
        EMAG["load_emag2_csv()<br/>NOAA EMAG2v3"]
    end
    LOGS["ArduPilot .bin / PX4 .ulg<br/>(quanav.logs)"] --> FIT["fit-noise → IMUSpec / MagSpec"]
    FIT --> IMU
    TRAJ["Trajectory<br/>survey pattern"] --> IMU
    TRAJ --> MAG
    IMU --> INS["Strapdown dead reckoning<br/>midpoint attitude"]
    INS --> EKF["EKF map matching<br/>state: p, v, accel bias, mag offset"]
    MAG --> EKF
    SYN --> EKF
    EMAG --> EKF
    EKF --> MC["Monte Carlo<br/>3 profiles"]
    MC --> OUT["plots · summary.json"]
```

**Three profiles** are compared on the same trajectory:

1. **Low-cost MEMS, no correction** — ICM-20948 noise densities from the datasheet, bias numbers as stated assumptions.
2. **Low-cost MEMS + magnetic map** — the same IMU, RM3100 noise from the Holybro spec, compass heading, EKF map matching once per second.
3. **Simulated quantum IMU (reference)** — cold-atom accelerometer and gyroscope numbers from published lab experiments, no map.

**Bring your own hardware.** Subclass `IMUSensor` or `MagnetometerSensor`, or describe a part with `IMUSpec` / `MagSpec`:

```python
from quanav.sensors import IMUSpec, NoiseIMU, DEG, UG

my_imu = NoiseIMU(IMUSpec(
    name="My board IMU",
    gyro_arw_rad_rthz=0.0028 * DEG,     # from your datasheet or `quanav log-summary --fit`
    gyro_bias_rad_s=10 * DEG / 3600,
    accel_vrw_ms2_rthz=70 * UG,
    accel_bias_ms2=60 * UG,
    sources={"gyro_arw": "link to datasheet", "gyro_bias": "assumption"},
))
```

When quantum sensors get cheaper, they plug in through the same interface: a quantum magnetometer is just another `MagnetometerSensor` with lower noise.

**Intended real-hardware path:** ArduPilot or PX4 flight controller + external RM3100 + Raspberry Pi companion computer. Today Quanav reads the logs offline (`IMU`/`MAG` in ArduPilot DataFlash, `sensor_combined`/`vehicle_magnetometer` in PX4 ULog); live MAVLink streaming is on the [roadmap](docs/roadmap.md). Setup notes: [docs/hardware.md](docs/hardware.md).

## The physics, briefly

**Why inertial navigation drifts.** With an accelerometer bias $b_a$ and an initial velocity error $\delta v_0$, the horizontal position error grows roughly as

$$\delta p(t) \approx \delta v_0\, t + \tfrac{1}{2} b_a t^2,$$

and white sensor noise with density $N$ becomes a per-sample standard deviation $\sigma = N/\sqrt{\Delta t}$. A yaw error $\delta\psi$ rotates every measured acceleration, so turns inject velocity error $\approx |a|\,\delta\psi\,\Delta t$. The course material behind this project puts it simply: inertial navigation needs no satellites, but small errors accumulate over time [[QTM-121]](#sources).

**Why cold atoms help.** In a light-pulse atom interferometer the phase depends on acceleration as

$$\Delta\phi = k_{\text{eff}}\, a\, T^2,$$

where $k_{\text{eff}}$ is the effective wave number of the laser pulses and $T$ the time between them [[Kasevich & Chu 1991]](#sources). The atoms themselves are the reference, so long-term bias is very small: a hybrid classical/quantum accelerometer tracked the classical bias to 0.89 µg RMS in a simulated harsh environment [[Cheiney 2018]](#sources), and an interleaved cold-atom gyroscope reached 3×10⁻¹⁰ rad/s stability [[Savoie 2018]](#sources). These are laboratory figures; the simulated quantum profile uses them as an upper bound.

**Why a magnetic map helps.** The Earth's crust adds a position-dependent anomaly $m(\mathbf{p})$ to the main field. A scalar magnetometer measures

$$z = m(\mathbf{p}) + b_m + v,$$

with $b_m$ a slowly varying offset (diurnal variation, map datum, residual aircraft field) and $v$ sensor noise [[Canciani & Raquet 2017]](#sources). The EKF linearises with $H = [\partial m/\partial N,\ \partial m/\partial E,\ 0,0,0,0,\ 1]$, so position becomes observable wherever the map has gradient. That is why open maps such as EMAG2v3 matter, and why their resolution (2 arc-minutes, about 4 km altitude) limits low and slow flights.

**Where the field stands.** In February 2025 Q-CTRL flew a quantum-magnetometer MagNav system on a Cessna 208B for over 6,700 km and reported up to ~46× lower final positioning error than a strategic-grade INS [[Q-CTRL 2025]](#sources). EASA has reported growing GNSS jamming and spoofing affecting civil aviation since February 2022 [[EASA SIB 2022-02]](#sources). Most quantum navigation systems are still in trials, and the realistic outcome is quantum navigation **added alongside other methods in layered systems, not a full replacement for GPS** [[QTM-121]](#sources). Quanav takes the same position.

## Algorithms and the ground-side quantum module

The EKF in this repository is the baseline. Design notes for the next filters live in [docs/algorithms/](docs/algorithms/README.md) (start with `FINAL-variants.md`): (1) a tensor-train (TT) grid filter over (N, E, heading error, offset) plus a Kalman filter, (2) Viterbi/TERCOM profile matching over a 20-50 km profile, gated by the Cramer-Rao bound (CRLB), (3) optionally magnetic field plus terrain. Variant (1) now exists as a simulation: `quanav.tensor` (TT grid filter over along-track, cross-track, heading error and flow scale, with a dense-grid reference, an EKF and a particle filter) and `quanav teach-repeat`, a teach-and-repeat Monte Carlo with loop closures on the own teach pass only. Result (50 runs per scenario, simulated): the TT filter is the best calibrated (95 % HPD coverage 92–96 %) but **not more accurate than the EKF** in this scenario; the main failure is losing the thermal footprint during long outages, which a 0.15° north-seeker removes. Details and limitations: [docs/tt-filter.md](docs/tt-filter.md). Raspberry Pi timings are **not yet measured** (x86 VM only).

`quanav.quantum` is a **ground-side benchmark, not used on board, with no quantum advantage**: Grover over the residual (Qiskit Aer) against a classical scan, and QAOA against simulated annealing and exact Viterbi on a position chain. Qiskit is an optional extra (`pip install 'quanav[quantum]'`); without it everything else works. Real runs of 08.12.2026: Aer reproduces Grover's theoretical success probability (0.96 to 0.997) but needs 1260 to 69264 CNOTs against a scan of 64 to 1024 evaluations, and QAOA (p = 2, 12 qubits) puts 0.06 to 0.23 % of its probability on the optimum that Viterbi finds exactly in 256 operations. Tables and caveats: [docs/quantum/](docs/quantum/README.md).

## Roadmap

- **v0.3:** RI-EKF on \(SE_2(3)\) with \(b_\psi\), 90° home calibration, robust loop closure, TT recovery detector, and `quanav replay` ATE/RPE/NEES (simulation). Still planned: Viterbi-based position fix, real EMAG2v3 windows with a download script.
- **Not yet measured:** runtime on a Raspberry Pi; a bench with a real RM3100. Every sensor profile of a real device stays a datasheet-based simulation until logs are contributed.
- Longer list: [docs/roadmap.md](docs/roadmap.md).

## Limitations and disclaimer

- **Simulation only.** No figure in this repository is a flight measurement.
- **Planar model.** North/east position and yaw; roll and pitch are assumed to come from the autopilot's AHRS. No Schuler loop, no vertical channel, no wind.
- **Idealised magnetics.** The aircraft's own magnetic field is assumed already compensated (real systems need Tolles–Lawson style calibration or learned compensation, see MagNav.jl). The synthetic map is a Gaussian random field, not real geology.
- **EKF can lose lock** in flat or repetitive regions of a map; a particle filter is on the roadmap.
- **Maps are not navigation products.** NOAA marks EMAG2v3 "Not to be used for navigation". WDMAM 2.0 is CC BY-NC 4.0 (non-commercial only). The DAF-MIT flight data is under a non-commercial research data agreement.
- **Not certified for flight use.** Do not use this software to navigate any aircraft. Provided "as is" under Apache-2.0, without warranty.

## Open data and code worth knowing

| Resource | What | Licence / terms |
|---|---|---|
| [EMAG2v3](https://www.ncei.noaa.gov/products/earth-magnetic-model-anomaly-grid-2) (NOAA NCEI) | Global anomaly grid, 2 arc-min, sea level and 4 km | US Government work, not subject to US copyright; "not to be used for navigation"; cite DOI [10.7289/V5H70CVX](https://doi.org/10.7289/V5H70CVX) |
| [WDMAM 2.0](https://www.wdmam.org/download.php) | World Digital Magnetic Anomaly Map | [CC BY-NC 4.0](https://doi.org/10.18715/wdmam.2.0) |
| [MagNav.jl](https://github.com/MIT-AI-Accelerator/MagNav.jl) (DAF-MIT AI Accelerator) | Julia toolkit: compensation, mapping, navigation | Public domain (17 U.S.C. 105) + MIT-style notice |
| [DAF-MIT open flight data](https://doi.org/10.5281/zenodo.4271803) | Real aeromagnetic flight data for the MagNav challenge | Data Sharing Agreement: non-profit research, education or US Government use |

## Sources

- **[QTM-121]** Life in AI World, *Quantum Sensing and Metrology*, chapters 3–5, esp. "Navigation Without GPS". <https://lifeinaiworld.com/courses/qtm-121-quantum-sensing-and-metrology>
- **[Kasevich & Chu 1991]** M. Kasevich, S. Chu, "Atomic interferometry using stimulated Raman transitions", *Phys. Rev. Lett.* 67, 181. <https://doi.org/10.1103/PhysRevLett.67.181>
- **[Cheiney 2018]** P. Cheiney et al., "Navigation-compatible hybrid quantum accelerometer using a Kalman filter", *Phys. Rev. Applied* 10, 034030. <https://doi.org/10.1103/PhysRevApplied.10.034030> · <https://arxiv.org/abs/1805.06198>
- **[Savoie 2018]** D. Savoie et al., "Interleaved atom interferometry for high-sensitivity inertial measurements", *Science Advances* 4, eaau7948. <https://www.science.org/doi/10.1126/sciadv.aau7948>
- **[Canciani & Raquet 2017]** A. Canciani, J. Raquet, "Airborne Magnetic Anomaly Navigation", *IEEE TAES* 53(1), 67–80. <https://doi.org/10.1109/TAES.2017.2649238>
- **[Gnadt 2020]** A. Gnadt et al., "Signal Enhancement for Magnetic Navigation Challenge Problem". <https://doi.org/10.48550/arXiv.2007.12158>
- **[Q-CTRL 2025]** "Quantum-assured magnetic navigation achieves positioning accuracy better than a strategic-grade INS in airborne and ground-based field trials". <https://arxiv.org/abs/2504.08167>
- **[EASA SIB 2022-02]** EASA Safety Information Bulletin 2022-02R3 (5 July 2024), GNSS outage and alterations; superseded by R4 (2026). <https://ad.easa.europa.eu/ad/2022-02R4>
- **Datasheets:** TDK ICM-20948 DS-000189 v1.3 (gyro 0.015 °/s/√Hz, accel 230 µg/√Hz) · MEMSIC MMC5983MA Rev A (0.4 mG RMS) · [Holybro RM3100](https://holybro.com/products/dronecan-rm3100-compass) (15 nT at 200 cycle counts) · [VectorNav IMU grades](https://www.vectornav.com/resources/inertial-navigation-primer/theory-of-operation/theory-inertial)

Full list with notes: [docs/sources.md](docs/sources.md).

## По-русски коротко

**Quanav** — открытый исследовательский прототип: навигация без GPS для дронов и малой авиации на дешёвых датчиках и открытых магнитных картах. Мы сравниваем три профиля: дешёвый MEMS без коррекции, тот же MEMS с привязкой к карте магнитных аномалий (EKF) и **симулированный квантовый IMU** как эталон точности. Квантовые датчики здесь — планка, а не товар: проект измеряет, насколько близко к ней подходит недорогое железо. Есть чтение настоящих логов ArduPilot (`.bin`) и PX4 (`.ulg`), подключаемый интерфейс датчиков и загрузчик карты EMAG2v3. Все цифры ошибок получены **в симуляции**. С реалистичными параметрами EMAG2v3 на высоте 4 км (ошибка карты 95 нТл, пространственно коррелированная) преимущество «MEMS + карта» по медиане в конце отказа GNSS почти пропало для самолёта (≈1,1× вместо ≈17×) и уменьшилось для дрона (≈1,8× вместо ≈3×), а симулированный квантовый эталон заметно впереди. Это не сертифицированная авионика, летать по ней нельзя. Наша позиция: это слой рядом с GNSS, а не замена.

В v0.3 добавлены правоинвариантный фильтр на \(SE_2(3)\) с оценкой дрейфа курса \(b_\psi\), калибровочный галс 90° у дома, устойчивое замыкание петель и команда `quanav replay` с ATE/RPE/NEES. Все новые цифры тоже получены **в симуляции**. Полное описание на русском: [README.ru.md](README.ru.md).

Квантовые сертификаты автора: [Author's quantum credentials](#authors-quantum-credentials).

## Use it in your project

**EN.** Building a drone, a survey platform or a research rig and want to test GNSS-backup ideas on your own sensors? I can help adapt Quanav to your IMU, magnetometer and flight controller (ArduPilot or PX4), read your logs and set up the companion-computer side. Contact: **<https://borisoff.moscow>** · or open an [issue](https://github.com/monxley/quanav/issues).

**RU.** Делаете дрон, платформу для съёмки или исследовательский стенд и хотите проверить резервную навигацию на своих датчиках? Помогу адаптировать Quanav под ваши IMU, магнитометр и полётник (ArduPilot или PX4), разобрать логи и настроить компаньон-компьютер. Связь: **<https://borisoff.moscow>** · или [Issues](https://github.com/monxley/quanav/issues).

## Author

**Davyd Borisov** — developer and automation engineer, brand Borisoff · <https://borisoff.moscow> · GitHub [@monxley](https://github.com/monxley)

Quantum credentials: see [Author's quantum credentials](#authors-quantum-credentials).

## Author's quantum credentials

| Credential | Issued by | Date | Link |
|---|---|---|---|
| Using a Quantum Computer | IBM (Credly) | 6 Dec 2026 | [Credly badge](https://www.credly.com/badges/2fe8aa0b-32a2-4f7e-9dc8-752efb6291a6) |
| Quantum Enigmas | IBM SkillsBuild with Université de Sherbrooke (Credly) | 6 Dec 2026 | [Credly badge](https://www.credly.com/badges/6d4ebe25-6d27-46c2-8124-cfae7016db8b) |
| Transitioning to Quantum-Safe Cryptography on IBM Z (Foundational) | IBM (Credly) | 28 Jun 2026 | [Credly badge](https://www.credly.com/badges/381abfbb-ebf3-4d71-a9d8-3ec25ec76dae) |
| QTM-121 Quantum Sensing and Metrology | Life in AI World, certificate of completion (non-academic) | 6 Dec 2026 | [certificate](https://lifeinaiworld.com/certificate/LAIW-2026-F7AAD91CAA7F42BFAA6EC8E87B35208C) |

Credly profile: <https://www.credly.com/users/davyd-borisov>

## Real-World Usage Examples

All runs are simulated and deterministic. The synthetic logs below use the default seed `5`.

### 1. Replay a trajectory with the 90° calibration leg (RI-EKF)

`calibrated-home` is the synthetic scenario that includes the short transverse leg near takeoff, which makes the heading-drift bias (b_\psi) observable. `--write-synthetic` creates the log first, then replays it:

```sh
quanav replay results/demo.qnav.npz --write-synthetic --scenario calibrated-home --out results/replay
```

```text
wrote results/demo.qnav.npz
Quanav 0.3.0 — replay 'calibrated-home' filter=riekf (SIMULATED)
ATE RMSE, m     0.4251
RPE trans, m    0.3031
NEES / dim      3.3861   (target 1.0)
final err, m    4.3953
wrote results/replay/report.json
wrote results/replay/report.md
```

### 2. Compare with the same log flown without the calibration leg

`straight-home` keeps one heading, so (b_\psi) stays weakly observable:

```sh
quanav replay results/straight.qnav.npz --write-synthetic --scenario straight-home --out results/straight
```

```text
wrote results/straight.qnav.npz
Quanav 0.3.0 — replay 'straight-home' filter=riekf (SIMULATED)
ATE RMSE, m     1.1398
RPE trans, m    1.6823
NEES / dim      3.7961   (target 1.0)
final err, m    4.7006
wrote results/straight/report.json
wrote results/straight/report.md
```

And the Euclidean baseline on the calibrated log:

```sh
quanav replay results/demo.qnav.npz --filter euclidean --out results/replay-eucl
```

```text
Quanav 0.3.0 — replay 'calibrated-home' filter=euclidean (SIMULATED)
ATE RMSE, m     1102.9381
RPE trans, m    72.1501
NEES / dim      16767.6719   (target 1.0)
final err, m    4022.5141
```

| Replay (seed 5) | ATE RMSE, m | RPE trans, m | NEES / dim | Final error, m |
|---|---|---|---|---|
| `calibrated-home`, `riekf` | 0.4251 | 0.3031 | 3.3861 | 4.3953 |
| `straight-home`, `riekf` | 1.1398 | 1.6823 | 3.7961 | 4.7006 |
| `calibrated-home`, `euclidean` | 1102.9381 | 72.1501 | 16767.6719 | 4022.5141 |

### 3. Read the deterministic JSON and Markdown reports

`results/replay/report.json`:

```json
{
  "ate": {"aligned": true, "max_m": 2.057574279774695, "mean_m": 0.37913619993855463, "median_m": 0.365311663801324, "n": 1613, "rmse_m": 0.4251062708377182},
  "bpsi_hat_deg": 3.3309484499141133,
  "filter": "riekf",
  "final_pos_err_m": 4.395324589371091,
  "log": "results/demo.qnav.npz",
  "nees": {"mean": 3.3860721337081774, "median": 2.066604290497503, "n": 1612, "p90": 8.15858791574752, "target": 1.0},
  "recovery_triggers": 0,
  "rejected": 1,
  "rpe": {"delta_steps": 20, "n": 1593, "rot_mean_deg": 0.03199896734916427, "rot_rmse_deg": 0.0507101322245967, "trans_mean_m": 0.24738034014841873, "trans_median_m": 0.22347189306522053, "trans_rmse_m": 0.30307010001272},
  "scenario": "calibrated-home",
  "seed": 5,
  "simulated": true,
  "updates": 3224
}
```

`results/replay/report.md`:

```markdown
# Quanav replay report (SIMULATED)

- log: `results/demo.qnav.npz`
- scenario: `calibrated-home`  seed: `5`  filter: `riekf`

| metric | value |
|---|---|
| ATE RMSE, m | 0.4251 |
| ATE median, m | 0.3653 |
| RPE trans RMSE, m | 0.3031 |
| NEES / dim (target 1.0) | 3.3861 |
| NEES median | 2.0666 |
| final horizontal error, m | 4.3953 |
| heading-bias estimate, deg | 3.3309 |
```

Re-running the same command on the same log reproduces the same report byte for byte. `--seed` changes the synthetic log.


## License

Apache-2.0, see [LICENSE](LICENSE). Cite via [CITATION.cff](CITATION.cff). Contributions welcome: [CONTRIBUTING.md](CONTRIBUTING.md).
