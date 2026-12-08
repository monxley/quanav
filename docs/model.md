# Simulation model and assumptions

Everything in Quanav is **simulated**. This page lists every modelling choice so you can
challenge it.

## Frames and units

- Planar navigation: north/east position, velocity and yaw. Yaw 0 = north, positive towards east.
- Body frame: forward, right. SI units; magnetic values in nT.
- Roll and pitch are assumed to be held by the autopilot's AHRS. Tilt-induced gravity leakage,
  the Schuler loop and the vertical channel are **not** modelled.

## Trajectory

`quanav.trajectory.survey_pattern`: constant-speed lawn-mower pattern (straight legs + 180° turns),
typical of agricultural, inspection and mapping flights. Truth position is integrated with the
trapezoid rule; the navigator uses midpoint attitude, so a perfect IMU reproduces the truth to
within a few metres over 5 minutes (unit test `test_perfect_imu_dead_reckoning_has_tiny_error`).

## Sensors

| Parameter | MEMS profile | Simulated quantum IMU | Source |
|---|---|---|---|
| Gyro white noise | 0.015 °/s/√Hz | 3×10⁻⁸ rad/s/√Hz | ICM-20948 DS-000189 v1.3 · Savoie 2018 |
| Gyro bias instability | 20 °/h | 3×10⁻¹⁰ rad/s | **assumption** (no datasheet value) · Savoie 2018 |
| Accel white noise | 230 µg/√Hz | 3.2 µg/√Hz | ICM-20948 DS-000189 v1.3 · Cheiney 2018 |
| Accel bias | 100 µg | 0.89 µg | **assumption** · Cheiney 2018 (bias tracking error) |
| Bias correlation time | 600 s | 3600 s | **assumption** |
| Yaw error at GNSS loss | 0.5° | 0.01° | **assumption** |
| Initial position / velocity error | 3 m / 0.05 m/s per axis | same | **assumption** (GNSS-quality hand-over) |

Bias is a first-order Gauss–Markov process with the listed 1σ and correlation time, started
from a random turn-on value with the same σ.

| Magnetometer | White noise | Source |
|---|---|---|
| PNI RM3100 (Holybro DroneCAN) | 15 nT | Holybro product page, 200 cycle counts |
| MEMSIC MMC5983MA | 40 nT (0.4 mG) | MMC5983MA datasheet Rev A |

Additional IMU profiles from the physics review (section 1.1): ICM-42688-P (gyro 0.0028 °/s/√Hz,
accel 65 µg/√Hz X/Y) and BMI088 (gyro 0.014 °/s/√Hz, accel 160 µg/√Hz X/Y at ±3 g). Neither datasheet
gives a bias instability, so the bias values are the same **assumptions** as for the ICM-20948
(20 °/h, 100 µg). Select with `imu = "icm42688p"` or `imu = "bmi088"` in a scenario.
Magnetometer QMC5883L: field resolution 2 mG = 200 nT (datasheet Rev B).

The MagNav profile also uses compass heading (1° σ, MMC5983MA "heading accuracy 1.0° typical")
blended into yaw with a 20 s complementary filter.

## Map

`synthetic_map`: Gaussian random field with a Gaussian spectrum. Since v0.2 the defaults are tuned
to EMAG2v3 **at 4 km altitude** (UpCont) over the Urals: σ = 260 nT (Ekaterinburg window 262 nT) and
`corr_len_m` = 22 km, which gives a median |∇B| ≈ 14 nT/km (EMAG2v3: 13.5–22.4 nT/km over four
Russian windows) and a 1/e autocorrelation length ≈ 31 km. The v0.1 defaults (100 nT, 3 km) were
much more informative than the real global grid. UpCont cannot be continued down to flight
altitude: downward continuation amplifies noise, so low flights see short wavelengths that the
global grid does not contain.

**Map error.** Each Monte Carlo run draws a spatially correlated map-error field with
σ = `map_error_nt` (default 95 nT, the EMAG2v3 per-cell error estimate over Russia) and
`map_error_corr_len_m` = 15 km (**assumption**: the physics review gives 10–20 km; the actual
correlation length of EMAG2 errors was not found). The same error field is shared by all profiles
in a run. In v0.1 the map error was a constant 10 nT offset.

**Temporal offset.** A random walk with 0.2 nT/√s (quiet day, Sq ≈ 30 nT over 6 h) is added to the
measurements and used as the process noise of the offset state. `offset_preset = "storm"` selects
1.0 nT/√s (K = 5, ≈ 120 nT over 3 h gives ≈ 1.15).

`load_emag2_csv`: reads a lat/lon window from the NOAA EMAG2v3 CSV (columns per
`EMAG2_readme.txt`: i, j, LON, LAT, SeaLevel, UpCont, Code, Error) and converts it to a local
north/east grid (equirectangular, fine for windows of about a degree). The column is UpCont (4 km).

`load_emag2_csv`: reads a lat/lon window from the NOAA EMAG2v3 CSV (columns per
`EMAG2_readme.txt`: i, j, LON, LAT, SeaLevel, UpCont, Code, Error) and converts it to a local
north/east grid (equirectangular, fine for windows of about a degree).

## Filter

EKF, state `[pN, pE, vN, vE, b_fwd, b_right, m_off]`. Prediction from measured specific force
rotated with the current yaw; map update once per `mag_period_s` with
`H = [∂m/∂N, ∂m/∂E, 0, 0, 0, 0, 1]`, measurement variance = sensor² + map², Joseph-form update,
4σ innovation gate. Same code runs for all profiles; profiles without a magnetometer simply
receive no updates.

## Not modelled (yet)

Aircraft magnetic interference and its compensation, diurnal field variation as a time series,
altitude dependence of the anomaly field, wind and airspeed aiding, barometer, terrain, multi-modal
ambiguity (particle filter), real EMAG2 example in CI.
