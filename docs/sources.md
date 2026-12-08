# Sources and licence notes

Checked 2026-12-08.

## Papers

- Kasevich, M., Chu, S. (1991). Atomic interferometry using stimulated Raman transitions. *PRL* 67, 181–184. https://doi.org/10.1103/PhysRevLett.67.181 — interferometer phase Δφ = k_eff·a·T².
- Cheiney, P. et al. (2018). Navigation-compatible hybrid quantum accelerometer using a Kalman filter. *Phys. Rev. Applied* 10, 034030. https://doi.org/10.1103/PhysRevApplied.10.034030 — 0.89 µg RMS bias tracking error, 3.2 µg/√Hz AI sensitivity, 10 ng after 4×10⁴ s.
- Savoie, D. et al. (2018). Interleaved atom interferometry for high-sensitivity inertial measurements. *Sci. Adv.* 4, eaau7948. https://www.science.org/doi/10.1126/sciadv.aau7948 — 3×10⁻⁸ rad/s/√Hz, 3×10⁻¹⁰ rad/s stability.
- Canciani, A., Raquet, J. (2017). Airborne Magnetic Anomaly Navigation. *IEEE TAES* 53(1), 67–80. https://doi.org/10.1109/TAES.2017.2649238 — particle filter, measurement model with temporal variation, flight test with a 13 m DRMS "best case".
- Gnadt, A. et al. Signal Enhancement for Magnetic Navigation Challenge Problem. https://doi.org/10.48550/arXiv.2007.12158
- Q-CTRL (2025). Quantum-assured magnetic navigation achieves positioning accuracy better than a strategic-grade INS in airborne and ground-based field trials. https://arxiv.org/abs/2504.08167 — Cessna 208B, >6,700 km, up to ~46× lower error than the INS.

## Aviation context

- EASA SIB 2022-02R3 (5 July 2024), GNSS Outage and Alterations Leading to CNS Degradation: https://ad.easa.europa.eu/blob/EASA_SIB_2022_02_R3.pdf/SIB_2022-02R3_1 — superseded by 2022-02R4 (issued 3 July 2026, corrected 22 July 2026): https://ad.easa.europa.eu/ad/2022-02R4

## Course material

- Life in AI World, QTM-121 Quantum Sensing and Metrology: https://lifeinaiworld.com/courses/qtm-121-quantum-sensing-and-metrology — chapter 3 (OPM, NV centres, SQUID), chapter 4 (cold-atom gravimeters and accelerometers), chapter 5 (Navigation Without GPS: INS drift, cold-atom IMU, crustal-field MagNav, optical clocks, trials by Q-CTRL and Infleqtion, "layered systems, not a replacement for GPS").

## Data and code licences

| Resource | Terms |
|---|---|
| EMAG2v3, NOAA NCEI, https://www.ncei.noaa.gov/products/earth-magnetic-model-anomaly-grid-2 | "Not subject to copyright protection within the United States"; "Not to be used for navigation"; cite Meyer, Saltus, Chulliat (2017), https://doi.org/10.7289/V5H70CVX |
| WDMAM 2.0, https://www.wdmam.org | CC BY-NC 4.0 (https://doi.org/10.18715/wdmam.2.0) |
| MagNav.jl, https://github.com/MIT-AI-Accelerator/MagNav.jl | Public domain under 17 U.S.C. 105 with an MIT-style permission notice (LICENSE.md) |
| DAF-MIT AIA open flight data, https://doi.org/10.5281/zenodo.4271803 | Data Sharing Agreement: limited licence for non-profit research, non-profit education or US Government purposes |

## Datasheets and prices

- TDK ICM-20948 datasheet DS-000189 v1.3 (copy linked from the Adafruit product page): gyro noise spectral density 0.015 dps/√Hz, accel 230 µg/√Hz.
- MEMSIC MMC5983MA datasheet Rev A (SparkFun CDN): 0.4 mG total RMS noise at BW=00, heading accuracy 1.0° typical.
- Holybro DroneCAN RM3100: https://holybro.com/products/dronecan-rm3100-compass — 15 nT noise at 200 cycle counts, $65.99.
- Holybro Pixhawk 6C: https://holybro.com/products/pixhawk-6c — $199.00 (plastic, no power module).
- RaceDayQuads Matek H743-WING V3: https://www.racedayquads.com/products/matek-h743-wing-v3-flight-controller — $130.99; lists ICM-42688-P / ICM-42605 IMUs.
- Adafruit Raspberry Pi Zero 2 W: https://www.adafruit.com/product/5291 — $19.05 (out of stock when checked).
- Adafruit ICM-20948 breakout: https://www.adafruit.com/product/4554 — $19.95.
- SparkFun MMC5983MA breakout: https://www.sparkfun.com/sparkfun-micro-magnetometer-mmc5983ma-qwiic.html — $18.50.
- VectorNav IMU grades: https://www.vectornav.com/resources/inertial-navigation-primer/theory-of-operation/theory-inertial
