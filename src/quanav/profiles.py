"""Sensor profiles with literature / datasheet sources.

Numbers marked ``assumption`` are NOT from a datasheet: they are explicit
modelling choices you should replace with your own hardware characterisation
(see ``quanav fit-noise``).
"""

from __future__ import annotations

from .sensors import DEG, UG, IMUSpec, MagSpec

# --- Low-cost MEMS (ICM-20948, also used on many hobby boards) ----------------
MEMS_ICM20948 = IMUSpec(
    name="MEMS ICM-20948",
    gyro_arw_rad_rthz=0.015 * DEG,            # 0.015 dps/sqrt(Hz)
    gyro_bias_rad_s=20.0 * DEG / 3600.0,      # assumption: 20 deg/h
    accel_vrw_ms2_rthz=230 * UG,              # 230 ug/sqrt(Hz)
    accel_bias_ms2=100 * UG,                  # assumption: 100 ug
    bias_tau_s=600.0,
    init_heading_sigma_rad=0.5 * DEG,        # assumption
    sources={
        "gyro_arw": "TDK ICM-20948 datasheet DS-000189 v1.3, gyro noise spectral density 0.015 dps/rtHz",
        "accel_vrw": "TDK ICM-20948 datasheet DS-000189 v1.3, accel noise spectral density 230 ug/rtHz",
        "gyro_bias": "assumption; datasheet gives no bias instability. VectorNav grades: industrial <10 deg/h, consumer unspecified",
        "accel_bias": "assumption (residual after in-flight calibration before GNSS loss)",
        "init_heading": "assumption: 0.5 deg yaw error when GNSS is lost",
    },
)

# --- Simulated quantum IMU (reference / upper bound) ---------------------------
QUANTUM_REFERENCE = IMUSpec(
    name="Simulated quantum IMU",
    gyro_arw_rad_rthz=3e-8,                   # rad/s/sqrt(Hz)
    gyro_bias_rad_s=3e-10,                    # rad/s
    accel_vrw_ms2_rthz=3.2 * UG,              # 3.2 ug/sqrt(Hz)
    accel_bias_ms2=0.89 * UG,                 # 0.89 ug
    bias_tau_s=3600.0,
    init_heading_sigma_rad=0.01 * DEG,       # assumption
    sources={
        "gyro": "Savoie et al., Sci. Adv. 4, eaau7948 (2018): 3e-8 rad/s/rtHz, 3e-10 rad/s long-term stability",
        "accel_vrw": "Cheiney et al., Phys. Rev. Applied 10, 034030 (2018): atom interferometer sensitivity 3.2 ug/rtHz",
        "accel_bias": "Cheiney et al. 2018: hybrid bias tracking error 0.89 ug RMS in a simulated harsh environment",
        "init_heading": "assumption: 0.01 deg yaw error when GNSS is lost (navigation-grade alignment)",
    },
)


# --- Flight-controller MEMS IMUs (physics memo, section 1.1) ---------------------
MEMS_ICM42688P = IMUSpec(
    name="MEMS ICM-42688-P",
    gyro_arw_rad_rthz=0.0028 * DEG,           # 0.0028 dps/sqrt(Hz)
    gyro_bias_rad_s=20.0 * DEG / 3600.0,      # assumption: 20 deg/h (datasheet: none)
    accel_vrw_ms2_rthz=65 * UG,               # 65 ug/sqrt(Hz) X/Y
    accel_bias_ms2=100 * UG,                  # assumption: 100 ug
    bias_tau_s=600.0,
    init_heading_sigma_rad=0.5 * DEG,        # assumption
    sources={
        "gyro_arw": "TDK ICM-42688-P datasheet DS-000347: gyro noise 0.0028 dps/rtHz (0.028 dps RMS, 100 Hz)",
        "accel_vrw": "TDK ICM-42688-P datasheet DS-000347: accel noise 65 ug/rtHz (X/Y), 70 ug/rtHz (Z)",
        "gyro_bias": "assumption; datasheet gives no bias instability (initial ZRO +/-0.5 dps, +/-0.005 dps/degC)",
        "accel_bias": "assumption; datasheet gives no bias instability",
        "init_heading": "assumption: 0.5 deg yaw error when GNSS is lost",
    },
)
MEMS_BMI088 = IMUSpec(
    name="MEMS BMI088",
    gyro_arw_rad_rthz=0.014 * DEG,            # 0.014 dps/sqrt(Hz)
    gyro_bias_rad_s=20.0 * DEG / 3600.0,      # assumption: 20 deg/h
    accel_vrw_ms2_rthz=160 * UG,              # 160 ug/sqrt(Hz) X/Y at +/-3 g
    accel_bias_ms2=100 * UG,                  # assumption: 100 ug
    bias_tau_s=600.0,
    init_heading_sigma_rad=0.5 * DEG,        # assumption
    sources={
        "gyro_arw": "Bosch BMI088 datasheet rev 1.9: gyro noise density 0.014 dps/rtHz",
        "accel_vrw": "Bosch BMI088 datasheet rev 1.9: accel noise density 160 ug/rtHz (X/Y), 190 ug/rtHz (Z), +/-3 g",
        "gyro_bias": "assumption; bias stability <2 deg/h appears only in the flyer, not in the datasheet",
        "accel_bias": "assumption; datasheet gives zero-g offset 20 mg (calibratable), no bias instability",
        "init_heading": "assumption: 0.5 deg yaw error when GNSS is lost",
    },
)

MAG_QMC5883L = MagSpec(
    name="QST QMC5883L",
    noise_nt=200.0,   # field resolution 2 mG = 200 nT
    sources={"noise": "QST QMC5883L datasheet Rev B: field resolution 2 mG (RMS of 100 samples, +/-2 G); offset +/-10 mG"},
)

# --- Magnetometers -------------------------------------------------------------
MAG_RM3100 = MagSpec(
    name="PNI RM3100 (Holybro DroneCAN)",
    noise_nt=15.0,
    sources={"noise": "Holybro DroneCAN RM3100 product page: noise 15 nT at 200 cycle counts"},
)
MAG_MMC5983MA = MagSpec(
    name="MEMSIC MMC5983MA",
    noise_nt=40.0,   # 0.4 mG total RMS = 40 nT
    sources={"noise": "MEMSIC MMC5983MA datasheet Rev A: 0.4 mG total RMS noise (BW=00)"},
)

IMUS = {"mems": MEMS_ICM20948, "icm42688p": MEMS_ICM42688P, "bmi088": MEMS_BMI088,
        "quantum": QUANTUM_REFERENCE}
MAGS = {"rm3100": MAG_RM3100, "mmc5983ma": MAG_MMC5983MA, "qmc5883l": MAG_QMC5883L}

# Offset random-walk presets for the magnetic offset state, nT/sqrt(s) (physics memo, section 2.5).
# quiet: Sq ~30 nT over 6 h -> ~0.20; storm: K = 5, ~120 nT over 3 h -> ~1.15, rounded to 1.0.
OFFSET_RW_PRESETS = {"quiet": 0.2, "storm": 1.0}

# Compass heading noise for the MagNav profile (vector magnetometer heading).
COMPASS_HEADING_SIGMA_RAD = 1.0 * DEG   # MMC5983MA datasheet: heading accuracy 1.0 deg typical

__all__ = ["COMPASS_HEADING_SIGMA_RAD", "IMUS", "MAGS", "OFFSET_RW_PRESETS"]
