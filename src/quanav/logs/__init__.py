"""Readers for real autopilot logs: ArduPilot DataFlash (.bin) and PX4 ULog (.ulg).

Both return a :class:`SensorLog` with IMU (gyro rad/s, accel m/s^2) and
magnetometer (nT) arrays, so you can characterise your own hardware and
build a :class:`quanav.sensors.IMUSpec` / ``MagSpec`` from it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MGAUSS_TO_NT = 100.0      # 1 mG = 100 nT (ArduPilot MAG.MagX/Y/Z are milligauss)
GAUSS_TO_NT = 100_000.0   # 1 G = 1e5 nT (PX4 vehicle_magnetometer is gauss)


@dataclass
class SensorLog:
    source: str
    imu_t: np.ndarray      # s
    gyro: np.ndarray       # (N,3) rad/s
    accel: np.ndarray      # (N,3) m/s^2
    mag_t: np.ndarray      # s
    mag_nt: np.ndarray     # (M,3) nT

    @staticmethod
    def _rate(t):
        return float(1.0 / np.median(np.diff(t))) if len(t) > 1 else 0.0

    def imu_rate_hz(self) -> float:
        return self._rate(self.imu_t)

    def mag_rate_hz(self) -> float:
        return self._rate(self.mag_t)


def read_log(path: str | Path) -> SensorLog:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".ulg":
        from .px4 import read_ulog
        return read_ulog(path)
    if suffix in (".bin", ".log"):
        from .ardupilot import read_dataflash
        return read_dataflash(path)
    raise ValueError(f"unsupported log type: {suffix} (expected .bin or .ulg)")


def fit_noise(log: SensorLog) -> dict:
    """Rough white-noise densities from a STATIC log (vehicle not moving).

    noise density ~= std * sqrt(1 / rate). Valid only if the sensor output is
    approximately white up to Nyquist; use an Allan-variance tool for a
    proper characterisation.
    """
    dt_imu = 1.0 / log.imu_rate_hz()
    gyro_std = log.gyro.std(axis=0)
    acc_std = log.accel.std(axis=0)
    out = {
        "gyro_noise_density_rad_s_rthz": [float(x) for x in gyro_std * np.sqrt(dt_imu)],
        "accel_noise_density_m_s2_rthz": [float(x) for x in acc_std * np.sqrt(dt_imu)],
        "gyro_mean_rad_s": [float(x) for x in log.gyro.mean(axis=0)],
        "note": "static-log estimate; replace profile numbers only after an Allan variance check",
    }
    if len(log.mag_t) > 2:
        total = np.linalg.norm(log.mag_nt, axis=1)
        out["mag_total_field_std_nt"] = float(total.std())
        out["mag_total_field_mean_nt"] = float(total.mean())
    return out
