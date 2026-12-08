"""PX4 ULog (.ulg) reader via pyulog (optional dependency)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import GAUSS_TO_NT, SensorLog

IMU_TOPIC = "sensor_combined"
MAG_TOPIC = "vehicle_magnetometer"


def _cols(d: dict, base: str) -> np.ndarray:
    return np.stack([np.asarray(d[f"{base}[{i}]"], float) for i in range(3)], axis=1)


def read_ulog(path: str | Path, ulog_cls=None) -> SensorLog:
    if ulog_cls is None:
        try:
            from pyulog import ULog as ulog_cls
        except ImportError as exc:  # pragma: no cover
            raise ImportError("install the logs extra: pip install 'quanav[logs]'") from exc
    ulog = ulog_cls(str(path), [IMU_TOPIC, MAG_TOPIC])
    imu = next((d for d in ulog.data_list if d.name == IMU_TOPIC), None)
    if imu is None:
        raise ValueError(f"{path}: no {IMU_TOPIC} topic")
    mag = next((d for d in ulog.data_list if d.name == MAG_TOPIC), None)
    t0 = float(np.asarray(imu.data["timestamp"])[0])
    imu_t = (np.asarray(imu.data["timestamp"], float) - t0) * 1e-6
    gyro = _cols(imu.data, "gyro_rad")
    acc = _cols(imu.data, "accelerometer_m_s2")
    if mag is not None:
        mag_t = (np.asarray(mag.data["timestamp"], float) - t0) * 1e-6
        mag_nt = _cols(mag.data, "magnetometer_ga") * GAUSS_TO_NT
    else:
        mag_t, mag_nt = np.zeros(0), np.zeros((0, 3))
    return SensorLog(f"PX4 ULog {Path(path).name}", imu_t, gyro, acc, mag_t, mag_nt)
