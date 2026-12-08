"""ArduPilot DataFlash (.bin) reader via pymavlink (optional dependency)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import MGAUSS_TO_NT, SensorLog


def read_dataflash(path: str | Path, imu_instance: int = 0, mag_instance: int = 0) -> SensorLog:
    try:
        from pymavlink import DFReader
    except ImportError as exc:  # pragma: no cover
        raise ImportError("install the logs extra: pip install 'quanav[logs]'") from exc

    reader = DFReader.DFReader_binary(str(path), zero_time_base=True)
    imu_t, gyro, acc, mag_t, mag = [], [], [], [], []
    while True:
        m = reader.recv_match(type=["IMU", "MAG"])
        if m is None:
            break
        inst = getattr(m, "I", 0)
        if m.get_type() == "IMU" and inst == imu_instance:
            imu_t.append(m.TimeUS * 1e-6)
            gyro.append((m.GyrX, m.GyrY, m.GyrZ))
            acc.append((m.AccX, m.AccY, m.AccZ))
        elif m.get_type() == "MAG" and inst == mag_instance:
            mag_t.append(m.TimeUS * 1e-6)
            mag.append((m.MagX * MGAUSS_TO_NT, m.MagY * MGAUSS_TO_NT, m.MagZ * MGAUSS_TO_NT))
    return SensorLog(f"ArduPilot DataFlash {Path(path).name}", np.array(imu_t),
                     np.array(gyro).reshape(-1, 3), np.array(acc).reshape(-1, 3),
                     np.array(mag_t), np.array(mag).reshape(-1, 3))
