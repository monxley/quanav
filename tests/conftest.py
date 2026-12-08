import struct

import pytest

FMT_ID = 0x80


def _fmt_msg(type_id, name, fmt, cols, length):
    body = struct.pack("<BB4s16s64s", type_id, length, name.encode(), fmt.encode(), cols.encode())
    return bytes([0xA3, 0x95, FMT_ID]) + body


@pytest.fixture
def dataflash_bin(tmp_path):
    """Write a tiny but valid ArduPilot DataFlash log with IMU and MAG messages."""
    imu_fmt, imu_cols = "QBffffffIIfBBHH", "TimeUS,I,GyrX,GyrY,GyrZ,AccX,AccY,AccZ,EG,EA,T,GH,AH,GHz,AHz"
    mag_fmt, mag_cols = "QBhhhhhhhhhBI", "TimeUS,I,MagX,MagY,MagZ,OfsX,OfsY,OfsZ,MOX,MOY,MOZ,Health,S"
    imu_len = 3 + struct.calcsize("<" + imu_fmt)
    mag_len = 3 + struct.calcsize("<" + mag_fmt)
    data = bytearray()
    data += _fmt_msg(FMT_ID, "FMT", "BBnNZ", "Type,Length,Name,Format,Columns", 89)
    data += _fmt_msg(100, "IMU", imu_fmt, imu_cols, imu_len)
    data += _fmt_msg(101, "MAG", mag_fmt, mag_cols, mag_len)
    for k in range(200):
        t = 1_000_000 + k * 2500  # 400 Hz
        data += bytes([0xA3, 0x95, 100]) + struct.pack(
            "<" + imu_fmt, t, 0, 0.001, -0.002, 0.003, 0.01, 0.02, -9.8, 0, 0, 25.0, 1, 1, 400, 400)
        if k % 8 == 0:
            data += bytes([0xA3, 0x95, 101]) + struct.pack(
                "<" + mag_fmt, t, 0, 200, -30, 450, 0, 0, 0, 0, 0, 0, 1, t)
    p = tmp_path / "flight.bin"
    p.write_bytes(bytes(data))
    return p
