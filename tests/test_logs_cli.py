import json
from types import SimpleNamespace

import numpy as np
import pytest

from quanav.cli import main
from quanav.logs import fit_noise, read_log
from quanav.logs.px4 import read_ulog


def test_ardupilot_dataflash_reader(dataflash_bin):
    pytest.importorskip("pymavlink")
    log = read_log(dataflash_bin)
    assert len(log.imu_t) == 200
    assert len(log.mag_t) == 25
    assert log.imu_rate_hz() == pytest.approx(400, rel=1e-3)
    assert log.mag_nt[0, 0] == pytest.approx(200 * 100.0)  # mGauss -> nT
    fit = fit_noise(log)
    assert "gyro_noise_density_rad_s_rthz" in fit


def test_px4_reader_with_fake_ulog():
    n = 100
    ts = np.arange(n) * 4000 + 10_000_000
    imu = {"timestamp": ts}
    for i in range(3):
        imu[f"gyro_rad[{i}]"] = np.full(n, 0.01 * i)
        imu[f"accelerometer_m_s2[{i}]"] = np.full(n, -9.8 if i == 2 else 0.0)
    mag = {"timestamp": ts[::10]}
    for i in range(3):
        mag[f"magnetometer_ga[{i}]"] = np.full(len(ts[::10]), 0.2 * (i + 1))

    class FakeULog:
        def __init__(self, path, topics):
            self.data_list = [SimpleNamespace(name="sensor_combined", data=imu),
                              SimpleNamespace(name="vehicle_magnetometer", data=mag)]

    log = read_ulog("fake.ulg", ulog_cls=FakeULog)
    assert log.imu_rate_hz() == pytest.approx(250)
    assert log.mag_nt[0, 1] == pytest.approx(0.4 * 1e5)


def test_cli_simulate_writes_outputs(tmp_path, capsys):
    scen = tmp_path / "s.toml"
    scen.write_text('name = "cli-test"\nduration_s = 300\nruns = 2\n')
    assert main(["simulate", "--scenario", str(scen), "--out", str(tmp_path / "o")]) == 0
    summary = json.loads((tmp_path / "o" / "summary.json").read_text())
    assert summary["simulated"] is True
    for f in ("error_vs_time.svg", "error_vs_time.png", "trajectory.svg", "trajectory.png"):
        assert (tmp_path / "o" / f).stat().st_size > 1000
    assert "SIMULATED" in capsys.readouterr().out


def test_cli_log_summary(dataflash_bin, capsys):
    pytest.importorskip("pymavlink")
    assert main(["log-summary", str(dataflash_bin), "--fit"]) == 0
    assert "IMU samples: 200" in capsys.readouterr().out
