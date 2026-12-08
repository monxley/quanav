import math

import numpy as np

from quanav import profiles
from quanav.sensors import IMUSensor, MagnetometerSensor, NoiseIMU, NoiseMagnetometer, Sensor


def test_noise_density_scales_with_rate():
    rng = np.random.default_rng(1)
    imu = NoiseIMU(profiles.MEMS_ICM20948)
    dt = 0.01
    n = 20000
    imu.reset(rng)
    _, w = imu.measure(np.zeros((n, 2)), np.zeros(n), dt, rng)
    white = np.diff(w) / math.sqrt(2)  # bias is slow; differencing removes it
    est_density = white.std() * math.sqrt(dt)
    assert abs(est_density / profiles.MEMS_ICM20948.gyro_arw_rad_rthz - 1) < 0.05


def test_quantum_reference_is_quieter_than_mems():
    q, m = profiles.QUANTUM_REFERENCE, profiles.MEMS_ICM20948
    assert q.accel_bias_ms2 < m.accel_bias_ms2 / 50
    assert q.gyro_bias_rad_s < m.gyro_bias_rad_s / 1000


def test_every_profile_documents_sources():
    for spec in [*profiles.IMUS.values(), *profiles.MAGS.values()]:
        assert spec.sources, spec.name


def test_custom_sensor_plugs_in():
    class PerfectIMU(IMUSensor):
        name = "perfect"

        def measure(self, accel_body, yaw_rate, dt, rng):
            return accel_body, yaw_rate

    class PerfectMag(MagnetometerSensor):
        name = "perfect-mag"
        noise_nt = 0.0

        def measure(self, true_anomaly_nt, rng):
            return true_anomaly_nt

    assert isinstance(PerfectIMU(), Sensor)
    assert PerfectMag().measure(np.array([1.0]), None)[0] == 1.0
    m = NoiseMagnetometer(profiles.MAG_RM3100)
    assert m.noise_nt == 15.0
