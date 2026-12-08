import numpy as np

from quanav.nav import FilterConfig, MapMatchingEKF
from quanav.sim import Scenario, monte_carlo
from quanav.trajectory import survey_pattern


def test_trajectory_is_kinematically_consistent():
    tr = survey_pattern(600, 0.1, 50.0, 5000.0, 400.0)
    speed = np.linalg.norm(tr.vel, axis=1)
    assert np.allclose(speed, 50.0)
    step = np.linalg.norm(np.diff(tr.pos, axis=0), axis=1)
    assert np.all(step <= 50.0 * 0.1 + 1e-6)


def test_perfect_imu_dead_reckoning_has_tiny_error():
    tr = survey_pattern(300, 0.1, 50.0, 4000.0, 400.0)
    ekf = MapMatchingEKF(FilterConfig(accel_vrw=1e-6, accel_bias_sigma=1e-9), tr.pos[0], tr.vel[0])
    yaw = tr.yaw[0]
    for i in range(1, len(tr.t)):
        d = tr.yaw_rate[i - 1] * 0.1
        ekf.predict(tr.accel_body[i - 1], yaw + 0.5 * d, 0.1)
        yaw += d
    assert np.linalg.norm(ekf.x[:2] - tr.pos[-1]) < 5.0


def test_three_profiles_ordering_short_scenario():
    sc = Scenario(name="test", duration_s=900, runs=4, seed=11)
    res = monte_carlo(sc)
    final = {k: v[-1] for k, v in res.median.items()}
    assert set(final) == {"mems", "mems_magnav", "quantum"}
    assert final["mems_magnav"] < final["mems"]
    assert final["quantum"] < final["mems"]
