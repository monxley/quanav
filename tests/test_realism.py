import numpy as np
import pytest

from quanav import profiles
from quanav.nav import FilterConfig
from quanav.sim import Scenario


def test_realistic_defaults_from_physics_memo():
    sc = Scenario()
    assert sc.map_error_nt == 95.0
    assert sc.offset_rw_nt_rths == pytest.approx(0.2)
    assert sc.map_std_nt == 260.0
    assert FilterConfig(accel_vrw=1e-3, accel_bias_sigma=1e-3).offset_rw_nt_rths == pytest.approx(0.2)


def test_storm_preset():
    assert Scenario(offset_preset="storm").offset_rw_nt_rths == pytest.approx(1.0)
    assert Scenario(offset_preset="quiet").offset_rw_nt_rths == pytest.approx(0.2)


def test_new_sensor_profiles_have_sources():
    assert profiles.IMUS["icm42688p"].gyro_arw_rad_rthz == pytest.approx(0.0028 * np.pi / 180)
    assert profiles.IMUS["bmi088"].accel_vrw_ms2_rthz == pytest.approx(160e-6 * 9.80665)
    assert profiles.MAGS["qmc5883l"].noise_nt == 200.0
    for key in ("icm42688p", "bmi088"):
        assert "assumption" in profiles.IMUS[key].sources["gyro_bias"]


def test_emag2_like_map_gradient():
    from quanav.maps import synthetic_map

    m = synthetic_map(size_m=300_000, spacing_m=200, seed=1)
    gn, ge = np.gradient(m.values, 200, 200)
    med = np.median(np.hypot(gn, ge)) * 1e3  # nT/km
    assert 9 < med < 20  # EMAG2v3 4 km over Russian windows: 13.5-22.4 nT/km
