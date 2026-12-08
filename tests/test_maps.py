import numpy as np
import pytest

from quanav.maps import AnomalyMap, load_emag2_csv, synthetic_map


def test_synthetic_map_statistics():
    m = synthetic_map(size_m=20_000, spacing_m=100, std_nt=80, seed=3)
    assert m.values.shape == (201, 201)
    assert abs(m.values.std() - 80) < 1e-6


def test_bilinear_and_gradient_on_plane():
    n = np.arange(0, 1000.0, 100)
    e = np.arange(0, 2000.0, 100)
    vals = 0.5 * n[:, None] + 0.25 * e[None, :]
    m = AnomalyMap(n, e, vals)
    assert m.value(150.0, 375.0) == pytest.approx(0.5 * 150 + 0.25 * 375)
    gn, ge = m.gradient(420.0, 999.0)
    assert gn == pytest.approx(0.5)
    assert ge == pytest.approx(0.25)


def test_emag2_loader(tmp_path):
    rows = []
    for i, lat in enumerate(np.arange(55.0, 55.21, 1 / 30)):
        for j, lon in enumerate(np.arange(60.0, 60.21, 1 / 30)):
            rows.append(f"{i},{j},{lon:.5f},{lat:.5f},99999,{(lat - 55) * 1000 + (lon - 60) * 500:.2f},1,5")
    p = tmp_path / "emag2_subset.csv"
    p.write_text("\n".join(rows))
    m = load_emag2_csv(p, lat0=55.1, lon0=60.1, half_size_deg=0.1)
    assert m.values.shape[0] >= 5 and m.values.shape[1] >= 5
    assert m.north[0] < 0 < m.north[-1]
    gn, _ = m.gradient(0.0, 0.0)
    assert gn > 0
