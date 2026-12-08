"""Tests for the passive ML wind / air-velocity benchmark (synthetic)."""

import numpy as np
import pytest

from quanav import quantum
from quanav.ml import bench
from quanav.ml.features import N_PAD, build_windows
from quanav.ml.flight import FlightConfig, SensorParams, WindParams, simulate
from quanav.ml.models import VDM, TTLinear, make_mlp, make_tt_mlp
from quanav.ml.qnn import VQC, QNNRegressor, statevector_memory_gib

needs_qiskit = pytest.mark.skipif(not quantum.HAS_QISKIT, reason="qiskit / qiskit-aer not installed")


def _quiet_sensors():
    return SensorParams(acc_nd_xy=0.0, acc_nd_z=0.0, gyro_nd=0.0, acc_bias_sigma=0.0, tilt_err_deg=1e-9,
                        yaw_err_deg=1e-9, rpm_rel_noise=0.0, cur_noise=0.0, baro_noise=0.0, baro_bias_sigma=1e-9)


@pytest.fixture(scope="module")
def small_sim():
    return simulate(FlightConfig(n=6, duration=90.0, seed=11))


def test_simulation_shapes_finite_and_deterministic(small_sim):
    again = simulate(FlightConfig(n=6, duration=90.0, seed=11))
    assert small_sim["f_b"].shape == (6, 900, 3)
    for k in ("f_b", "gyro", "va_L", "w", "p"):
        assert np.isfinite(small_sim[k]).all()
        np.testing.assert_array_equal(small_sim[k], again[k])
    # thrust axis: specific force along body z is about g in steady flight
    assert 7.0 < small_sim["f_b"][:, -1, 2].mean() < 14.0


def test_dryden_low_altitude_constants():
    sig, length = WindParams(altitude_m=100.0).dryden(w20=10.0)
    # MIL-HDBK-1797: h = 328 ft -> L_u = h / (0.177 + 0.000823 h)^1.2 = 861 ft = 262 m; sigma_u = 1 / 0.447^0.4 m/s
    assert length == pytest.approx(262.5, rel=0.01)
    assert sig == pytest.approx(1.0 / (0.177 + 0.000823 * 328.084) ** 0.4, rel=0.01)


def test_accelerometer_senses_rotor_drag_not_ground_speed():
    """Noise-free, no gusts: the in-plane specific force is a function of the AIR velocity only (Martin & Salaun)."""
    cfg = FlightConfig(n=8, duration=120.0, seed=3, sensors=_quiet_sensors(), wind=WindParams(gusts=False))
    sim = simulate(cfg)
    X, Y, _ = build_windows(sim, stride_s=5.0)
    vdm = VDM.fit(X, Y)
    err = vdm.predict(X)[:, :2] - Y[:, :2]
    assert np.sqrt(np.mean(err**2)) < 0.6          # only the quadratic body drag is left over
    # and the VDM carries no information about the wind level
    assert np.allclose(vdm.predict(X)[:, 2:4], Y[:, 2:4].mean(0))


def test_wind_level_is_not_observable_from_window_features():
    """A ridge regression on all window features cannot beat the no-information prior for the wind LEVEL."""
    tr = simulate(FlightConfig(n=30, duration=150.0, seed=21))
    te = simulate(FlightConfig(n=12, duration=150.0, seed=22))
    Xtr, Ytr, _ = build_windows(tr)
    Xte, Yte, _ = build_windows(te)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    coef = np.linalg.solve(A.T @ A + 10.0 * np.eye(A.shape[1]), A.T @ Ytr[:, 2:4])
    pred = np.c_[(Xte - mu) / sd, np.ones(len(Xte))] @ coef
    rm_model = np.sqrt(np.mean((pred - Yte[:, 2:4]) ** 2))
    rm_prior = np.sqrt(np.mean((Ytr[:, 2:4].mean(0) - Yte[:, 2:4]) ** 2))
    assert rm_model > 0.7 * rm_prior


def test_tt_layer_matches_dense_and_has_fewer_params():
    rng = np.random.default_rng(0)
    layer = TTLinear((4, 8), (16, 16), 4, rng)
    x = rng.standard_normal((5, 32))
    np.testing.assert_allclose(layer.forward(x), x @ layer.dense_weight() + layer.b, atol=1e-12)
    assert layer.n_params() < 32 * 256 / 4


def test_tt_mlp_gradients_match_finite_differences():
    rng = np.random.default_rng(1)
    net = make_tt_mlp((8, 8), 3, 6, 0)
    x, y = rng.standard_normal((5, 32)), rng.standard_normal((5, 6))

    def loss():
        return np.mean((net._forward(x) - y) ** 2)

    g = 2 * (net._forward(x) - y) / y.size
    grads = []
    for layer in reversed(net.layers):
        g, gp = layer.backward(g)
        grads = gp + grads
    params = [p for layer in net.layers for p in layer.params]
    worst = 0.0
    for p, gr in zip(params, grads, strict=True):
        for _ in range(4):
            i = tuple(rng.integers(0, s) for s in p.shape)
            old = p[i]
            p[i] = old + 1e-6
            lp = loss()
            p[i] = old - 1e-6
            lm = loss()
            p[i] = old
            worst = max(worst, abs((lp - lm) / 2e-6 - gr[i]))
    assert worst < 1e-6


def test_mlp_learns_a_linear_map():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((400, N_PAD))
    Y = X[:, :6] @ rng.standard_normal((6, 6))
    net = make_mlp(N_PAD, 32, 6, 0).fit(X[:300], Y[:300], X[300:], Y[300:], epochs=60)
    assert np.sqrt(np.mean((net.predict(X[300:]) - Y[300:]) ** 2)) < 0.5 * Y.std()


def test_statevector_memory_formula():
    assert statevector_memory_gib(28) == pytest.approx(4.0)
    assert statevector_memory_gib(30) == pytest.approx(16.0)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_vqc_scales_with_n_qubits(n):
    v = VQC(n, layers=2, n_out=3, seed=0)
    z = v.expectations(np.random.default_rng(0).uniform(-3, 3, (4, n)))
    assert z.shape == (4, n)
    assert np.all(np.abs(z) <= 1 + 1e-12)
    assert v.n_quantum_params() == 2 * 2 * n


def test_vqc_parameter_shift_matches_finite_differences():
    rng = np.random.default_rng(3)
    v = VQC(3, layers=2, n_out=2, seed=4)
    phi = rng.uniform(-3, 3, (4, 3))
    jac = v._dz_dtheta(phi)
    for (layer, q, j) in [(0, 0, 0), (0, 2, 1), (1, 1, 0), (1, 2, 1)]:
        a, b = v.theta.copy(), v.theta.copy()
        a[layer, q, j] += 1e-6
        b[layer, q, j] -= 1e-6
        fd = (v.expectations(phi, a) - v.expectations(phi, b)) / 2e-6
        np.testing.assert_allclose(jac[layer, q, j], fd, atol=1e-7)


def test_qnn_training_reduces_loss():
    rng = np.random.default_rng(5)
    X = 0.2 * rng.standard_normal((200, N_PAD))
    X[:, :2] = 3.0 * rng.standard_normal((200, 2))       # the signal lives in the leading principal components
    Y = np.stack([np.tanh(X[:, 0] / 3), X[:, 1] / 6], axis=1)
    m = QNNRegressor(3, layers=2, n_out=2, seed=0)
    m.fit(X[:150], Y[:150], X[150:], Y[150:], steps=40, batch=64)
    base = np.mean((Y[150:] - Y[:150].mean(0)) ** 2)
    assert np.mean((m.predict(X[150:]) - Y[150:]) ** 2) < base


@needs_qiskit
@pytest.mark.quantum
def test_numpy_statevector_matches_qiskit_aer():
    v = VQC(4, layers=2, n_out=2, seed=7)
    phi = np.random.default_rng(1).uniform(-3, 3, (3, 4))
    np.testing.assert_allclose(v.expectations(phi), v.aer_expectations(phi), atol=1e-10)


def test_bootstrap_ci_brackets_the_median():
    m, lo, hi = bench.bootstrap_ci(np.random.default_rng(0).normal(10, 1, 30))
    assert lo <= m <= hi


def test_dead_reckoning_without_wind_estimate_drifts_with_the_wind():
    """Tiny route: true air velocity + true wind reproduces the track; dropping the wind leaves ~ wind * time."""
    n, leg = 3, 60.0
    sim, X, Y, meta = bench.route_data(n, leg, seed=5)
    yaw = sim["yaw"][meta["flight"], meta["k"] - 1]
    good = bench.dead_reckon(sim, meta, Y[:, 0:2], Y[:, 2:4], yaw, n, True)
    bad = bench.dead_reckon(sim, meta, Y[:, 0:2], Y[:, 2:4], yaw, n, False)
    assert np.median(good[-1]) < 0.2 * np.median(bad[-1])


def test_cli_smoke(tmp_path):
    rc = bench.main(["--out", str(tmp_path), "--train-flights", "4", "--flight-s", "60", "--route-runs", "2",
                     "--leg-s", "30", "--epochs", "2", "--qubits", "3", "--vqc-steps", "3", "--vqc-batch", "16",
                     "--scaling-qubits", "3,4", "--layers", "2"] + ([] if quantum.HAS_QISKIT else ["--skip-vqc"]))
    assert rc == 0
    assert (tmp_path / "results.json").exists() and (tmp_path / "report.md").exists()


def test_radar_mode_always_on_beats_holding_nothing():
    """Radar mode: with the radar always on the ground velocity is the radar's, so the error is far below the
    no-wind-estimate dead reckoning; the 'anchor only' schedule lies in between."""
    n, leg = 3, 90.0
    sim, X, Y, meta = bench.route_data(n, leg, seed=6)
    rad = bench.radar_benchmark([], sim, X, Y, meta, n, leg, log=lambda s: None)
    case = next(iter(bench.RADAR_CASES))
    rows_on = rad[case]["always on"]["oracle: true air velocity"]
    rows_anchor = rad[case]["one 60 s anchor at the start"]["oracle: true air velocity"]
    yaw = sim["yaw"][meta["flight"], meta["k"] - 1]
    nowind = bench.dead_reckon(sim, meta, Y[:, 0:2], Y[:, 2:4], yaw, n, False)
    assert rows_on["radar_duty"] == 1.0
    assert rows_on["home"][0] < 0.3 * np.median(nowind[-1])
    assert rows_anchor["home"][0] < np.median(nowind[-1])
    assert rows_anchor["w_rmse_radar_off"] is not None
