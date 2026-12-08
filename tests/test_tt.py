"""Tensor-train toolkit, TT grid filter vs the dense grid, baselines and the teach-and-repeat scenario."""

import numpy as np
import pytest

from quanav.teach_repeat import TRScenario, recovery_times, run_once
from quanav.tensor import EKF, DenseGridFilter, FilterModel, GridSpec, ParticleFilter, TTGridFilter
from quanav.tensor import tt as T
from quanav.tensor.gridfilter import count_peaks

RNG = np.random.default_rng(7)
SHAPE = (5, 7, 6, 4)


def rand_tt(r=3):
    rs = [1, r, r, r, 1]
    return [RNG.standard_normal((rs[k], n, rs[k + 1])) for k, n in enumerate(SHAPE)]


def test_tt_ops_match_dense():
    a, b = rand_tt(2), rand_tt(3)
    A, B = T.full(a), T.full(b)
    assert np.allclose(T.full(T.add(a, b)), A + B)
    assert np.allclose(T.full(T.hadamard(a, b)), A * B)
    assert np.isclose(T.total(a), A.sum())
    assert np.allclose(T.marginal(a, [1, 2]), A.sum(axis=(0, 3)))
    M = RNG.standard_normal((SHAPE[2], SHAPE[2]))
    assert np.allclose(T.full(T.apply_mode(a, 2, M)), np.einsum("ij,abjd->abid", M, A))
    v = [RNG.standard_normal(n) for n in SHAPE]
    assert np.allclose(T.full(T.rank1(v)), np.einsum("a,b,c,d->abcd", *v))


def test_round_compresses_and_bounds_error():
    a = rand_tt(2)
    big = T.add_many([a, a, a])  # rank 6, true rank 2
    r, loss = T.round_tt(big, eps=1e-10, rmax=16)
    assert max(T.ranks(r)) <= 2
    assert np.allclose(T.full(r), 3 * T.full(a))
    assert loss < 1e-8
    r2, loss2 = T.round_tt(rand_tt(4), eps=1e-3, rmax=2)
    assert max(T.ranks(r2)) <= 2 and 0 < loss2 < 1


def small_spec():
    return GridSpec(s_half_m=100, s_step_m=10, c_half_m=50, c_step_m=10, psi_half_deg=2, psi_step_deg=0.5,
                    k_half=0.015, k_step=0.005)


def drive(f, n=40):
    for i in range(1, n + 1):
        f.predict()
        if i % 10 == 0:
            s, c = f.mean_sc()
            f.update([(1.0, s + 4.0, 1.0, c - 3.0, 1.0), (0.4, s - 40.0, 1.0, c + 10.0, 1.0)], 0.1, "sc")
        if i == 25:
            s, _ = f.mean_sc()
            f.update([(1.0, s + 2.0, 15.0, None, None), (0.3, s + 50.0, 15.0, None, None)], 0.2, "s")


@pytest.mark.parametrize("scheme", ["upwind"])  # LW is not compared: the dense filter clips its negative lobes
def test_tt_filter_matches_dense_small_grid(scheme):
    m = FilterModel()
    a, b = TTGridFilter(m, small_spec(), 1.0, eps=1e-6, rmax=40, rmax_multi=40), DenseGridFilter(m, small_spec(), 1.0)
    a.scheme = b.scheme = scheme
    drive(a)
    drive(b)
    Pt, Pd = T.full(a.tt), b.P
    assert np.abs(Pt - Pd).sum() < 5e-3
    assert np.allclose(a.estimate().mean[:2], b.estimate().mean[:2], atol=0.05)
    assert np.allclose(a.estimate().cov_pos, b.estimate().cov_pos, rtol=1e-2)


def test_tt_filter_normalised_finite_full_grid():
    f = TTGridFilter(FilterModel(), GridSpec(), 1.0)
    assert f.g.shape == (24, 160, 80, 40)
    drive(f, 30)
    assert np.isclose(T.total(f.tt), 1.0)
    assert all(np.all(np.isfinite(g)) for g in f.tt)
    assert max(T.ranks(f.tt)) <= 24
    assert f.memory_bytes() < 50e6
    assert max(f.log.neg_mass) < 1e-3


def test_multimodal_update_keeps_two_peaks():
    m = FilterModel(init_pos_sigma_m=100.0)
    f = TTGridFilter(m, GridSpec(), 1.0)
    f.update([(1.0, -150.0, 10.0, None, None), (1.0, 150.0, 10.0, None, None)], 0.01, "s")
    marg_s = f.estimate().marg_sc.sum(1)
    assert count_peaks(marg_s) == 2


def test_baselines_converge_on_repeated_closure():
    m = FilterModel()
    for f in (EKF(m), ParticleFilter(m, 2000, seed=1)):
        for _ in range(5):
            f.predict()
            f.update([(1.0, 3.0, 1.0, -2.0, 1.0)], 0.05, "sc")
        e = f.estimate()
        assert np.allclose(e.mean[:2], [3.0, -2.0], atol=1.5)
        assert np.all(np.isfinite(e.cov_pos))


def test_recovery_times():
    err = np.array([0, 2, 2, 30, 20, 3, 2, 2.0])
    assert recovery_times(err, [3], 1.0) == [2.0]
    assert recovery_times(err, [6], 1.0) == [0.0]


def test_teach_repeat_smoke():
    sc = TRScenario(duration_s=120, filters=["tt4", "pf300", "ekf"], thermal_outage_s=(60.0, 80.0))
    r = run_once(sc, 0)
    for k in sc.filters:
        assert not r[k]["nan"]
        assert r[k]["final_err"] < 50
    assert r["n_mag"] == 0 and r["n_thermal"] > 0
