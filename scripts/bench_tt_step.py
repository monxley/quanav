"""Step-time and memory benchmark of the TT grid filter at fixed ranks (x86 measurement, SIMULATED state).

The state is forced to TT rank r (random positive cores, eps = 0) so that the time is the worst case at that
rank; prediction uses the full spec grid (24 x 160 x 80 x 40). Also times the dense 3-D fallback (no k axis) and
a single-thread numpy matmul to give the GFLOP/s of this machine. Pi numbers are NOT produced here: any Pi figure
is an extrapolation with an assumed Pi throughput and must be labelled so.

Run: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/bench_tt_step.py > bench.json
"""

from __future__ import annotations

import json
import platform
import time

import numpy as np

from quanav.tensor import DenseGridFilter, FilterModel, GridSpec, TTGridFilter
from quanav.tensor import tt as T


def median_ms(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts)), 1e3 * float(np.percentile(ts, 90))


def forced_tt(shape, r, rng):
    rs = [1] + [r] * (len(shape) - 1) + [1]
    tt = [np.abs(rng.standard_normal((rs[k], n, rs[k + 1]))) + 0.1 for k, n in enumerate(shape)]
    return T.scale(tt, 1.0 / T.total(tt))


def bench_tt(r, reps=30):
    rng = np.random.default_rng(r)
    f = TTGridFilter(FilterModel(), GridSpec(), 1.0, eps=0.0, rmax=r, rmax_multi=r)
    base = forced_tt(f.g.shape, r, rng)
    comps = [(1.0, 3.0, 1.0, -2.0, 1.0), (0.3, 60.0, 1.0, 10.0, 1.0)]
    mag = [(1.0, 0.0, 100.0, None, None), (0.5, 250.0, 100.0, None, None), (0.3, -300.0, 100.0, None, None)]

    def pred():
        f.tt = [g.copy() for g in base]
        f.predict()

    def upd_th():
        f.tt = [g.copy() for g in base]
        f.update(comps, 0.1, "sc")

    def upd_mag():
        f.tt = [g.copy() for g in base]
        f.update(mag, 0.39, "s")

    p50, p90 = median_ms(pred, reps)
    u50, u90 = median_ms(upd_th, reps)
    m50, m90 = median_ms(upd_mag, reps)
    return dict(rank=r, predict_ms=p50, predict_p90_ms=p90, update_thermal_ms=u50, update_thermal_p90_ms=u90,
                update_mag_ms=m50, update_mag_p90_ms=m90, state_bytes=T.nbytes(base))


def bench_dense3d(reps=5):
    g = GridSpec(k_half=0.0025, k_step=0.0025)  # two k cells (a single cell breaks the k axis) = the 3-D fallback without k (spec sec. 4)
    f = DenseGridFilter(FilterModel(), g, 1.0)
    p50, p90 = median_ms(f.predict, reps)
    u50, u90 = median_ms(lambda: f.update([(1.0, 3.0, 1.0, -2.0, 1.0)], 0.1, "sc"), reps)
    return dict(shape=list(g.shape), predict_ms=p50, update_ms=u50, state_bytes=f.memory_bytes())


def gflops(n=512, reps=10):
    a = np.random.default_rng(0).standard_normal((n, n))
    t, _ = median_ms(lambda: a @ a, reps)
    return 2 * n**3 / (t * 1e-3) / 1e9


if __name__ == "__main__":
    import os

    out = dict(load_avg_1min_at_start=os.getloadavg()[0], machine=platform.processor() or platform.machine(), python=platform.python_version(),
               numpy=np.__version__, dtype="float64", simulated_state=True,
               matmul_gflops_1thread=gflops(), tt=[bench_tt(r) for r in (4, 8, 16, 24)], dense3d=bench_dense3d())
    print(json.dumps(out, indent=2))
