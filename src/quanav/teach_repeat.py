"""Teach-and-repeat scenario without GNSS and without pre-loaded maps (SIMULATED).

Threat model: radio jammed, no sky, no maps. The only corrections are loop closures against the vehicle's
own first pass (teach). The repeat pass flies the same route; the filters estimate the *relative* error
(repeat minus teach) in the teach frame: along-track s, cross-track c, heading error psi, odometry scale k.

Closures are abstract measurements, not image or field matching:

* thermal keyframe: (s, c) with sigma 0.3-1.2 m, dropout, an outage window, a footprint limit on |c|,
  and false closures (self-similar terrain) at a given rate;
* magnetic profile (|B| - IGRF over a 5-10 km window): along-track only, a multimodal likelihood
  (pessimistic scenario A / optimistic B from docs/research/loop-closure-scheme.md sec. 1.5-1.6).

Guidance: the repeat vehicle steers onto the teach track using its *own* estimate (ideal, lag-free control).
The relative-error dynamics are unchanged by a known control input, so the filters run in the uncontrolled
frame; what the control changes is closure availability: a thermal keyframe is found only while the actual
offset from the teach track, i.e. the estimation error |c - c_hat| (and |s - s_hat| for the keyframe search),
is inside the footprint. This makes availability depend on each filter, as in a real closed loop.

Not modelled: Schuler oscillation and tilt (velocity comes from flow/lidar odometry, not free-inertial
integration; tilt in turns is assumed gated) - see docs/tt-filter.md, limitations.
"""

from __future__ import annotations

import math
import time
import tomllib
from dataclasses import asdict, dataclass, field

import numpy as np

from .tensor import EKF, DenseGridFilter, FilterModel, GridSpec, ParticleFilter, TTGridFilter
from .tensor.gridfilter import hpd_contains

MAG_PRESETS = {
    # loop-closure-scheme.md sec. 1.5 (correlated residual, L = 10 km, low-pass matcher) and sec. 1.6
    "A": dict(mag_sigma_m=100.0, mag_gross_rate=0.34, mag_side_peaks=1, mag_side_weight=0.3,
              mag_side_offset_m=(100.0, 400.0)),
    "B": dict(mag_sigma_m=10.0, mag_gross_rate=0.0, mag_side_peaks=1, mag_side_weight=0.15,
              mag_side_offset_m=(435.0, 900.0)),
}


@dataclass
class TRScenario:
    name: str = "teach-repeat"
    speed: float = 20.0
    altitude_m: float = 100.0
    duration_s: float = 1200.0
    dt: float = 1.0
    runs: int = 50
    seed: int = 1
    # heading (relative repeat - teach): temporal GM of both passes; the spatial part is common-mode
    heading_sigma_deg: float = 1.4
    heading_tau_s: float = 1200.0
    heading_ell_m: float = 5000.0
    heading_spatial_residual_deg: float = 0.0
    # odometry
    flow_scale_err: float = 0.012
    flow_scale_rw: float = 1e-4
    flow_noise_frac: float = 0.012
    init_pos_sigma_m: float = 10.0
    # thermal closures
    loop_closure_sigma_m: tuple = (0.3, 1.2)
    closure_every_s: float = 10.0
    closure_dropout: float = 0.3
    thermal_tolerance_m: float = 54.0
    thermal_search_s_m: float = 200.0
    thermal_outage_s: tuple = (400.0, 520.0)
    false_closure_rate: float = 0.10
    false_offset_m: tuple = (40.0, 300.0)
    # magnetic profile
    mag_scenario: str = "A"
    win_s: float = 250.0
    mag_every_s: float = 250.0
    mag_sigma_m: float | None = None
    mag_gross_rate: float | None = None
    mag_side_peaks: int | None = None
    mag_side_weight: float | None = None
    mag_side_offset_m: tuple | None = None
    # filters
    filters: list = field(default_factory=lambda: ["tt16", "pf2000", "ekf"])
    grid: dict = field(default_factory=dict)
    eps: float = 1e-3

    def __post_init__(self):
        for k, v in MAG_PRESETS[self.mag_scenario].items():
            if getattr(self, k) is None:
                setattr(self, k, v)
        for k in ("loop_closure_sigma_m", "thermal_outage_s", "false_offset_m", "mag_side_offset_m"):
            setattr(self, k, tuple(getattr(self, k)))

    @classmethod
    def from_toml(cls, path) -> TRScenario:
        with open(path, "rb") as f:
            d = tomllib.load(f)
        d.pop("sources", None)
        return cls(**d)

    def model(self) -> FilterModel:
        return FilterModel(speed=self.speed, heading_sigma_deg=self.heading_sigma_deg, heading_tau_s=self.heading_tau_s,
                           k_sigma0=self.flow_scale_err, k_rw_per_rts=self.flow_scale_rw,
                           odo_noise_m_rts=self.flow_noise_frac * self.speed, init_pos_sigma_m=self.init_pos_sigma_m)

    def grid_spec(self) -> GridSpec:
        g = dict(self.grid)
        if "k_half" not in g:
            g["k_half"] = max(0.03, 3 * self.flow_scale_err)
            g["k_step"] = g["k_half"] / 12
        if "psi_half_deg" not in g and self.heading_sigma_deg < 1.0:
            g["psi_half_deg"] = max(1.0, 4 * self.heading_sigma_deg)
            g["psi_step_deg"] = g["psi_half_deg"] / 20
        return GridSpec(**g)


def gm_series(n, dt, sigma, tau, rng):
    a = math.exp(-dt / tau)
    x = np.empty(n)
    x[0] = rng.normal(0, sigma)
    q = sigma * math.sqrt(1 - a * a)
    for i in range(1, n):
        x[i] = a * x[i - 1] + rng.normal(0, q)
    return x


def make_truth(sc: TRScenario, rng):
    n = int(round(sc.duration_s / sc.dt)) + 1
    v, dt = sc.speed, sc.dt
    psi = gm_series(n, dt, math.radians(sc.heading_sigma_deg), sc.heading_tau_s, rng)
    if sc.heading_spatial_residual_deg > 0:
        psi += gm_series(n, dt, math.radians(sc.heading_spatial_residual_deg), sc.heading_ell_m / v, rng)
    k = rng.normal(0, sc.flow_scale_err) + np.cumsum(rng.normal(0, sc.flow_scale_rw * math.sqrt(dt), n))
    q = sc.flow_noise_frac * v * math.sqrt(dt)
    s = np.empty(n)
    c = np.empty(n)
    s[0], c[0] = rng.normal(0, sc.init_pos_sigma_m, 2)
    for i in range(1, n):
        s[i] = s[i - 1] + v * dt * k[i - 1] + rng.normal(0, q)
        c[i] = c[i - 1] + v * dt * math.sin(psi[i - 1]) + rng.normal(0, q)
    return dict(t=np.arange(n) * dt, s=s, c=c, psi=psi, k=k)


def make_events(sc: TRScenario, tr, rng):
    """Closure events: list of (step, kind, comps, pi0, is_false)."""
    ev = []
    n = len(tr["t"])
    every = max(1, int(round(sc.closure_every_s / sc.dt)))
    o0, o1 = sc.thermal_outage_s
    for i in range(every, n, every):
        t = tr["t"][i]
        if o0 <= t < o1 or rng.random() < sc.closure_dropout:
            continue
        sig = rng.uniform(*sc.loop_closure_sigma_m)
        zs, zc = tr["s"][i] + rng.normal(0, sig), tr["c"][i] + rng.normal(0, sig)
        false = rng.random() < sc.false_closure_rate
        if false:
            zs += rng.choice([-1, 1]) * rng.uniform(*sc.false_offset_m)
            zc += rng.uniform(-50, 50)
        ev.append((i, "thermal", [(1.0, zs, sig, zc, sig)], max(sc.false_closure_rate, 0.02), false))
    first = int(round(sc.win_s / sc.dt))
    step = max(1, int(round(sc.mag_every_s / sc.dt)))
    for i in range(first, n, step):
        st = tr["s"][i]
        e = rng.normal(0, sc.mag_sigma_m)
        comps = []
        false = rng.random() < sc.mag_gross_rate
        if false:  # main-lobe threshold error: the best peak is wrong, the true one survives with less weight
            comps.append((1.0, st + rng.choice([-1, 1]) * rng.uniform(100, 400), sc.mag_sigma_m, None, None))
            comps.append((0.5, st + e, sc.mag_sigma_m, None, None))
        else:
            comps.append((1.0, st + e, sc.mag_sigma_m, None, None))
        for _ in range(sc.mag_side_peaks):
            comps.append((sc.mag_side_weight, st + rng.choice([-1, 1]) * rng.uniform(*sc.mag_side_offset_m),
                          sc.mag_sigma_m, None, None))
        ev.append((i, "mag", comps, min(0.5, sc.mag_gross_rate + 0.05), false))
    ev.sort(key=lambda x: x[0])
    return ev


def build_filter(key: str, sc: TRScenario, seed: int):
    m, g = sc.model(), sc.grid_spec()
    if key.startswith("tt"):
        r = int(key[2:] or 16)
        return TTGridFilter(m, g, sc.dt, eps=sc.eps, rmax=r, rmax_multi=max(r, int(round(1.5 * r))))
    if key == "dense":
        return DenseGridFilter(m, g, sc.dt)
    if key.startswith("pf"):
        n_s, n_c = g.shape[1], g.shape[2]
        return ParticleFilter(m, int(key[2:] or 2000), sc.dt, seed=seed,
                              area_m2=n_s * g.s_step_m * n_c * g.c_step_m, len_m=n_s * g.s_step_m,
                              hpd_step_m=g.s_step_m)
    if key == "ekf":
        return EKF(m, sc.dt)
    raise ValueError(key)


def recovery_times(err_step, false_steps, dt, rel=1.5, abs_m=5.0):
    """Seconds until the error returns to max(rel * e_before, e_before + abs_m) after each used false closure.
    0 means the false closure did no visible harm; a run that never recovers is censored at the end."""
    out = []
    n = len(err_step)
    for i in false_steps:
        e0 = err_step[i - 1] if i > 1 else err_step[i]
        lim = max(rel * e0, e0 + abs_m)
        j = i
        while j < n and err_step[j] > lim:
            j += 1
        out.append(float((j - i) * dt))
    return out


def run_once(sc: TRScenario, run: int, record_every: int = 10) -> dict:
    rng = np.random.default_rng([sc.seed, run])
    tr = make_truth(sc, rng)
    ev = make_events(sc, tr, rng)
    by_step = {}
    for e in ev:
        by_step.setdefault(e[0], []).append(e)
    n = len(tr["t"])
    out = {"run": run, "n_false_thermal": sum(1 for e in ev if e[1] == "thermal" and e[4]),
           "n_thermal": sum(1 for e in ev if e[1] == "thermal"), "n_mag": sum(1 for e in ev if e[1] == "mag")}
    for key in sc.filters:
        f = build_filter(key, sc, seed=run)
        err, nees_p, nees_psi, cov_g, cov_h, sig = [], [], [], [], [], []
        used = {"thermal": 0, "thermal_false": 0, "mag": 0, "thermal_out_of_footprint": 0}
        err_step = np.empty(n)
        false_steps = []
        t0 = time.perf_counter()
        for i in range(1, n):
            f.predict()
            for _, kind, comps, pi0, is_false in by_step.get(i, []):
                if kind == "thermal":
                    m = f.mean_sc()
                    if (abs(tr["c"][i] - m[1]) > sc.thermal_tolerance_m
                            or abs(tr["s"][i] - m[0]) > sc.thermal_search_s_m):
                        used["thermal_out_of_footprint"] += 1
                        continue
                    used["thermal"] += 1
                    used["thermal_false"] += int(is_false)
                    if is_false:
                        false_steps.append(i)
                else:
                    used["mag"] += 1
                f.update(comps, pi0, axes="sc" if kind == "thermal" else "s")
            err_step[i] = float(np.hypot(*(f.mean_sc() - np.array([tr["s"][i], tr["c"][i]]))))
            if i % record_every == 0 or i == n - 1:
                est = f.estimate()
                d = est.mean[:2] - np.array([tr["s"][i], tr["c"][i]])
                P = est.cov_pos
                np_ = float(d @ np.linalg.solve(P, d))
                dpsi = est.mean[2] - tr["psi"][i]
                err.append(float(np.hypot(*d)))
                nees_p.append(np_)
                nees_psi.append(float(dpsi**2 / est.var_psi))
                cov_g.append(np_ <= 5.991)
                sig.append(float(math.sqrt(np.trace(P))))
                if est.marg_sc is not None:
                    h = est.s_nodes[1] - est.s_nodes[0]
                    ii = int(round((tr["s"][i] - est.s_nodes[0]) / h))
                    jj = int(round((tr["c"][i] - est.c_nodes[0]) / (est.c_nodes[1] - est.c_nodes[0])))
                    cov_h.append(hpd_contains(est.marg_sc, ii, jj))
                else:
                    cov_h.append(np_ <= 5.991)
        wall = time.perf_counter() - t0
        rec = recovery_times(err_step, false_steps, sc.dt)
        e = np.array(err)
        npos = np.array(nees_p)
        lock = bool(np.any((e > 30.0) & (npos > 50.0)))
        lg = f.log
        out[key] = dict(final_err=float(e[-1]), used=used, recovery_s=rec,
                        rmse=float(np.sqrt(np.mean(err_step[1:] ** 2))), max_err=float(np.max(err_step[1:])),
                        err=e.tolist(), nees_pos=float(np.mean(npos)),
                        nees_pos_median=float(np.median(npos)), nees_psi=float(np.mean(nees_psi)),
                        nees_psi_median=float(np.median(nees_psi)),
                        cover_gauss=float(np.mean(cov_g)), cover_hpd=float(np.mean(cov_h)), false_lock=lock,
                        claimed_sigma_final=float(sig[-1]),
                        t_predict_ms=1e3 * float(np.median(lg.t_predict)) if lg.t_predict else None,
                        t_update_ms=1e3 * float(np.median(lg.t_update)) if lg.t_update else None,
                        t_update_p90_ms=1e3 * float(np.percentile(lg.t_update, 90)) if lg.t_update else None,
                        wall_s=wall, mem_bytes=f.memory_bytes(),
                        rank_max=int(max(lg.ranks)) if lg.ranks else None,
                        rank_median=float(np.median(lg.ranks)) if lg.ranks else None,
                        round_loss_max=float(max(lg.round_loss)) if lg.round_loss else None,
                        neg_mass_max=float(max(lg.neg_mass)) if lg.neg_mass else None,
                        edge_loss=float(lg.edge_loss),
                        nan=bool(not np.all(np.isfinite(e))))
    return out


def _boot_ci(x, fn, rng, n=1000):
    x = np.asarray(x)
    vals = [fn(rng.choice(x, len(x))) for _ in range(n)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarise(sc: TRScenario, results: list) -> dict:
    rng = np.random.default_rng(0)
    summ = {}
    for key in sc.filters:
        rs = [r[key] for r in results]
        fe = np.array([r["final_err"] for r in rs])
        recs = [x for r in rs for x in r["recovery_s"]]
        summ[key] = dict(
            runs=len(rs),
            final_err_median=float(np.median(fe)), final_err_median_ci95=_boot_ci(fe, np.median, rng),
            final_err_p90=float(np.percentile(fe, 90)),
            final_err_p90_ci95=_boot_ci(fe, lambda a: np.percentile(a, 90), rng),
            rms_err_all_steps=float(np.sqrt(np.mean(np.concatenate([np.array(r["err"]) ** 2 for r in rs])))),
            nees_pos_mean=float(np.mean([r["nees_pos"] for r in rs])),
            nees_pos_median=float(np.median([r["nees_pos_median"] for r in rs])),
            nees_psi_mean=float(np.mean([r["nees_psi"] for r in rs])),
            cover_gauss_95=float(np.mean([r["cover_gauss"] for r in rs])),
            cover_hpd_95=float(np.mean([r["cover_hpd"] for r in rs])),
            false_lock_frac=float(np.mean([r["false_lock"] for r in rs])),
            t_predict_ms=float(np.median([r["t_predict_ms"] for r in rs])),
            t_update_ms=float(np.median([r["t_update_ms"] for r in rs])),
            t_update_p90_ms=float(np.median([r["t_update_p90_ms"] for r in rs])),
            mem_kib=float(np.median([r["mem_bytes"] for r in rs]) / 1024),
            rank_max=max((r["rank_max"] or 0) for r in rs) or None,
            rank_median=float(np.median([r["rank_median"] for r in rs])) if rs[0]["rank_median"] is not None else None,
            round_loss_max=max((r["round_loss_max"] or 0) for r in rs),
            neg_mass_max=max((r["neg_mass_max"] or 0) for r in rs),
            edge_loss_max=max(r["edge_loss"] for r in rs),
            any_nan=any(r["nan"] for r in rs),
            rmse_median=float(np.median([r["rmse"] for r in rs])),
            rmse_median_ci95=_boot_ci([r["rmse"] for r in rs], np.median, rng),
            max_err_p90=float(np.percentile([r["max_err"] for r in rs], 90)),
            recovery_s_median=float(np.median(recs)) if recs else None,
            recovery_s_p90=float(np.percentile(recs, 90)) if recs else None,
            recovery_n=len(recs),
            recovery_s_max=float(max(recs)) if recs else None,
            recovery_harmful_frac=float(np.mean([x > 0 for x in recs])) if recs else None,
            diverged_frac=float(np.mean(fe > 30.0)),
            nees_psi_median=float(np.median([r["nees_psi_median"] for r in rs])),
            thermal_used_per_run=float(np.mean([r["used"]["thermal"] for r in rs])),
            thermal_lost_footprint_per_run=float(np.mean([r["used"]["thermal_out_of_footprint"] for r in rs])),
            runs_lost_footprint=float(np.mean([r["used"]["thermal_out_of_footprint"] > 0 for r in rs])),
        )
    summ["_events"] = dict(thermal_per_run=float(np.mean([r["n_thermal"] for r in results])),
                           false_thermal_per_run=float(np.mean([r["n_false_thermal"] for r in results])),
                           mag_per_run=float(np.mean([r["n_mag"] for r in results])))
    return summ


def _worker(args):
    sc, run = args
    return run_once(sc, run)


def monte_carlo(sc: TRScenario, processes: int | None = None) -> tuple[dict, list]:
    import multiprocessing as mp

    jobs = [(sc, r) for r in range(sc.runs)]
    if processes == 1:
        res = [_worker(j) for j in jobs]
    else:
        with mp.get_context("fork").Pool(processes) as pool:
            res = pool.map(_worker, jobs)
    return summarise(sc, res), res


def scenario_dict(sc: TRScenario) -> dict:
    return asdict(sc)
