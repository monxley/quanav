"""Benchmark: passive air-velocity / wind estimators and 36 km out-and-back dead reckoning (synthetic).

Pipeline: simulate flights (``flight``) -> windows (``features``) -> train estimators on random-manoeuvre flights ->
test RMSE on held-out flights -> route Monte Carlo (out and back, ground velocity = rotated air-velocity estimate +
wind estimate, heading error from the AHRS / compass model) -> JSON + Markdown tables.

Run: ``python -m quanav.ml.bench --out results/ml-wind`` or ``quanav ml-wind``.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import DISCLAIMER
from .features import N_PAD, build_windows
from .flight import FlightConfig, SensorParams, VehicleParams, simulate
from .models import VDM, Net, Standardizer, make_mlp, make_tt_mlp, rmse, time_inference
from .qnn import QNNRegressor, statevector_memory_gib, time_circuit

GROUPS = {"va": slice(0, 2), "w": slice(2, 4), "dw": slice(4, 6)}


class PriorModel:
    """Predicts the training mean of every target (the best answer without information)."""

    name = "Prior (train mean)"

    def __init__(self, Y):
        self.mean = Y.mean(0)

    def predict(self, X):
        return np.tile(self.mean, (len(X), 1))

    def n_params(self):
        return 0

    def flops(self):
        return 0

    train_time_s = 0.0


class PCANet(Net):
    """MLP on the first ``n`` principal components of the standardised features (same input as the VQC)."""

    def __init__(self, n_comp: int, hidden: int, n_out: int, seed: int, name: str):
        rng = np.random.default_rng(seed)
        from .models import Dense, Tanh

        super().__init__([Dense(n_comp, hidden, rng), Tanh(), Dense(hidden, n_out, rng)], name)
        self.n_comp = n_comp

    def _proj(self, X):
        return (self.f_std(X) @ self.pc) / self.pc_scale

    def predict(self, X):
        return Net.predict(self, self._proj(X))

    def fit(self, X, Y, Xv, Yv, **kw):
        self.f_std = Standardizer.fit(X)
        Xs = self.f_std(X)
        _, _, vt = np.linalg.svd(Xs - Xs.mean(0), full_matrices=False)
        self.pc = vt[: self.n_comp].T
        self.pc_scale = (Xs @ self.pc).std(0)
        return Net.fit(self, self._proj(X), Y, self._proj(Xv), Yv, **kw)


def bootstrap_ci(x: np.ndarray, stat=np.median, n: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    boots = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return float(stat(x)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def rmse_ci(err2_by_flight: list[np.ndarray], n: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """RMSE with a flight-level bootstrap CI. ``err2_by_flight``: per flight array of squared errors."""
    rng = np.random.default_rng(seed)
    sums = np.array([e.sum() for e in err2_by_flight])
    cnts = np.array([e.size for e in err2_by_flight])
    pt = float(np.sqrt(sums.sum() / cnts.sum()))
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(sums), len(sums))
        bs.append(np.sqrt(sums[i].sum() / cnts[i].sum()))
    return pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ------------------------------------------------------------------------------------------------ data


def make_data(n_train: int, n_val: int, n_test: int, duration: float, seed: int, vehicle=None, sensors=None):
    out = {}
    for name, n, sd in (("train", n_train, seed + 1), ("val", n_val, seed + 2), ("test", n_test, seed + 3)):
        cfg = FlightConfig(n=n, duration=duration, mode="random", seed=sd,
                           vehicle=vehicle or VehicleParams(), sensors=sensors or SensorParams())
        sim = simulate(cfg)
        X, Y, meta = build_windows(sim, stride_s=5.0)
        out[name] = (X, Y, meta)
    return out


def build_models(data, args, log=print):
    Xtr, Ytr, _ = data["train"]
    Xv, Yv, _ = data["val"]
    models = [
        VDM(np.array([VehicleParams().d_nom] * 2), Ytr[:, 2:4].mean(0), "VDM-literature"),
        VDM.fit(Xtr, Ytr, "VDM-fit (LS on train logs)"),
        PriorModel(Ytr),
    ]
    nets = [
        make_mlp(N_PAD, 64, 6, 0, "MLP-64"),
        make_tt_mlp((8, 8), 4, 6, 0, "TT-MLP-64 (r=4)"),
        make_mlp(N_PAD, 256, 6, 0, "MLP-256"),
        make_tt_mlp((16, 16), 8, 6, 0, "TT-MLP-256 (r=8)"),
    ]
    for q in args.qubits:
        for h in (8, 32):
            nets.append(PCANet(q, h, 6, 0, f"MLP-PCA{q}-h{h}"))
    for net in nets:
        t0 = time.perf_counter()
        net.fit(Xtr, Ytr, Xv, Yv, epochs=args.epochs, lr=3e-3, seed=0)
        log(f"  trained {net.name:24s} params={net.n_params():6d} time={time.perf_counter() - t0:6.1f}s "
            f"epochs={len(net.history)}")
        models.append(net)
    if not args.skip_vqc:
        for q in args.qubits:
            m = QNNRegressor(q, args.layers, 6, seed=0, name=f"VQC-{q}q-L{args.layers}")
            m.fit(Xtr, Ytr, Xv, Yv, steps=args.vqc_steps, lr=0.05, batch=args.vqc_batch, seed=0)
            log(f"  trained {m.name:24s} params={m.n_params():6d} time={m.train_time_s:6.1f}s "
                f"steps={5 * len(m.history)}")
            models.append(m)
    return models


def evaluate(models, X, Y, meta, x1):
    rows = {}
    nfl = int(meta["flight"].max()) + 1
    for m in models:
        P = m.predict(X)
        r = {"params": int(m.n_params()), "flops": int(m.flops()), "train_s": float(m.train_time_s)}
        for g, sl in GROUPS.items():
            e2 = (P[:, sl] - Y[:, sl]) ** 2
            r[f"rmse_{g}"] = rmse_ci([e2[meta["flight"] == i] for i in range(nfl)])
        r["infer_us"] = time_inference(m.predict, x1)
        rows[m.name] = r
    return rows


# ------------------------------------------------------------------------------------------------ route


def _rot2(psi, v):
    c, s = np.cos(psi), np.sin(psi)
    return np.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], axis=-1)


def route_data(n_runs: int, leg_s: float, seed: int, v_cruise: float = 10.0):
    cfg = FlightConfig(n=n_runs, duration=2 * leg_s, mode="route", leg_s=leg_s, v_cruise=v_cruise, seed=seed)
    sim = simulate(cfg)
    X, Y, meta = build_windows(sim, stride_s=1.0)
    return sim, X, Y, meta


def dead_reckon(sim, meta, va_L, w, yaw_nav, n_runs, use_wind: bool, wind_scale: float = 1.0):
    """Integrate 1 Hz ground-velocity estimates. All inputs are (n_windows * n_runs, .) in window-major order."""
    ne = len(meta["k"]) // n_runs
    va = va_L.reshape(ne, n_runs, 2)
    ww = w.reshape(ne, n_runs, 2)
    psi = yaw_nav.reshape(ne, n_runs)
    v = _rot2(psi, va) + (wind_scale * ww if use_wind else 0.0)
    e = meta["k"].reshape(ne, n_runs)[:, 0]
    p0 = sim["p"][:, e[0] - 1, :2]
    est = p0[None] + np.cumsum(v, axis=0) - v[0:1]       # position estimate at each window end
    truth = np.stack([sim["p"][:, k - 1, :2] for k in e], axis=0)
    return np.linalg.norm(est - truth, axis=2)           # (ne, n_runs)


def route_benchmark(models, sim, X, Y, meta, n_runs, leg_s, log=print):
    fs = float(sim["fs"])
    ne = len(meta["k"]) // n_runs
    e = meta["k"].reshape(ne, n_runs)[:, 0]
    i_turn = int(np.argmin(np.abs(e - leg_s * fs)))
    i_end = ne - 1
    k = meta["k"]
    fl = meta["flight"]
    yaw_true = sim["yaw"][fl, k - 1]
    rng = np.random.default_rng(123)
    sgn = rng.choice([-1.0, 1.0], n_runs)
    yaw_cases = {
        "OU 0.5 deg (time-varying)": sim["yaw_m"][fl, k - 1],
        "constant 0.5 deg": yaw_true + np.deg2rad(0.5) * sgn[fl],
        "no heading error": yaw_true,
    }

    def summarise(err):
        return {"turn": bootstrap_ci(err[i_turn]), "home": bootstrap_ci(err[i_end])}

    out: dict = {"n_runs": n_runs, "leg_s": leg_s, "turn_time_s": float(e[i_turn] / fs),
                 "end_time_s": float(e[i_end] / fs)}
    vt, wt = Y[:, 0:2], Y[:, 2:4]
    # wind magnitude statistics of the runs
    out["mean_wind_speed_ms"] = float(np.linalg.norm(sim["w_mean"], axis=1).mean())
    out["true_ground_path_km"] = float(np.mean([
        np.sum(np.linalg.norm(np.diff(sim["p"][i, :, :2], axis=0), axis=1)) / 1e3 for i in range(n_runs)]))
    out["true_air_path_km"] = float(np.mean([
        np.sum(np.linalg.norm(sim["va_L"][i], axis=1)) / fs / 1e3 for i in range(n_runs)]))
    for cname, yn in yaw_cases.items():
        res = {}
        res["oracle: true air velocity, no wind estimate"] = summarise(
            dead_reckon(sim, meta, vt, wt, yn, n_runs, False))
        res["oracle: true air velocity + true wind"] = summarise(dead_reckon(sim, meta, vt, wt, yn, n_runs, True))
        for eps in (0.01, 0.03, 0.1, 0.3):
            res[f"oracle: true air velocity + wind with {int(eps * 100)}% scale error"] = summarise(
                dead_reckon(sim, meta, vt, wt, yn, n_runs, True, 1.0 - eps))
        for m in models:
            P = m.predict(X)
            res[f"{m.name} | no wind estimate"] = summarise(dead_reckon(sim, meta, P[:, 0:2], P[:, 2:4], yn,
                                                                        n_runs, False))
            res[f"{m.name} | + TRUE wind (oracle anchor)"] = summarise(
                dead_reckon(sim, meta, P[:, 0:2], wt, yn, n_runs, True))
            if not m.name.startswith(("VDM", "Prior")):
                res[f"{m.name} | + model wind"] = summarise(dead_reckon(sim, meta, P[:, 0:2], P[:, 2:4], yn,
                                                                        n_runs, True))
        out[cname] = res
        log(f"  route heading case '{cname}' done")
    # per-model RMSE on the route windows themselves
    rr = {}
    for m in models:
        P = m.predict(X)
        rr[m.name] = {"va": float(rmse(P[:, :2], Y[:, :2])), "w": float(rmse(P[:, 2:4], Y[:, 2:4]))}
    out["route_window_rmse"] = rr
    out["no_info_wind_rmse"] = float(rmse(np.zeros_like(Y[:, 2:4]), Y[:, 2:4]))
    return out


# ------------------------------------------------------------------------------------------------ radar mode


RADAR_CASES = {
    # (white sigma per 10 Hz sample [m/s], relative scale error sigma): chip-level / poor, the two assumptions of
    # docs/research/ground-velocity-no-camera.md (not measurements)
    "chip (0.05 m/s @ 10 Hz, scale 0.5 %)": (0.05, 0.005),
    "poor (0.2 m/s @ 10 Hz, scale 2 %)": (0.2, 0.02),
}
RADAR_SCHEDULES = {
    "always on": None,
    "60 s every 600 s (10 %)": (60.0, 600.0),
    "60 s every 1800 s (3.3 %)": (60.0, 1800.0),
    "one 60 s anchor at the start": (60.0, 1e9),
}


def _radar_nav(sim, meta, n_runs, va_hat, yaw_nav, radar_gL, on_mask, fs):
    """Ground velocity = radar while the radar is on; otherwise rotated air-velocity estimate + held wind, with the
    wind = (radar ground velocity - air-velocity estimate) averaged over the last radar-on segment.
    Returns the position error (ne, n_runs) and the wind estimate (ne, n_runs, 2) in the world frame."""
    ne = len(meta["k"]) // n_runs
    va = va_hat.reshape(ne, n_runs, 2)
    rg = radar_gL.reshape(ne, n_runs, 2)
    psi = yaw_nav.reshape(ne, n_runs)
    w_hold = np.zeros((n_runs, 2))
    seg_sum = np.zeros((n_runs, 2))
    seg_n = 0
    vel = np.zeros((ne, n_runs, 2))
    w_est = np.zeros((ne, n_runs, 2))
    prev_on = False
    for i in range(ne):
        if on_mask[i]:
            if not prev_on:
                seg_sum[:], seg_n = 0.0, 0
            seg_sum += _rot2(psi[i], rg[i] - va[i])
            seg_n += 1
            w_hold = seg_sum / seg_n
            vel[i] = _rot2(psi[i], rg[i])
        else:
            vel[i] = _rot2(psi[i], va[i]) + w_hold
        w_est[i] = w_hold
        prev_on = bool(on_mask[i])
    e = meta["k"].reshape(ne, n_runs)[:, 0]
    p0 = sim["p"][:, e[0] - 1, :2]
    est = p0[None] + np.cumsum(vel, axis=0) - vel[0:1]
    truth = np.stack([sim["p"][:, k - 1, :2] for k in e], axis=0)
    return np.linalg.norm(est - truth, axis=2), w_est


def radar_benchmark(models, sim, X, Y, meta, n_runs, leg_s, log=print, seed=7):
    """Mode 'wind = radar - VDM': a downward Doppler radar gives ground velocity (switched on according to a duty
    schedule, because it emits), the air-velocity estimator gives v_a, their difference is the wind that is held
    while the radar is off. Heading error: the 0.5 deg Ornstein-Uhlenbeck model of the sim (unchanged)."""
    fs = float(sim["fs"])
    ne = len(meta["k"]) // n_runs
    e = meta["k"].reshape(ne, n_runs)[:, 0]
    i_turn = int(np.argmin(np.abs(e - leg_s * fs)))
    i_end = ne - 1
    k, fl = meta["k"], meta["flight"]
    yaw_true = sim["yaw"][fl, k - 1]
    yaw_nav = sim["yaw_m"][fl, k - 1]
    # true ground velocity in the yaw-aligned level frame (mean over the last second)
    L = int(fs)
    vg = np.zeros((len(k), 2))
    for j, (f_, kk) in enumerate(zip(fl, k, strict=True)):
        vg[j] = sim["vg"][f_, kk - L:kk, :2].mean(0)
    vgL = _rot2(-yaw_true, vg)
    t_s = (e - e[0]) / fs
    wt = Y[:, 2:4].reshape(ne, n_runs, 2)
    out: dict = {"n_runs": n_runs, "leg_s": leg_s, "turn_time_s": float(e[i_turn] / fs),
                 "end_time_s": float(e[i_end] / fs)}
    rng = np.random.default_rng(seed)
    cand = [("oracle: true air velocity", None)] + [(m.name, m.predict(X)[:, 0:2]) for m in models]
    for rname, (sig10, scale_sig) in RADAR_CASES.items():
        scale = 1.0 + scale_sig * rng.standard_normal(n_runs)
        noise = sig10 / np.sqrt(fs) * rng.standard_normal((len(k), 2))
        radar = vgL * scale[fl][:, None] + noise
        res_r: dict = {}
        for sname, sched in RADAR_SCHEDULES.items():
            if sched is None:
                on = np.ones(ne, dtype=bool)
            else:
                on = (t_s % sched[1]) < sched[0]
            rows = {}
            for mname, va_hat in cand:
                vh = Y[:, 0:2] if va_hat is None else va_hat
                err, w_est = _radar_nav(sim, meta, n_runs, vh, yaw_nav, radar, on, fs)
                off = ~on
                w_rmse_off = float(np.sqrt(np.mean((w_est[off] - wt[off]) ** 2))) if off.any() else None
                w_rmse_on = float(np.sqrt(np.mean((w_est[on] - wt[on]) ** 2)))
                rows[mname] = {"turn": bootstrap_ci(err[i_turn]), "home": bootstrap_ci(err[i_end]),
                               "w_rmse_radar_on": w_rmse_on, "w_rmse_radar_off": w_rmse_off,
                               "radar_duty": float(on.mean())}
            res_r[sname] = rows
        out[rname] = res_r
        log(f"  radar case '{rname}' done")
    return out


def radar_markdown(rad: dict) -> str:
    L = ["## Radar mode: wind = radar ground velocity - estimated air velocity (held while the radar is off)", "",
         f"{rad['n_runs']} runs, 36 km out-and-back, heading error 0.5 deg OU. Median position error, m [95% CI].", ""]
    for rname in RADAR_CASES:
        for sname in RADAR_SCHEDULES:
            L += [f"### radar {rname}; schedule: {sname}", "",
                  "| air-velocity estimator | turn-around | home | wind RMSE radar off, m/s |", "|---|---|---|---|"]
            for mname, r in rad[rname][sname].items():
                off = r["w_rmse_radar_off"]
                L.append(f"| {mname} | {fmt_ci(r['turn'], 0)} | {fmt_ci(r['home'], 0)} | "
                         f"{'-' if off is None else f'{off:.2f}'} |")
            L.append("")
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------ scaling


def scaling_table(qubits: list[int], layers: int, aer_max: int, log=print) -> list[dict]:
    rows = []
    for n in qubits:
        row = {"n_qubits": n, "layers": layers, "statevector_GiB": statevector_memory_gib(n),
               "quantum_params": 2 * layers * n}
        try:
            row["numpy_1sample_s"] = time_circuit(n, layers, reps=2) if n <= 16 else None
            row["aer_1circuit_s"] = time_circuit(n, layers, reps=2, backend="aer")
        except Exception as exc:  # pragma: no cover
            row["error"] = repr(exc)
        row["grad_step_circuits_per_sample"] = 2 * row["quantum_params"]
        if row.get("aer_1circuit_s"):
            row["est_grad_step_s_batch32_aer"] = row["aer_1circuit_s"] * row["grad_step_circuits_per_sample"] * 32
        rows.append(row)
        log(f"  scaling n={n}: {row}")
    return rows


# ------------------------------------------------------------------------------------------------ report


def fmt_ci(t, nd=1, scale=1.0):
    return f"{t[0] * scale:.{nd}f} [{t[1] * scale:.{nd}f}, {t[2] * scale:.{nd}f}]"


def markdown(res: dict) -> str:
    L = ["# ml-wind benchmark (synthetic)", "", DISCLAIMER, ""]
    L += ["## Estimators on held-out random-manoeuvre flights (RMSE, m/s, 95% CI over flights)", "",
          "| model | air vel. | wind (level) | wind change / 10 s | params | MAC/sample | infer, us | train, s |",
          "|---|---|---|---|---|---|---|---|"]
    for name, r in res["models"].items():
        L.append(f"| {name} | {fmt_ci(r['rmse_va'], 2)} | {fmt_ci(r['rmse_w'], 2)} | {fmt_ci(r['rmse_dw'], 2)} | "
                 f"{r['params']} | {r['flops'] if r['flops'] >= 0 else 'n/a'} | {r['infer_us']:.0f} | "
                 f"{r['train_s']:.1f} |")
    rt = res["route"]
    L += ["", f"## 36 km out-and-back, {rt['n_runs']} runs (median position error, m, 95% bootstrap CI)", "",
          f"Leg {rt['leg_s']:.0f} s at 10 m/s commanded air speed. Mean wind {rt['mean_wind_speed_ms']:.1f} m/s. "
          f"Air path {rt['true_air_path_km']:.1f} km, ground path {rt['true_ground_path_km']:.1f} km (means).", ""]
    for cname in ("OU 0.5 deg (time-varying)", "constant 0.5 deg", "no heading error"):
        L += [f"### heading error: {cname}", "", "| variant | turn-around (t = "
              f"{rt['turn_time_s']:.0f} s) | home (t = {rt['end_time_s']:.0f} s) |", "|---|---|---|"]
        for k, v in rt[cname].items():
            L.append(f"| {k} | {fmt_ci(v['turn'], 0)} | {fmt_ci(v['home'], 0)} |")
        L.append("")
    L += ["## Statevector scaling (ground side)", "",
          "| qubits | layers | statevector, GiB | circuit params | Aer 1 circuit, s | grad step est. (batch 32), s |",
          "|---|---|---|---|---|---|"]
    for r in res["scaling"]:
        a = r.get("aer_1circuit_s")
        g = r.get("est_grad_step_s_batch32_aer")
        L.append(f"| {r['n_qubits']} | {r['layers']} | {r['statevector_GiB']:.4g} | {r['quantum_params']} | "
                 f"{a:.3g} | {g:.3g} |" if a else f"| {r['n_qubits']} | {r['layers']} | {r['statevector_GiB']:.4g} | "
                 f"{r['quantum_params']} | n/a | n/a |")
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="quanav ml-wind", description="Passive ML wind / air-velocity benchmark "
                                 "(synthetic, ground side)")
    ap.add_argument("--out", default="results/ml-wind")
    ap.add_argument("--quick", action="store_true", help="tiny run for smoke tests")
    ap.add_argument("--train-flights", type=int, default=160)
    ap.add_argument("--flight-s", type=float, default=300.0)
    ap.add_argument("--route-runs", type=int, default=30)
    ap.add_argument("--leg-s", type=float, default=1800.0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--qubits", type=lambda s: [int(x) for x in s.split(",")], default=[4, 6, 8])
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--vqc-steps", type=int, default=250)
    ap.add_argument("--vqc-batch", type=int, default=128)
    ap.add_argument("--skip-vqc", action="store_true")
    ap.add_argument("--scaling-qubits", type=lambda s: [int(x) for x in s.split(",")],
                    default=[4, 8, 12, 16, 20, 22, 24])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--radar-only", metavar="MODELS_PKL", help="load trained models from a previous run and only run "
                    "the radar-mode route benchmark (same route seed)")
    a = ap.parse_args(argv)
    if a.radar_only:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        models = pickle.loads(Path(a.radar_only).read_bytes())
        sim, Xr, Yr, mr = route_data(a.route_runs, a.leg_s, a.seed + 10)
        rad = radar_benchmark(models, sim, Xr, Yr, mr, a.route_runs, a.leg_s)
        (out / "radar.json").write_text(json.dumps(rad, indent=2, default=float))
        (out / "radar.md").write_text(radar_markdown(rad))
        print("wrote", out / "radar.json")
        return 0
    if a.quick:
        a.train_flights, a.flight_s, a.route_runs, a.leg_s, a.epochs = 12, 120.0, 4, 120.0, 20
        a.vqc_steps, a.vqc_batch, a.qubits, a.scaling_qubits = 20, 64, [4], [4, 6]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    log(f"[1/5] training/validation/test flights ({a.train_flights} train x {a.flight_s:.0f} s)")
    data = make_data(a.train_flights, max(4, a.train_flights // 4), max(4, a.train_flights // 4), a.flight_s, a.seed)
    log(f"      windows: train {len(data['train'][0])}, val {len(data['val'][0])}, test {len(data['test'][0])}")
    log("[2/5] training estimators")
    models = build_models(data, a, log)
    Xte, Yte, mte = data["test"]
    log("[3/5] held-out test metrics")
    res: dict = {"disclaimer": DISCLAIMER, "args": vars(a), "vehicle": asdict(VehicleParams()),
                 "sensors": asdict(SensorParams())}
    res["models"] = evaluate(models, Xte, Yte, mte, Xte[:1])
    (out / "models.pkl").write_bytes(pickle.dumps(models))
    log("[4/5] route Monte Carlo")
    sim, Xr, Yr, mr = route_data(a.route_runs, a.leg_s, a.seed + 10)
    res["route"] = route_benchmark(models, sim, Xr, Yr, mr, a.route_runs, a.leg_s, log)
    log("[4b/5] radar mode (wind = radar - estimated air velocity)")
    res["radar"] = radar_benchmark(models, sim, Xr, Yr, mr, a.route_runs, a.leg_s, log)
    log("[5/5] statevector scaling")
    res["scaling"] = scaling_table(a.scaling_qubits, a.layers, max(a.scaling_qubits), log)
    # Aer vs numpy agreement on test inputs (first VQC, 16 windows)
    for m in models:
        if isinstance(m, QNNRegressor):
            sub = Xte[:16]
            res.setdefault("aer_check", {})[m.name] = float(
                np.abs(m.predict(sub, "numpy") - m.predict(sub, "aer")).max())
    res["wall_time_s"] = time.time() - t0
    (out / "results.json").write_text(json.dumps(res, indent=2, default=float))
    (out / "report.md").write_text(markdown(res) + "\n" + radar_markdown(res["radar"]))
    log(f"done in {res['wall_time_s']:.0f} s -> {out}/results.json, report.md")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
