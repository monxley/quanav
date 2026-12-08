"""Side check for docs/ml-wind.md: is the wind CHANGE over a 10 s window observable by a linear model?

dw = w(end) - w(start) = dv_g - dv_a. The features contain the INS velocity change dv_g and the air velocity at the
window end, but not at the window start. Adding the specific force of the first second of the window (the missing
v_a(start) through the drag relation) should make dw observable if the explanation is right; the wind LEVEL stays
unobservable in both cases.
"""

import numpy as np

from quanav.ml.features import build_windows
from quanav.ml.flight import FlightConfig, SensorParams, simulate


def first_second_force(sim, meta, fs=10):
    return np.stack([sim["f_b"][f, k - 100:k - 100 + fs].mean(0) for f, k in zip(meta["flight"], meta["k"],
                                                                                strict=True)])


def run(tilt_deg: float, with_start: bool):
    sp = SensorParams(tilt_err_deg=tilt_deg)
    tr = simulate(FlightConfig(n=40, duration=150, seed=31, sensors=sp))
    te = simulate(FlightConfig(n=16, duration=150, seed=32, sensors=sp))
    Xtr, Ytr, mtr = build_windows(tr)
    Xte, Yte, mte = build_windows(te)
    if with_start:
        Xtr = np.c_[Xtr, first_second_force(tr, mtr)]
        Xte = np.c_[Xte, first_second_force(te, mte)]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    A = np.c_[(Xtr - mu) / sd, np.ones(len(Xtr))]
    out = {}
    for name, sl in (("wind level", slice(2, 4)), ("wind change dw", slice(4, 6))):
        c = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ Ytr[:, sl])
        p = np.c_[(Xte - mu) / sd, np.ones(len(Xte))] @ c
        rm = np.sqrt(np.mean((p - Yte[:, sl]) ** 2))
        r0 = np.sqrt(np.mean((Ytr[:, sl].mean(0) - Yte[:, sl]) ** 2))
        out[name] = f"ridge {rm:.3f} vs prior {r0:.3f} m/s"
    return out


if __name__ == "__main__":
    for tilt in (0.3, 0.02):
        for ws in (False, True):
            print(f"tilt error {tilt} deg, start-of-window force {'ON ' if ws else 'off'}: {run(tilt, ws)}")
