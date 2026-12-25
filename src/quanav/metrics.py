"""Trajectory metrics: ATE, RPE and (normalised) NEES.

ATE  — Absolute Trajectory Error after a rigid SE(2) alignment of the
       estimate to the truth (Umeyama, no scale).
RPE  — Relative Pose Error over a fixed time interval Δ.
NEES — Normalised estimation error squared; we report NEES / dim so a
       consistent filter sits near 1.0.
"""

from __future__ import annotations

import math

import numpy as np

from .se23 import wrap_pi


def umeyama_se2(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid SE(2) map taking ``src`` (N,2) onto ``dst`` (N,2). Returns R, t."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    mu_s, mu_d = src.mean(axis=0), dst.mean(axis=0)
    X, Y = src - mu_s, dst - mu_d
    U, _, Vt = np.linalg.svd(X.T @ Y)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    t = mu_d - R @ mu_s
    return R, t


def ate(est_xy: np.ndarray, truth_xy: np.ndarray, align: bool = True) -> dict:
    est = np.asarray(est_xy, float)[:, :2]
    tru = np.asarray(truth_xy, float)[:, :2]
    n = min(len(est), len(tru))
    est, tru = est[:n], tru[:n]
    if align and n >= 3:
        R, t = umeyama_se2(est, tru)
        aligned = (R @ est.T).T + t
    else:
        aligned = est
    e = np.linalg.norm(aligned - tru, axis=1)
    return {
        "rmse_m": float(np.sqrt(np.mean(e**2))),
        "mean_m": float(np.mean(e)),
        "median_m": float(np.median(e)),
        "max_m": float(np.max(e)),
        "n": int(n),
        "aligned": bool(align),
    }


def rpe(est_xy: np.ndarray, truth_xy: np.ndarray, delta: int = 10,
        est_yaw: np.ndarray | None = None, truth_yaw: np.ndarray | None = None) -> dict:
    est = np.asarray(est_xy, float)[:, :2]
    tru = np.asarray(truth_xy, float)[:, :2]
    n = min(len(est), len(tru))
    if n <= delta:
        raise ValueError("trajectory shorter than RPE interval")
    trans, rot = [], []
    for i in range(n - delta):
        de = est[i + delta] - est[i]
        dt = tru[i + delta] - tru[i]
        trans.append(float(np.linalg.norm(de - dt)))
        if est_yaw is not None and truth_yaw is not None:
            ye = wrap_pi(float(est_yaw[i + delta] - est_yaw[i]))
            yt = wrap_pi(float(truth_yaw[i + delta] - truth_yaw[i]))
            rot.append(abs(wrap_pi(ye - yt)))
    trans = np.asarray(trans)
    out = {
        "delta_steps": int(delta),
        "trans_rmse_m": float(np.sqrt(np.mean(trans**2))),
        "trans_mean_m": float(np.mean(trans)),
        "trans_median_m": float(np.median(trans)),
        "n": int(len(trans)),
    }
    if rot:
        rot = np.asarray(rot)
        out["rot_rmse_deg"] = float(math.degrees(np.sqrt(np.mean(rot**2))))
        out["rot_mean_deg"] = float(math.degrees(np.mean(rot)))
    return out


def nees_stats(values: np.ndarray) -> dict:
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return {
        "mean": float(np.mean(v)) if len(v) else float("nan"),
        "median": float(np.median(v)) if len(v) else float("nan"),
        "p90": float(np.percentile(v, 90)) if len(v) else float("nan"),
        "n": int(len(v)),
        "target": 1.0,
    }
