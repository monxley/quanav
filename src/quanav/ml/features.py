"""Windowed features (what an on-board estimator may see) and labels (truth, evaluation only)."""

from __future__ import annotations

import numpy as np

from .flight import G

WINDOW_S = 10.0
LAST_S = 1.0
FEATURE_NAMES: list[str] = []


def _names() -> list[str]:
    n = []
    n += [f"f_last_{a}" for a in "xyz"]
    n += [f"f_win_{a}" for a in "xyz"]
    n += [f"f_std_{a}" for a in "xyz"]
    n += [f"gyro_last_{a}" for a in "xyz"]
    n += [f"gyro_std_{a}" for a in "xyz"]
    n += ["roll_last", "pitch_last", "roll_std", "pitch_std"]
    n += ["sin_yaw", "cos_yaw", "yaw_change"]
    n += ["c_cmd_last", "rpm_last", "cur_last", "rpm_std"]
    n += ["baro_slope"]
    n += ["dv_ins_e", "dv_ins_n"]
    return n


FEATURE_NAMES = _names()
N_FEATURES = len(FEATURE_NAMES)      # 29 real features, zero-padded
N_PAD = 32                            # padded for TT shapes (4 x 8)
TARGET_NAMES = ["va_Lx", "va_Ly", "w_e", "w_n", "dw_e", "dw_n"]


def build_windows(sim: dict[str, np.ndarray], stride_s: float = 5.0, start_s: float | None = None,
                  ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Cut sliding windows from ``simulate()`` output.

    Returns ``X`` (M, 32) and ``Y`` (M, 6). Targets: horizontal air velocity in the yaw-aligned level frame (2),
    world-frame wind at the window end (2), wind change over the window (2). ``meta`` holds the flight index and the
    time index of every window.
    """
    fs = float(sim["fs"])
    W = int(WINDOW_S * fs)
    L = int(LAST_S * fs)
    stride = int(stride_s * fs)
    n, T = sim["roll_m"].shape
    k0 = W if start_s is None else max(W, int(start_s * fs))
    ends = np.arange(k0, T, stride)
    f = sim["f_b"]
    gy = sim["gyro"]
    rm, pm, ym = sim["roll_m"], sim["pitch_m"], sim["yaw_m"]
    # world-frame acceleration from the measured attitude, integrated: INS velocity change
    cr, sr, cp, sp_ = np.cos(rm), np.sin(rm), np.cos(pm), np.sin(pm)
    cy, sy = np.cos(ym), np.sin(ym)
    # R = Rz(yaw) Rx(roll) Ry(pitch); level-frame specific force first, then yaw
    fx, fy, fz = f[..., 0], f[..., 1], f[..., 2]
    lx = cp * fx + sp_ * fz
    ly = sr * sp_ * fx + cr * fy - sr * cp * fz
    ax = cy * lx - sy * ly
    ay = sy * lx + cy * ly
    cs_x = np.concatenate([np.zeros((n, 1)), np.cumsum(ax, axis=1)], axis=1) / fs
    cs_y = np.concatenate([np.zeros((n, 1)), np.cumsum(ay, axis=1)], axis=1) / fs
    meta_f, meta_k = [], []
    rows = []
    for e in ends:
        sl_w = slice(e - W, e)
        sl_l = slice(e - L, e)
        fl = f[:, sl_l].mean(1)
        fw = f[:, sl_w].mean(1)
        fs_ = f[:, sl_w].std(1)
        gl = gy[:, sl_l].mean(1)
        gs = gy[:, sl_w].std(1)
        tt = np.arange(W) / fs
        tt = tt - tt.mean()
        z = sim["baro_z"][:, sl_w]
        slope = (z * tt).sum(1) / (tt**2).sum()
        dv = np.stack([cs_x[:, e] - cs_x[:, e - W], cs_y[:, e] - cs_y[:, e - W]], axis=1)
        yaw_e = ym[:, e - 1]
        yaw_chg = (ym[:, e - 1] - ym[:, e - W] + np.pi) % (2 * np.pi) - np.pi
        feat = np.concatenate([
            fl, fw, fs_, gl, gs,
            rm[:, sl_l].mean(1, keepdims=True), pm[:, sl_l].mean(1, keepdims=True),
            rm[:, sl_w].std(1, keepdims=True), pm[:, sl_w].std(1, keepdims=True),
            np.sin(yaw_e)[:, None], np.cos(yaw_e)[:, None], yaw_chg[:, None],
            sim["c_cmd"][:, sl_l].mean(1, keepdims=True), sim["rpm"][:, sl_l].mean(1, keepdims=True),
            sim["cur"][:, sl_l].mean(1, keepdims=True), sim["rpm"][:, sl_w].std(1, keepdims=True),
            slope[:, None], dv,
        ], axis=1)
        tgt = np.concatenate([
            sim["va_L"][:, sl_l].mean(1), sim["w"][:, sl_l].mean(1),
            sim["w"][:, sl_l].mean(1) - sim["w"][:, e - W - 0:e - W + L].mean(1) if e - W >= 0 else np.zeros((n, 2)),
        ], axis=1)
        rows.append((feat, tgt))
        meta_f.append(np.arange(n))
        meta_k.append(np.full(n, e))
    X = np.concatenate([r[0] for r in rows], axis=0)
    Y = np.concatenate([r[1] for r in rows], axis=0)
    X = np.concatenate([X, np.zeros((X.shape[0], N_PAD - X.shape[1]))], axis=1)
    meta = {"flight": np.concatenate(meta_f), "k": np.concatenate(meta_k)}
    return X, Y, meta


def hover_ratio(rpm: np.ndarray, omega_hover: float = 470.0) -> np.ndarray:
    """Rotor-speed ratio used by the physical VDM formula (Abeywardena: drag coefficient ~ sum of rotor speeds)."""
    return rpm / omega_hover


__all__ = ["FEATURE_NAMES", "N_FEATURES", "N_PAD", "TARGET_NAMES", "WINDOW_S", "build_windows", "hover_ratio", "G"]
