"""Tensor-train filter as a global multimodal recovery / relocalization detector.

The RI-EKF is the local tracker. When its confidence drops (position or
heading covariance grows, or a burst of gated innovations), the existing
TT grid filter is run on a local (s, c, ψ) window. If the TT posterior
is multimodal, or its mean disagrees with the EKF beyond the EKF
covariance, the detector reports a lost-track / relocalization event
and can snap the EKF position to the dominant TT mode.

The TT mathematics is unchanged (`quanav.tensor`); this module only
decides *when* to call it and how to read the modes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .riekf import IX_P, RightInvariantEKF
from .tensor.baselines import EKF as RelativeEKF
from .tensor.gridfilter import GridSpec, TTGridFilter, count_peaks
from .tensor.model import FilterModel


@dataclass
class RecoveryConfig:
    pos_sigma_m: float = 12.0
    yaw_sigma_deg: float = 6.0
    min_confidence: float = 0.35
    disagree_m: float = 8.0
    tt_rank: int = 8
    grid_half_m: float = 40.0
    grid_step_m: float = 5.0


class RecoveryDetector:
    def __init__(self, cfg: RecoveryConfig | None = None):
        self.cfg = cfg or RecoveryConfig()
        self.events: list[dict] = []

    def local_confidence(self, ekf: RightInvariantEKF) -> float:
        return ekf.confidence()

    def needs_recovery(self, ekf: RightInvariantEKF) -> bool:
        pos_sig = math.sqrt(max(float(np.trace(ekf.P[IX_P, IX_P]) / 3.0), 0.0))
        yaw_sig = math.degrees(math.sqrt(max(float(ekf.P[2, 2] + ekf.P[15, 15]), 0.0)))
        return (pos_sig > self.cfg.pos_sigma_m
                or yaw_sig > self.cfg.yaw_sigma_deg
                or ekf.confidence() < self.cfg.min_confidence)

    def _tt(self) -> TTGridFilter:
        model = FilterModel(speed=18.0, init_pos_sigma_m=self.cfg.grid_half_m / 3.0,
                            heading_sigma_deg=3.0)
        g = GridSpec(s_half_m=self.cfg.grid_half_m, s_step_m=self.cfg.grid_step_m,
                     c_half_m=self.cfg.grid_half_m, c_step_m=self.cfg.grid_step_m,
                     psi_half_deg=6.0, psi_step_deg=0.5, k_half=0.03, k_step=0.005)
        return TTGridFilter(model, g, dt=1.0, eps=1e-3, rmax=self.cfg.tt_rank,
                            rmax_multi=max(self.cfg.tt_rank, 12))

    def evaluate(self, ekf: RightInvariantEKF, comps, pi0: float = 0.08) -> dict:
        """Run one TT update from a multimodal closure likelihood.

        ``comps`` is the teach-repeat mixture list
        ``(weight, s, σs, c, σc)`` in a local frame whose origin is the
        current EKF position.
        """
        tt = self._tt()
        tt.update(comps, pi0, axes="sc")
        est = tt.estimate()
        peaks = 1
        if est.marg_sc is not None:
            peaks = int(count_peaks(np.clip(est.marg_sc, 0, None).sum(axis=1)))
        mean = est.mean[:2]
        ekf_local = np.zeros(2)
        disagree = float(np.linalg.norm(mean - ekf_local))
        multimodal = peaks >= 2
        lost = self.needs_recovery(ekf) or disagree > self.cfg.disagree_m or multimodal
        report = {
            "needs_recovery": bool(lost),
            "multimodal": bool(multimodal),
            "peaks": peaks,
            "tt_mean_sc": [float(mean[0]), float(mean[1])],
            "disagree_m": disagree,
            "confidence": ekf.confidence(),
            "relocalized": False,
        }
        if lost and not multimodal and disagree > self.cfg.disagree_m:
            # snap horizontal position toward the TT mode (NED: x=north≈s, y=east≈c)
            ekf.p[0] += float(mean[0])
            ekf.p[1] += float(mean[1])
            report["relocalized"] = True
        self.events.append(report)
        return report


def detect_false_unimodal_lock(true_sc, false_sc, ekf_on_false: bool = True) -> dict:
    """Synthetic check: TT sees two modes; a unimodal EKF can lock onto the wrong one."""
    model = FilterModel(init_pos_sigma_m=15.0)
    g = GridSpec(s_half_m=50, s_step_m=5, c_half_m=50, c_step_m=5,
                 psi_half_deg=4, psi_step_deg=0.5, k_half=0.03, k_step=0.01)
    tt = TTGridFilter(model, g, 1.0, eps=1e-3, rmax=8, rmax_multi=12)
    ekf = RelativeEKF(model, 1.0)
    comps = [
        (1.0, float(true_sc[0]), 1.2, float(true_sc[1]), 1.2),
        (0.85, float(false_sc[0]), 1.2, float(false_sc[1]), 1.2),
    ]
    tt.update(comps, 0.05, "sc")
    ekf.update(comps, 0.05, "sc")
    est = tt.estimate()
    peaks = int(count_peaks(np.clip(est.marg_sc, 0, None).sum(axis=1))) if est.marg_sc is not None else 1
    tt_err = float(np.linalg.norm(est.mean[:2] - np.asarray(true_sc, float)))
    ekf_err = float(np.linalg.norm(ekf.mean_sc() - np.asarray(true_sc, float)))
    return {
        "tt_peaks": peaks,
        "tt_err_m": tt_err,
        "ekf_err_m": ekf_err,
        "ekf_on_false": bool(ekf_on_false and ekf_err > tt_err + 2.0),
        "multimodal": peaks >= 2,
    }
