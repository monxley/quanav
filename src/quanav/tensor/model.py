"""Shared error-state model for the teach-and-repeat filters.

State (the repeat pass relative to the teach pass, in the teach frame):

* ``s``   along-track position error, m
* ``c``   cross-track position error, m
* ``psi`` heading error, rad (Gauss-Markov: sigma, tau)
* ``k``   odometry (optical-flow) scale error, fraction (random walk)

Dynamics per step dt at speed v:  s += v dt k,  c += v dt sin(psi),  psi <- a psi + w,  k += w_k,
plus white odometry noise on s and c. Every filter (TT grid, dense grid, PF, EKF) uses this same model.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class FilterModel:
    speed: float = 20.0               # m/s
    heading_sigma_deg: float = 1.4    # stationary sigma of the relative heading error
    heading_tau_s: float = 1200.0     # Gauss-Markov correlation time
    k_sigma0: float = 0.012           # initial sigma of the odometry scale error (1.2 %)
    k_rw_per_rts: float = 1e-4        # random walk of the scale error, 1/sqrt(s)
    odo_noise_m_rts: float = 0.24     # white odometry noise, m/sqrt(s) (flow_noise_frac 0.012 x 20 m/s)
    init_pos_sigma_m: float = 10.0    # s, c at the start of the repeat pass

    @property
    def heading_sigma(self) -> float:
        return math.radians(self.heading_sigma_deg)

    def gm_decay(self, dt: float) -> float:
        return math.exp(-dt / self.heading_tau_s)

    def gm_q(self, dt: float) -> float:
        a = self.gm_decay(dt)
        return self.heading_sigma**2 * (1 - a * a)
