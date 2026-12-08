"""Simple planar flight trajectories (ground truth)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Trajectory:
    t: np.ndarray        # s
    pos: np.ndarray      # (N,2) north, east [m]
    vel: np.ndarray      # (N,2) [m/s]
    yaw: np.ndarray      # rad, 0 = north, positive clockwise (towards east)
    yaw_rate: np.ndarray
    accel_body: np.ndarray  # (N,2) forward, right [m/s^2]


def survey_pattern(duration_s: float, dt: float, speed: float, leg_m: float,
                   turn_radius_m: float, start=(0.0, 0.0), heading_deg: float = 0.0) -> Trajectory:
    """Lawn-mower survey: straight legs joined by alternating 180-degree turns.

    Typical of agro / inspection / mapping flights.
    """
    n = int(round(duration_s / dt)) + 1
    t = np.arange(n) * dt
    omega_turn = speed / turn_radius_m
    leg_t = leg_m / speed
    turn_t = math.pi / omega_turn
    cycle = leg_t + turn_t
    phase = t % cycle
    k = (t // cycle).astype(int)
    sign = np.where(k % 2 == 0, 1.0, -1.0)
    yaw_rate = np.where(phase >= leg_t, sign * omega_turn, 0.0)
    yaw = math.radians(heading_deg) + np.concatenate([[0.0], np.cumsum(yaw_rate[:-1]) * dt])
    vel = np.stack([speed * np.cos(yaw), speed * np.sin(yaw)], axis=1)
    steps = 0.5 * (vel[:-1] + vel[1:]) * dt  # trapezoid, consistent with the navigator
    pos = np.asarray(start, float) + np.concatenate([[np.zeros(2)], np.cumsum(steps, axis=0)])
    accel_body = np.stack([np.zeros(n), speed * yaw_rate], axis=1)  # centripetal, to the right
    return Trajectory(t, pos, vel, yaw, yaw_rate, accel_body)
