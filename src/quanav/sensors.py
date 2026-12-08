"""Pluggable sensor interface.

Every sensor in Quanav implements :class:`Sensor`. To use your own hardware,
either build a :class:`NoiseIMU` / :class:`NoiseMagnetometer` from datasheet
numbers, or subclass :class:`IMUSensor` / :class:`MagnetometerSensor`
(e.g. to replay real samples from a flight log).

Units inside the simulator are SI: m, s, rad, m/s^2, nT.
The simulation is planar (north/east + yaw); roll and pitch are assumed to be
held by the autopilot's AHRS. See docs/model.md.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

G0 = 9.80665
DEG = math.pi / 180.0
UG = 1e-6 * G0  # one micro-g in m/s^2


class Sensor(ABC):
    """Base class: a named sensor that can be reset for a new Monte Carlo run."""

    name: str = "sensor"

    def reset(self, rng: np.random.Generator) -> None:  # pragma: no cover - default no-op
        """Draw new random turn-on state (biases etc.)."""


class IMUSensor(Sensor):
    """Planar IMU: body-frame forward/right specific force and yaw rate."""

    @abstractmethod
    def measure(self, accel_body: np.ndarray, yaw_rate: np.ndarray, dt: float,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Return measured (accel_body [N,2] m/s^2, yaw_rate [N] rad/s)."""


class MagnetometerSensor(Sensor):
    """Scalar total-field anomaly sensor (after platform compensation)."""

    @abstractmethod
    def measure(self, true_anomaly_nt: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return measured anomaly in nT."""

    @property
    @abstractmethod
    def noise_nt(self) -> float:
        """1-sigma white noise in nT, used by the filter."""


def _gauss_markov(n: int, dt: float, sigma: float, tau: float, x0: float,
                  rng: np.random.Generator) -> np.ndarray:
    """First-order Gauss-Markov bias process with steady-state std ``sigma``."""
    if sigma == 0.0:
        return np.full(n, x0)
    phi = math.exp(-dt / tau)
    q = sigma * math.sqrt(1.0 - phi * phi)
    w = rng.standard_normal(n) * q
    out = np.empty(n)
    x = x0
    for i in range(n):  # n is the filter-rate length, small enough
        x = phi * x + w[i]
        out[i] = x
    return out


@dataclass
class IMUSpec:
    """Datasheet-style IMU description. Every number should carry a source."""

    name: str
    gyro_arw_rad_rthz: float          # white rate noise density, rad/s/sqrt(Hz)
    gyro_bias_rad_s: float            # bias instability (1 sigma), rad/s
    accel_vrw_ms2_rthz: float         # white accel noise density, m/s^2/sqrt(Hz)
    accel_bias_ms2: float             # bias instability (1 sigma), m/s^2
    bias_tau_s: float = 600.0         # correlation time of bias process
    init_heading_sigma_rad: float = 0.5 * math.pi / 180  # yaw error at GNSS loss
    sources: dict[str, str] = field(default_factory=dict)


class NoiseIMU(IMUSensor):
    """IMU with white noise + Gauss-Markov bias, built from an :class:`IMUSpec`."""

    def __init__(self, spec: IMUSpec):
        self.spec = spec
        self.name = spec.name
        self._b0_g = 0.0
        self._b0_a = np.zeros(2)

    def reset(self, rng: np.random.Generator) -> None:
        s = self.spec
        self._b0_g = rng.normal(0.0, s.gyro_bias_rad_s)
        self._b0_a = rng.normal(0.0, s.accel_bias_ms2, size=2)

    def measure(self, accel_body, yaw_rate, dt, rng):
        s = self.spec
        n = len(yaw_rate)
        bg = _gauss_markov(n, dt, s.gyro_bias_rad_s, s.bias_tau_s, self._b0_g, rng)
        ba = np.stack([
            _gauss_markov(n, dt, s.accel_bias_ms2, s.bias_tau_s, self._b0_a[k], rng)
            for k in range(2)], axis=1)
        gw = rng.standard_normal(n) * s.gyro_arw_rad_rthz / math.sqrt(dt)
        aw = rng.standard_normal((n, 2)) * s.accel_vrw_ms2_rthz / math.sqrt(dt)
        return accel_body + ba + aw, yaw_rate + bg + gw


@dataclass
class MagSpec:
    name: str
    noise_nt: float                   # 1 sigma white noise, nT
    sources: dict[str, str] = field(default_factory=dict)


class NoiseMagnetometer(MagnetometerSensor):
    def __init__(self, spec: MagSpec):
        self.spec = spec
        self.name = spec.name

    @property
    def noise_nt(self) -> float:
        return self.spec.noise_nt

    def measure(self, true_anomaly_nt, rng):
        return true_anomaly_nt + rng.normal(0.0, self.spec.noise_nt, size=np.shape(true_anomaly_nt))
