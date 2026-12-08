"""Tensor-train (TT) grid filter for teach-and-repeat navigation without GNSS and without maps.

* :mod:`quanav.tensor.tt` - TT toolkit (rank-1 build, sums, Hadamard products, mode maps, TT-SVD rounding).
* :mod:`quanav.tensor.gridfilter` - TT filter over (k, s, c, psi) and the dense-grid reference.
* :mod:`quanav.tensor.baselines` - EKF with a chi^2 gate and a particle filter on the same model.

Quantum-inspired only in the sense of the MPS / tensor-network mathematics; pure numpy, runs on a CPU.
"""

from .baselines import EKF, ParticleFilter
from .gridfilter import DenseGridFilter, GridSpec, TTGridFilter
from .model import FilterModel

__all__ = ["EKF", "DenseGridFilter", "FilterModel", "GridSpec", "ParticleFilter", "TTGridFilter"]
