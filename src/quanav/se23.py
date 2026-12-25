"""Lie-group helpers for SO(3) and the extended pose group SE_2(3).

SE_2(3) is the matrix Lie group of 5×5 matrices

    X = [[R, v, p],
         [0, 1, 0],
         [0, 0, 1]]

with R ∈ SO(3) mapping body vectors into the navigation frame, and
v, p ∈ R³ the navigation-frame velocity and position (Barrau & Bonnabel).
The Lie algebra is 9-dimensional: ξ = (ξ_R, ξ_v, ξ_p).

Navigation frame used throughout Quanav's 3-D stack: NED
(north, east, down). Yaw 0 is north, positive towards east.
"""

from __future__ import annotations

import math

import numpy as np

G_NED = np.array([0.0, 0.0, 9.80665])


def skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, float).reshape(3)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def vee(M: np.ndarray) -> np.ndarray:
    return np.array([M[2, 1], M[0, 2], M[1, 0]], float)


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def so3_exp(phi: np.ndarray) -> np.ndarray:
    """Rodrigues exponential SO(3)."""
    phi = np.asarray(phi, float).reshape(3)
    th = float(np.linalg.norm(phi))
    K = skew(phi)
    if th < 1e-8:
        return np.eye(3) + K + 0.5 * (K @ K)
    a = math.sin(th) / th
    b = (1.0 - math.cos(th)) / (th * th)
    return np.eye(3) + a * K + b * (K @ K)


def so3_log(R: np.ndarray) -> np.ndarray:
    R = np.asarray(R, float).reshape(3, 3)
    c = float(np.clip(0.5 * (np.trace(R) - 1.0), -1.0, 1.0))
    th = math.acos(c)
    if th < 1e-8:
        return vee(R - R.T) * 0.5
    if abs(th - math.pi) < 1e-5:
        # π rotation: extract axis from R + I
        A = 0.5 * (R + np.eye(3))
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        k = int(np.argmax(axis))
        if axis[k] < 1e-8:
            return np.array([th, 0.0, 0.0])
        axis = A[:, k] / axis[k]
        if axis[k] < 0:
            axis = -axis
        return axis * th
    return vee(R - R.T) * (0.5 * th / math.sin(th))


def so3_left_jacobian(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, float).reshape(3)
    th = float(np.linalg.norm(phi))
    K = skew(phi)
    if th < 1e-8:
        return np.eye(3) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    a = (1.0 - math.cos(th)) / (th * th)
    b = (th - math.sin(th)) / (th ** 3)
    return np.eye(3) + a * K + b * (K @ K)


def so3_left_jacobian_inv(phi: np.ndarray) -> np.ndarray:
    phi = np.asarray(phi, float).reshape(3)
    th = float(np.linalg.norm(phi))
    K = skew(phi)
    if th < 1e-8:
        return np.eye(3) - 0.5 * K + (1.0 / 12.0) * (K @ K)
    a = 1.0 / (th * th) - (1.0 + math.cos(th)) / (2.0 * th * math.sin(th))
    return np.eye(3) - 0.5 * K + a * (K @ K)


def rot_ned_yaw(yaw: float) -> np.ndarray:
    """Body (fwd, right, down) → NED for level flight at the given yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(R: np.ndarray) -> float:
    """NED yaw from a body-to-nav rotation (level or near-level)."""
    return math.atan2(float(R[1, 0]), float(R[0, 0]))


def se23_hat(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, float).reshape(9)
    X = np.zeros((5, 5))
    X[0:3, 0:3] = skew(xi[0:3])
    X[0:3, 3] = xi[3:6]
    X[0:3, 4] = xi[6:9]
    return X


def se23_vee(X: np.ndarray) -> np.ndarray:
    return np.concatenate([vee(X[0:3, 0:3]), X[0:3, 3], X[0:3, 4]])


def se23_make(R: np.ndarray, v: np.ndarray, p: np.ndarray) -> np.ndarray:
    X = np.eye(5)
    X[0:3, 0:3] = np.asarray(R, float).reshape(3, 3)
    X[0:3, 3] = np.asarray(v, float).reshape(3)
    X[0:3, 4] = np.asarray(p, float).reshape(3)
    return X


def se23_split(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return X[0:3, 0:3].copy(), X[0:3, 3].copy(), X[0:3, 4].copy()


def se23_inv(X: np.ndarray) -> np.ndarray:
    R, v, p = se23_split(X)
    Rt = R.T
    return se23_make(Rt, -Rt @ v, -Rt @ p)


def se23_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A @ B


def se23_exp(xi: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi, float).reshape(9)
    phi, nu, rho = xi[0:3], xi[3:6], xi[6:9]
    R = so3_exp(phi)
    J = so3_left_jacobian(phi)
    return se23_make(R, J @ nu, J @ rho)


def se23_log(X: np.ndarray) -> np.ndarray:
    R, v, p = se23_split(X)
    phi = so3_log(R)
    Jinv = so3_left_jacobian_inv(phi)
    return np.concatenate([phi, Jinv @ v, Jinv @ p])


def se23_adjoint(X: np.ndarray) -> np.ndarray:
    """Adjoint Ad_X of SE_2(3), 9×9, acting on (ξ_R, ξ_v, ξ_p)."""
    R, v, p = se23_split(X)
    Ad = np.zeros((9, 9))
    Ad[0:3, 0:3] = R
    Ad[3:6, 0:3] = skew(v) @ R
    Ad[3:6, 3:6] = R
    Ad[6:9, 0:3] = skew(p) @ R
    Ad[6:9, 6:9] = R
    return Ad


def right_invariant_error(X_hat: np.ndarray, X: np.ndarray) -> np.ndarray:
    """ξ such that X_hat ≈ exp(ξ^) X, i.e. log(X_hat X^{-1})."""
    return se23_log(X_hat @ se23_inv(X))
