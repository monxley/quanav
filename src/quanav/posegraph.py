"""Robust SE(2) pose-graph loop closure.

Nodes are planar poses (north, east, yaw). Edges are odometry
relative poses and optical / magnetic loop closures. False closures
are rejected twice:

1. a strict Mahalanobis χ² gate on the loop residual against the
   current graph covariance of the two nodes;
2. Huber or Cauchy M-estimators inside Gauss–Newton, so a closure
   that slips through the gate still cannot drag the trajectory.

The optimiser is dense Gauss–Newton in numpy (graphs of a few
hundred nodes). Simulated research code, not a flight stack.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .se23 import wrap_pi

CHI2_99 = {1: 6.635, 2: 9.210, 3: 11.345}


def se2_make(x: float, y: float, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    T = np.eye(3)
    T[0, 0], T[0, 1], T[0, 2] = c, -s, x
    T[1, 0], T[1, 1], T[1, 2] = s, c, y
    return T


def se2_inv(T: np.ndarray) -> np.ndarray:
    R = T[:2, :2]
    t = T[:2, 2]
    Ti = np.eye(3)
    Ti[:2, :2] = R.T
    Ti[:2, 2] = -R.T @ t
    return Ti


def se2_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return A @ B


def se2_log(T: np.ndarray) -> np.ndarray:
    yaw = math.atan2(float(T[1, 0]), float(T[0, 0]))
    return np.array([float(T[0, 2]), float(T[1, 2]), yaw])


def pose_vec(T: np.ndarray) -> np.ndarray:
    return np.array([float(T[0, 2]), float(T[1, 2]), math.atan2(float(T[1, 0]), float(T[0, 0]))])


def huber_weight(maha: float, delta: float) -> float:
    a = abs(maha)
    if a <= delta:
        return 1.0
    return delta / a


def cauchy_weight(maha: float, c: float) -> float:
    return 1.0 / (1.0 + (maha / c) ** 2)


@dataclass
class Edge:
    i: int
    j: int
    z: np.ndarray                 # relative pose log: dx, dy, dyaw in i's frame
    info: np.ndarray              # 3×3 information
    kind: str = "odom"            # odom | loop
    accepted: bool = True


@dataclass
class PoseGraph:
    poses: list[np.ndarray] = field(default_factory=list)  # each (x, y, yaw)
    edges: list[Edge] = field(default_factory=list)
    kernel: str = "huber"         # huber | cauchy | none
    huber_delta: float = 1.345
    cauchy_c: float = 2.385
    chi2_gate: float = CHI2_99[3]
    rejected_loops: int = 0
    accepted_loops: int = 0

    def add_pose(self, x: float, y: float, yaw: float) -> int:
        self.poses.append(np.array([x, y, yaw], float))
        return len(self.poses) - 1

    def add_odometry(self, i: int, j: int, z, sigma=(0.4, 0.4, 0.026179938779914945)) -> None:
        info = np.diag(1.0 / np.square(np.asarray(sigma, float)))
        self.edges.append(Edge(i, j, np.asarray(z, float).reshape(3), info, "odom", True))

    def _rel_pred(self, i: int, j: int) -> np.ndarray:
        Ti = se2_make(*self.poses[i])
        Tj = se2_make(*self.poses[j])
        return se2_log(se2_inv(Ti) @ Tj)

    def residual(self, e: Edge) -> np.ndarray:
        Ti = se2_make(*self.poses[e.i])
        Tj = se2_make(*self.poses[e.j])
        Tz = se2_make(float(e.z[0]), float(e.z[1]), float(e.z[2]))
        Terr = se2_inv(Tz) @ se2_inv(Ti) @ Tj
        return se2_log(Terr)

    def mahalanobis2(self, e: Edge) -> float:
        r = self.residual(e)
        return float(r @ e.info @ r)

    def _odom_rel_cov(self, i: int, j: int) -> np.ndarray:
        """Relative-pose covariance from the odometry chain, including yaw-to-position leak."""
        a, b = (i, j) if i < j else (j, i)
        steps = max(1, b - a)
        sig = np.array([0.4, 0.4, math.radians(1.5)])
        path = 0.0
        n_odom = 0
        for e in self.edges:
            if e.kind == "odom":
                sig = np.sqrt(np.maximum(1.0 / np.diag(e.info), 1e-12))
                if a <= e.i < b:
                    path += float(np.hypot(e.z[0], e.z[1]))
                    n_odom += 1
        if n_odom == 0:
            path = 2.0 * steps
        yaw_sig = sig[2] * math.sqrt(steps)
        # heading error leaks into position as ~ path * yaw_rms
        pos_sig = sig[0] * math.sqrt(steps) + 0.55 * path * yaw_sig
        return np.diag([pos_sig**2, pos_sig**2, max(yaw_sig, math.radians(1.0))**2])

    def try_add_loop(self, i: int, j: int, z, sigma=(0.8, 0.8, 0.03490658503988659)) -> bool:
        info = np.diag(1.0 / np.square(np.asarray(sigma, float)))
        edge = Edge(i, j, np.asarray(z, float).reshape(3), info, "loop", True)
        r = self.residual(edge)
        Rmeas = np.diag(np.square(np.asarray(sigma, float)))
        S = Rmeas + self._odom_rel_cov(i, j)
        d2 = float(r @ np.linalg.solve(S, r))
        if d2 > self.chi2_gate:
            edge.accepted = False
            self.edges.append(edge)
            self.rejected_loops += 1
            return False
        self.edges.append(edge)
        self.accepted_loops += 1
        return True

    def _weight(self, e: Edge) -> float:
        if e.kind != "loop" or self.kernel == "none":
            return 1.0
        m = math.sqrt(max(self.mahalanobis2(e), 0.0))
        if self.kernel == "huber":
            return huber_weight(m, self.huber_delta)
        if self.kernel == "cauchy":
            return cauchy_weight(m, self.cauchy_c)
        raise ValueError(self.kernel)

    def optimize(self, iterations: int = 12) -> dict:
        n = len(self.poses)
        if n == 0:
            return {"cost": 0.0, "iterations": 0}
        # fix pose 0
        dim = 3 * (n - 1)
        last_cost = 0.0
        used = 0
        for it in range(iterations):
            H = np.zeros((dim, dim))
            b = np.zeros(dim)
            cost = 0.0
            for e in self.edges:
                if not e.accepted:
                    continue
                r = self.residual(e)
                w = self._weight(e)
                info = w * e.info
                cost += float(r @ info @ r)
                Ji, Jj = self._jacobians(e)
                for (a, Ja) in ((e.i, Ji), (e.j, Jj)):
                    if a == 0:
                        continue
                    ia = 3 * (a - 1)
                    b[ia:ia + 3] -= Ja.T @ info @ r
                    for (c, Jc) in ((e.i, Ji), (e.j, Jj)):
                        if c == 0:
                            continue
                        ic = 3 * (c - 1)
                        H[ia:ia + 3, ic:ic + 3] += Ja.T @ info @ Jc
            H.flat[:: dim + 1] += 1e-9
            try:
                dx = np.linalg.solve(H, b)
            except np.linalg.LinAlgError:
                break
            for k in range(1, n):
                d = dx[3 * (k - 1): 3 * k]
                self.poses[k][0] += d[0]
                self.poses[k][1] += d[1]
                self.poses[k][2] = wrap_pi(self.poses[k][2] + d[2])
            last_cost = cost
            used = it + 1
            if float(np.linalg.norm(dx)) < 1e-8:
                break
        return {"cost": last_cost, "iterations": used,
                "accepted_loops": self.accepted_loops, "rejected_loops": self.rejected_loops}

    def _jacobians(self, e: Edge) -> tuple[np.ndarray, np.ndarray]:
        """Numerical Jacobians of the residual w.r.t. poses i and j."""
        eps = 1e-6
        r0 = self.residual(e)
        Ji = np.zeros((3, 3))
        Jj = np.zeros((3, 3))
        for k in range(3):
            self.poses[e.i][k] += eps
            if k == 2:
                self.poses[e.i][2] = wrap_pi(self.poses[e.i][2])
            rp = self.residual(e)
            self.poses[e.i][k] -= eps
            Ji[:, k] = (rp - r0) / eps
            Ji[2, k] = wrap_pi(rp[2] - r0[2]) / eps
            self.poses[e.j][k] += eps
            rp = self.residual(e)
            self.poses[e.j][k] -= eps
            Jj[:, k] = (rp - r0) / eps
            Jj[2, k] = wrap_pi(rp[2] - r0[2]) / eps
        return Ji, Jj

    def trajectory(self) -> np.ndarray:
        return np.vstack(self.poses)


def relative_se2(p_i, p_j) -> np.ndarray:
    Ti = se2_make(*p_i)
    Tj = se2_make(*p_j)
    return se2_log(se2_inv(Ti) @ Tj)


def simulate_loop_scenario(false_closure: bool = True, kernel: str = "huber",
                           seed: int = 4, n: int = 40) -> dict:
    """Square loop with drifting odometry, one true closure and optional false closures."""
    rng = np.random.default_rng(seed)
    truth = []
    side = 80.0
    # 4 legs of n/4 poses
    per = n // 4
    x = y = 0.0
    step = side / per
    for leg in range(4):
        yaw = wrap_pi(leg * 0.5 * math.pi)
        for _ in range(per):
            truth.append(np.array([x, y, yaw]))
            x += step * math.cos(yaw)
            y += step * math.sin(yaw)
    truth.append(np.array([0.0, 0.0, 0.0]))
    truth = truth[:n]

    graph = PoseGraph(kernel=kernel)
    # drifted odometry
    drift_yaw = math.radians(0.35)
    odom = [np.array([0.0, 0.0, 0.0])]
    graph.add_pose(0.0, 0.0, 0.0)
    for k in range(1, n):
        z = relative_se2(truth[k - 1], truth[k])
        z = z + rng.normal(0, [0.15, 0.15, math.radians(0.4)])
        z[2] = wrap_pi(z[2] + drift_yaw)
        prev = odom[-1]
        # integrate drifted relative motion
        c, s = math.cos(prev[2]), math.sin(prev[2])
        nxt = np.array([
            prev[0] + c * z[0] - s * z[1],
            prev[1] + s * z[0] + c * z[1],
            wrap_pi(prev[2] + z[2]),
        ])
        odom.append(nxt)
        graph.add_pose(*nxt)
        graph.add_odometry(k - 1, k, z)

    z_meas = relative_se2(truth[-1], truth[0]) + rng.normal(0, [0.3, 0.3, math.radians(0.8)])
    z_meas[2] = wrap_pi(z_meas[2])
    graph.try_add_loop(n - 1, 0, z_meas)

    injected = []
    if false_closure:
        for a, b, offset in ((5, 25, 55.0), (8, 30, -60.0), (12, 33, 70.0)):
            z_false = relative_se2(truth[a], truth[b])
            z_false[0] += offset
            z_false[1] += 0.4 * offset
            ok = graph.try_add_loop(a, b, z_false)
            injected.append({"i": a, "j": b, "accepted": ok, "offset_m": offset})

    before = graph.trajectory()[:, :2]
    truth_xy = np.vstack(truth)[:, :2]
    err_before = float(np.sqrt(np.mean(np.sum((before - truth_xy) ** 2, axis=1))))
    opt = graph.optimize()
    after = graph.trajectory()[:, :2]
    err_after = float(np.sqrt(np.mean(np.sum((after - truth_xy) ** 2, axis=1))))
    return {
        "simulated": True,
        "kernel": kernel,
        "false_closure": false_closure,
        "rmse_before_m": err_before,
        "rmse_after_m": err_after,
        "rejected_loops": graph.rejected_loops,
        "accepted_loops": graph.accepted_loops,
        "injected": injected,
        "optimize": opt,
    }
