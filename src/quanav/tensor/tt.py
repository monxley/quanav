"""Minimal tensor-train (TT / MPS) toolkit on numpy.

A TT is a list of 3-D cores ``G[k]`` of shape ``(r_{k-1}, n_k, r_k)`` with ``r_0 = r_d = 1``:

    P[i_1, ..., i_d] = G[0][:, i_1, :] @ G[1][:, i_2, :] @ ... @ G[d-1][:, i_d, :]

Only analytic rank constructions are used (sums, Hadamard products, mode-wise linear maps) followed by
TT-SVD rounding [Oseledets 2011, SIAM J. Sci. Comput. 33(5):2295]. There is no cross approximation:
the 2-D prototype in ``docs/algorithms/tt_step_proto.py`` showed that ACA can lose a mode.
"Quantum-inspired" refers only to the MPS mathematics; nothing here runs on a quantum computer.
"""

from __future__ import annotations

import numpy as np

TT = list  # list[np.ndarray]


def rank1(vectors) -> TT:
    """TT of rank 1 from one vector per mode (outer product)."""
    return [np.asarray(v, dtype=float).reshape(1, -1, 1).copy() for v in vectors]


def ranks(tt: TT) -> list[int]:
    return [g.shape[2] for g in tt[:-1]]


def nbytes(tt: TT) -> int:
    return int(sum(g.nbytes for g in tt))


def full(tt: TT) -> np.ndarray:
    """Dense tensor (small sizes only)."""
    out = tt[0]
    for g in tt[1:]:
        out = np.tensordot(out, g, axes=(out.ndim - 1, 0))
    return out[0, ..., 0]


def contract(tt: TT, vectors) -> float:
    """sum_i P[i] * prod_k v_k[i_k]; ``None`` means a vector of ones."""
    acc = np.ones((1,))
    for g, v in zip(tt, vectors, strict=True):
        m = g.sum(axis=1) if v is None else np.einsum("anb,n->ab", g, v)
        acc = acc @ m
    return float(acc[0])


def total(tt: TT) -> float:
    return contract(tt, [None] * len(tt))


def marginal(tt: TT, keep) -> np.ndarray:
    """Dense marginal over the modes in ``keep`` (sorted), summing the others."""
    keep = sorted(keep)
    acc = np.ones((1, 1)).reshape(1, 1)  # shape (prod kept so far, r)
    shape = []
    for k, g in enumerate(tt):
        if k in keep:
            acc = np.einsum("pa,anb->pnb", acc, g).reshape(-1, g.shape[2])
            shape.append(g.shape[1])
        else:
            acc = acc @ g.sum(axis=1)
    return acc[:, 0].reshape(shape)


def scale(tt: TT, c: float) -> TT:
    out = [g.copy() for g in tt]
    out[0] *= c
    return out


def add(a: TT, b: TT) -> TT:
    """a + b with block-diagonal cores (ranks add)."""
    d = len(a)
    if d == 1:
        return [a[0] + b[0]]
    out = []
    for k, (x, y) in enumerate(zip(a, b, strict=True)):
        if k == 0:
            out.append(np.concatenate([x, y], axis=2))
        elif k == d - 1:
            out.append(np.concatenate([x, y], axis=0))
        else:
            ra0, n, ra1 = x.shape
            rb0, _, rb1 = y.shape
            z = np.zeros((ra0 + rb0, n, ra1 + rb1))
            z[:ra0, :, :ra1] = x
            z[ra0:, :, ra1:] = y
            out.append(z)
    return out


def add_many(tts) -> TT:
    out = tts[0]
    for t in tts[1:]:
        out = add(out, t)
    return out


def hadamard(a: TT, b: TT) -> TT:
    """Element-wise product (ranks multiply)."""
    out = []
    for x, y in zip(a, b, strict=True):
        z = np.einsum("aib,cid->acibd", x, y)
        out.append(z.reshape(x.shape[0] * y.shape[0], x.shape[1], x.shape[2] * y.shape[2]))
    return out


def apply_mode(tt: TT, k: int, M: np.ndarray) -> TT:
    """Apply the linear map ``M`` (n_out x n_in) along mode ``k``; ranks unchanged."""
    out = list(tt)
    out[k] = _mode_mul(M, tt[k])
    return out


def apply_modes(tt: TT, mats: dict) -> TT:
    out = list(tt)
    for k, M in mats.items():
        out[k] = _mode_mul(M, out[k])
    return out


def _mode_mul(M: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``einsum('ij,ajb->aib')`` through one BLAS matmul."""
    return np.matmul(M, g)  # broadcasts over the leading rank axis: (n_out x n_in) @ (a, n_in, b)


def round_tt(tt: TT, eps: float = 1e-3, rmax: int = 16) -> tuple[TT, float]:
    """TT-SVD rounding with relative accuracy ``eps`` and rank cap ``rmax``.

    Returns the rounded TT and the relative Frobenius norm of the discarded part (an estimate).
    """
    d = len(tt)
    g = [c.copy() for c in tt]
    # right-to-left orthogonalisation
    for k in range(d - 1, 0, -1):
        r0, n, r1 = g[k].shape
        q, r = np.linalg.qr(g[k].reshape(r0, n * r1).T)
        g[k] = q.T.reshape(-1, n, r1)
        g[k - 1] = g[k - 1] @ r.T
    nrm = np.linalg.norm(g[0])
    if nrm == 0 or not np.isfinite(nrm):
        return g, 0.0
    delta = eps / np.sqrt(max(d - 1, 1)) * nrm
    tail2 = 0.0
    for k in range(d - 1):
        r0, n, r1 = g[k].shape
        u, s, vt = np.linalg.svd(g[k].reshape(r0 * n, r1), full_matrices=False)
        cs = np.cumsum((s**2)[::-1])[::-1]  # cs[j] = sum_{i>=j} s_i^2
        # smallest rank whose discarded energy is <= delta^2, capped by rmax
        j = 1
        while j < len(s) and cs[j] > delta**2:
            j += 1
        keep = max(1, min(rmax, j))
        tail2 += float(cs[keep]) if keep < len(s) else 0.0
        g[k] = u[:, :keep].reshape(r0, n, keep)
        nxt = g[k + 1]
        g[k + 1] = ((s[:keep, None] * vt[:keep]) @ nxt.reshape(nxt.shape[0], -1)).reshape(keep, *nxt.shape[1:])
    return g, float(np.sqrt(tail2) / nrm)


def evaluate(tt: TT, idx: np.ndarray) -> np.ndarray:
    """Values at integer index rows ``idx`` (m x d)."""
    acc = np.ones((idx.shape[0], 1))
    for k, g in enumerate(tt):
        acc = np.einsum("ma,amb->mb", acc, g[:, idx[:, k], :])
    return acc[:, 0]
