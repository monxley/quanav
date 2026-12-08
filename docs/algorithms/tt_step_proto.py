#!/usr/bin/env python3
"""
Minimal prototype of one step of a low-rank grid filter (2D: the special case of TT with two cores = a rank-chi matrix)
against the dense point-mass filter (PMF) on the same grid. SYNTHETIC data, arbitrary units.
Goal: check the mechanics of predict/update/rounding and the order of magnitude of the run time on x86 (NOT Raspberry Pi).

predict: shift by the integer INS displacement + fractional part and noise -> separable Gaussian convolution along the axes
         (applied to the factors A, B separately: O(n chi w)).
update : the likelihood L(x,y) is approximated by ACA (cross, rank rho; O(n rho) rows/columns are evaluated),
         Hadamard product of the factors (rank chi*rho), rounding QR+SVD -> chi.

Run: python tt_step_proto.py [--out tt_step_proto_results.json]
"""
import argparse, time, json, platform, sys
import numpy as np

def gauss_kernel(s, h=None):
    h = h or max(1, int(np.ceil(3*s)))
    x = np.arange(-h, h+1); k = np.exp(-0.5*(x/s)**2); return k/k.sum()

def conv_cols(A, k):  # periodic convolution along axis 0 of each column
    h = len(k)//2; out = np.zeros_like(A)
    for i, kv in enumerate(k): out += kv*np.roll(A, i-h, axis=0)
    return out

def aca(fun_row, fun_col, n, m, rmax, dtype, i0=0):
    """Adaptive Cross Approximation (partial pivoting). M ~ U V^T, evaluates O(rmax) rows and columns."""
    U = np.zeros((n, 0), dtype); V = np.zeros((m, 0), dtype); used = {i0}; i = i0; p0 = None
    for _ in range(rmax):
        row = fun_row(i) - U[i] @ V.T
        j = int(np.argmax(np.abs(row)))
        if p0 is None: p0 = abs(row[j])
        if not np.isfinite(row[j]) or abs(row[j]) <= 1e-10*p0 or p0 == 0: break  # relative stopping criterion
        col = fun_col(j) - U @ V[j]
        U = np.column_stack([U, col/row[j]]); V = np.column_stack([V, row])
        cand = np.abs(U[:, -1]).copy(); cand[list(used)] = -1; i = int(np.argmax(cand)); used.add(i)
    return U, V

def round_lr(A, B, chi):
    Qa, Ra = np.linalg.qr(A); Qb, Rb = np.linalg.qr(B)
    W, s, Zt = np.linalg.svd(Ra @ Rb.T)
    r = min(chi, len(s)); sq = np.sqrt(s[:r])
    return (Qa @ W[:, :r])*sq, (Qb @ Zt[:r].T)*sq, s

def moments(P, X, Y):
    P = np.clip(P, 0, None); P = P/P.sum()
    mx, my = (P*X).sum(), (P*Y).sum(); return mx, my

def run(n=256, chi=16, rho=8, T=60, sigma_z=0.05, dtype=np.float64, seed=3, mode="cross"):
    rng = np.random.default_rng(seed)
    X, Y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    F = np.zeros((n, n))
    for _ in range(40):
        cx, cy, s = rng.uniform(0, n), rng.uniform(0, n), rng.uniform(6, 20)
        dx = np.minimum(abs(X-cx), n-abs(X-cx)); dy = np.minimum(abs(Y-cy), n-abs(Y-cy))
        F += rng.normal()*np.exp(-(dx**2+dy**2)/(2*s*s))
    F = F.astype(dtype)
    pos = np.array([n/2, n/2]); vel = np.array([1.3, 0.7]); q = 0.6  # cells/step, INS noise
    # initial uncertainty: wide Gaussian
    g0x = np.exp(-0.5*((np.arange(n)-n/2)/20)**2).astype(dtype)
    Pd = np.outer(g0x, g0x); Pd /= Pd.sum()
    A = g0x[:, None].copy(); B = g0x[:, None].copy()
    t_lr = []; t_d = []; err_lr = []; err_d = []; rel = []
    k = gauss_kernel(q).astype(dtype)
    Fs = np.sort(F.ravel())  # for r_min in O(log M): the map value closest to z
    def rmin(z):
        j = np.searchsorted(Fs, z); c = Fs[max(0, j-1):j+1]; return float(np.min(((z-c)/sigma_z)**2))
    for t in range(T):
        pos = (pos + vel + rng.normal(0, q, 2)) % n
        z = F[int(round(pos[0])) % n, int(round(pos[1])) % n] + rng.normal(0, sigma_z)
        sh = np.round(vel).astype(int)  # integer shift; the fractional part goes into the kernel (prototype simplification)
        # --- dense PMF
        t0 = time.perf_counter()
        Pd = np.roll(Pd, tuple(sh), axis=(0, 1)); Pd = conv_cols(Pd, k); Pd = conv_cols(Pd.T, k).T
        r0 = rmin(z); Pd = Pd*np.exp(-0.5*(((z-F)/sigma_z)**2-r0)); Pd /= Pd.sum()
        t_d.append(time.perf_counter()-t0)
        # --- low-rank
        t0 = time.perf_counter()
        A = conv_cols(np.roll(A, sh[0], axis=0), k); B = conv_cols(np.roll(B, sh[1], axis=0), k)
        if mode == "cross":   # cross directly on the posterior: element = (A B^T)_{ij} * L_{ij}, O(chi) per element
            fr = lambda i: (B @ A[i])*np.exp(-0.5*(((z-F[i, :])/sigma_z)**2-r0))
            fc = lambda j: (A @ B[j])*np.exp(-0.5*(((z-F[:, j])/sigma_z)**2-r0))
            i0 = int(np.argmax(np.abs(A) @ np.abs(B).sum(0)))
            U, V = aca(fr, fc, n, n, rho*chi//4 if rho*chi//4 >= chi else chi, dtype, i0)
            A, B, s = round_lr(U, V, chi)
        else:                 # dense update in the window + truncated SVD (accuracy reference for low-rank)
            Pw = (A @ B.T)*np.exp(-0.5*(((z-F)/sigma_z)**2-r0))
            W_, s_, Zt = np.linalg.svd(Pw, full_matrices=False); sq = np.sqrt(s_[:chi])
            A, B = W_[:, :chi]*sq, Zt[:chi].T*sq
        nrm = float(A.sum(0) @ B.sum(0))
        if not np.isfinite(nrm) or nrm <= 0: nrm = float(np.abs(A).sum(0) @ np.abs(B).sum(0)) or 1.0
        A /= np.sqrt(nrm); B /= np.sqrt(nrm)
        t_lr.append(time.perf_counter()-t0)
        Plr = A @ B.T
        mxd, myd = moments(Pd, X, Y); mxl, myl = moments(Plr, X, Y)
        err_d.append(np.hypot(mxd-pos[0], myd-pos[1])); err_lr.append(np.hypot(mxl-pos[0], myl-pos[1]))
        rel.append(np.abs(np.clip(Plr, 0, None)/np.clip(Plr, 0, None).sum()-Pd).sum())
    return dict(mode=mode, n=n, chi=chi, rho=rho, T=T, dtype=np.dtype(dtype).name,
                t_dense_ms_median=1e3*float(np.median(t_d)), t_lowrank_ms_median=1e3*float(np.median(t_lr)),
                L1_lowrank_vs_dense_last=float(rel[-1]), L1_median=float(np.median(rel)),
                err_dense_last_cells=float(err_d[-1]), err_lowrank_last_cells=float(err_lr[-1]),
                err_dense_median=float(np.median(err_d[T//2:])), err_lowrank_median=float(np.median(err_lr[T//2:])))

if __name__ == "__main__":
    env = dict(machine=platform.machine(), python=platform.python_version(), numpy=np.__version__)
    rows = []
    for n in (128, 256, 512):
        for chi in (8, 16, 32):
            for mode in ("cross", "svd"):
                for dt in (np.float64, np.float32):
                    rows.append(run(n=n, chi=chi, rho=8, dtype=dt, mode=mode))
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tt_step_proto_results.json")
    a = ap.parse_args()
    out = dict(env=env, rows=rows)
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)
