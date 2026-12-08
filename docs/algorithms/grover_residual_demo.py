#!/usr/bin/env python3
"""
Quanav: the "Grover over the residual (Qiskit/Aer)" vs "classical (numpy)" pair, compared fairly.

WARNING: the map is SYNTHETIC (a sum of Gaussian blobs in arbitrary units "u").
The numbers do not describe a real magnetic anomaly; amplitudes and noise are set by
parameters and are to be replaced later by real EMAG2v3 windows (see grover-residual-pair.md, Sec. 0 and 5).

What it does:
  1. Builds a periodic synthetic map on M = 2^n cells (nx*ny = M).
  2. Generates a short track of L points with known relative displacements
     (as from an INS) and measurements z_k = map(c* + d_k) + noise.
  3. residual r(c) = sum_k (z_k - map(c + d_k))^2 / sigma^2   (chi-square with L d.o.f.
     at the true cell), threshold tau = chi2_{L}(1 - alpha).
  4. Quantum part (Qiskit 1.x + qiskit-aer): oracle from a CLASSICALLY
     precomputed bitmask (K MCX phase flips), diffuser, grover_operator,
     number of iterations floor(pi/4 * sqrt(M/K)); BBHT for unknown K;
     Dürr–Høyer search for the residual minimum.
  5. Classical analogue: the same real amplitudes in numpy (flip + reflection
     about the mean), brute-force argmin r, likelihood-weighting.
  6. Prints metrics and writes a JSON file with the results.

Run: python grover_residual_demo.py [--n 6 8 10] [--seed 1] [--out results.json]
"""
import argparse, json, math, time, platform
import numpy as np

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import grover_operator, MCXGate
from qiskit_aer import AerSimulator
import qiskit, qiskit_aer

try:
    from scipy.stats import chi2 as _chi2
    def chi2_ppf(q, k): return float(_chi2.ppf(q, k))
except Exception:  # Wilson–Hilferty approximation if scipy is missing
    def chi2_ppf(q, k):
        from statistics import NormalDist
        zq = NormalDist().inv_cdf(q)
        return k * (1 - 2/(9*k) + zq*math.sqrt(2/(9*k)))**3


# ---------------------------------------------------------------- map and data
def make_map(nx, ny, rng, n_blobs=None, amp=1.0, width_frac=0.12):
    """Periodic synthetic map (arbitrary units u)."""
    n_blobs = n_blobs or max(4, (nx*ny)//64)
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    F = np.zeros((nx, ny))
    for _ in range(n_blobs):
        cx, cy = rng.uniform(0, nx), rng.uniform(0, ny)
        s = width_frac * min(nx, ny) * rng.uniform(0.5, 1.5)
        dx = np.minimum(np.abs(X-cx), nx-np.abs(X-cx))
        dy = np.minimum(np.abs(Y-cy), ny-np.abs(Y-cy))
        F += amp * rng.normal() * np.exp(-(dx**2+dy**2)/(2*s*s))
    return F


def residual_all(F, track_d, z, sigma):
    """r(c) for all cells: O(M L)."""
    r = np.zeros_like(F)
    for (dx, dy), zk in zip(track_d, z):
        r += (zk - np.roll(F, shift=(-dx, -dy), axis=(0, 1)))**2
    return r / sigma**2


def idx(ix, iy, ny): return ix*ny + iy
def unidx(c, ny): return divmod(int(c), ny)


def torus_dist(a, b, nx, ny):
    (ax, ay), (bx, by) = unidx(a, ny), unidx(b, ny)
    dx = min(abs(ax-bx), nx-abs(ax-bx)); dy = min(abs(ay-by), ny-abs(ay-by))
    return math.hypot(dx, dy)


# ---------------------------------------------------------------- quantum part
def mask_oracle(n, marked):
    """Phase oracle O|c> = (-1)^{[c in marked]}|c> built from a classical bitmask.
    Cost: K multi-controlled Z gates. Building it requires knowing `marked` => O(M) classical work."""
    qc = QuantumCircuit(n, name="O_mask")
    for c in marked:
        zeros = [q for q in range(n) if not (c >> q) & 1]
        if zeros: qc.x(zeros)
        qc.h(n-1); qc.append(MCXGate(n-1), list(range(n))); qc.h(n-1)  # MCZ
        if zeros: qc.x(zeros)
    return qc


def grover_circuit(n, oracle, iters):
    G = grover_operator(oracle)  # oracle + standard diffuser 2|s><s| - I (a function; the GroverOperator class is being phased out in newer Qiskit)
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for _ in range(iters): qc.compose(G, inplace=True)
    qc.measure_all()
    return qc


def hw_cost(qc):
    """Fair cost: decomposition into the cx/rz/sx/x basis (all-to-all, no ancillas)."""
    t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1)
    return dict(cx=int(t.count_ops().get("cx", 0)), depth=t.depth())


class AerRunner:
    def __init__(self, seed):
        self.sim = AerSimulator(method="statevector", seed_simulator=seed)
        self.cache = {}
    def sample(self, n, marked_key, oracle, iters, shots=1):
        key = (n, marked_key, iters)
        if key not in self.cache:
            self.cache[key] = transpile(grover_circuit(n, oracle, iters), self.sim, optimization_level=1)
        res = self.sim.run(self.cache[key], shots=shots).result().get_counts()
        return [int(b, 2) for b, k in res.items() for _ in range(k)]
    def stats(self, n, marked_key, oracle, iters, shots):
        t0 = time.perf_counter()
        tqc = transpile(grover_circuit(n, oracle, iters), self.sim, optimization_level=1)
        t1 = time.perf_counter()
        res = self.sim.run(tqc, shots=shots).result().get_counts()
        t2 = time.perf_counter()
        hw = hw_cost(grover_circuit(n, oracle, iters))
        return res, dict(aer_depth=tqc.depth(), aer_ops={k: int(v) for k, v in tqc.count_ops().items()},
                         hw_basis="cx,rz,sx,x (no ancillas, no topology)", hw_cx=hw["cx"], hw_depth=hw["depth"],
                         t_transpile_s=t1-t0, t_run_s=t2-t1)


def bbht(n, is_marked_fn, oracle_for, runner, rng, lam=6/5, max_calls=10**6):
    """BBHT (Boyer–Brassard–Høyer–Tapp 1998), K unknown. Returns (cell|None, #oracle calls)."""
    M = 2**n; m = 1.0; calls = 0
    while calls < max_calls:
        j = int(rng.integers(0, max(1, int(math.floor(m)))))
        c = runner.sample(n, oracle_for[0], oracle_for[1], j, shots=1)[0]
        calls += j
        if is_marked_fn(c):  # classical check of the candidate (1 evaluation of r(c))
            return c, calls
        m = min(lam*m, math.sqrt(M))
    return None, calls


def durr_hoyer(n, r_flat, runner, rng):
    """Dürr–Høyer (1996): search for argmin r by repeated BBHT with threshold y = r(current).
    The oracle is rebuilt from the bitmask at every step (fairly: O(M) classical work to build it)."""
    M = 2**n
    y = int(rng.integers(0, M)); calls = 0; steps = 0
    budget = int(22.5*math.sqrt(M)) + 1  # constant from the Dürr–Høyer paper
    while calls < budget:
        marked = np.flatnonzero(r_flat < r_flat[y])
        if len(marked) == 0: break
        orc = mask_oracle(n, marked.tolist())
        c, k = bbht(n, lambda c: r_flat[c] < r_flat[y], (("dh", y), orc), runner, rng, max_calls=budget-calls)
        calls += k; steps += 1
        if c is None: break
        y = c
    return y, calls, steps


# ---------------------------------------------------------------- classical analogue
def numpy_grover_probs(M, marked_bool, iters):
    """Real amplitudes: oracle flip + reflection about the mean. O(M) per iteration."""
    a = np.full(M, 1/np.sqrt(M))
    for _ in range(iters):
        a[marked_bool] *= -1
        a = 2*a.mean() - a
    return a**2


def numpy_soft_reweight(r_flat, iters, beta=0.5):
    """'Soft' quantum-inspired variant for the onboard side: a <- a*exp(-beta r/2), then reflection
    about the mean, normalisation. This is a heuristic, not Grover; compared as is."""
    M = len(r_flat); a = np.full(M, 1/np.sqrt(M))
    for _ in range(iters):
        a = a*np.exp(-beta*(r_flat-r_flat.min())/2)
        a = 2*a.mean() - a
        a /= np.linalg.norm(a)
    return a**2


# ---------------------------------------------------------------- experiment
def run_one(n, seed, L=4, sigma=0.1, alpha=0.01, shots=4000, trials=30):
    rng = np.random.default_rng(seed)
    nx = 2**((n+1)//2); ny = 2**(n//2); M = nx*ny
    F = make_map(nx, ny, rng)
    c_true = int(rng.integers(0, M)); tx, ty = unidx(c_true, ny)
    # track: L points, steps of ±1 cell (the INS displacements are taken as known exactly)
    steps = rng.integers(-1, 2, size=(L, 2)); steps[0] = 0
    track_d = np.cumsum(steps, axis=0).tolist()
    z = np.array([F[(tx+dx) % nx, (ty+dy) % ny] for dx, dy in track_d]) + rng.normal(0, sigma, L)

    t0 = time.perf_counter(); R = residual_all(F, track_d, z, sigma); t_res = time.perf_counter()-t0
    r = R.ravel()
    tau = chi2_ppf(1-alpha, L)
    marked = np.flatnonzero(r <= tau); K = len(marked)
    mbool = np.zeros(M, bool); mbool[marked] = True
    out = dict(n=n, M=M, nx=nx, ny=ny, L=L, sigma_u=sigma, map_std_u=float(F.std()),
               tau=tau, K=K, true_marked=bool(mbool[c_true]))

    # --- classical: brute force
    t0 = time.perf_counter(); c_argmin = int(np.argmin(r)); t_scan = time.perf_counter()-t0 + t_res
    out["classical_full_scan"] = dict(r_evals=M, cell=c_argmin, err_cells=torus_dist(c_argmin, c_true, nx, ny),
                                      time_s=t_scan)
    # --- classical: likelihood weighting (Bayes on a grid)
    w = np.exp(-(r - r.min())/2); w /= w.sum()
    c_map = int(np.argmax(w))
    ex = sum(w[c]*torus_dist(c, c_true, nx, ny) for c in np.flatnonzero(w > 1e-12))
    out["classical_likelihood_weighting"] = dict(r_evals=M, map_cell=c_map,
        err_cells_map=torus_dist(c_map, c_true, nx, ny), expected_err_cells=float(ex),
        p_true=float(w[c_true]))
    # --- classical: random sampling until the first marked cell (expected M/K trials)
    out["classical_random_until_marked_expected_calls"] = (M/K if K else None)

    if K == 0:
        out["note"] = "K=0: the threshold marked no cell (the true cell is outside the chi2 quantile)"
        return out

    k_opt = int(math.floor(math.pi/4*math.sqrt(M/K)))
    theta = math.asin(math.sqrt(K/M))
    p_theory = math.sin((2*k_opt+1)*theta)**2
    # --- numpy amplitude analogue
    t0 = time.perf_counter(); p_np = numpy_grover_probs(M, mbool, k_opt); t_np = time.perf_counter()-t0
    out["numpy_amplitude_analog"] = dict(iters=k_opt, p_success=float(p_np[mbool].sum()),
                                         p_true_cell=float(p_np[c_true]), time_s=t_np,
                                         note="O(M) per iteration; this is a simulation, not a speed-up")
    ps = numpy_soft_reweight(r, k_opt)
    out["numpy_soft_reweight"] = dict(iters=k_opt, argmax=int(np.argmax(ps)),
        err_cells=torus_dist(int(np.argmax(ps)), c_true, nx, ny), p_true=float(ps[c_true]))

    # --- Qiskit/Aer: known K
    runner = AerRunner(seed)
    orc = mask_oracle(n, marked.tolist())
    counts, st = runner.stats(n, "mask", orc, k_opt, shots)
    hits = sum(v for b, v in counts.items() if mbool[int(b, 2)])
    top = max(counts.items(), key=lambda kv: kv[1])[0]
    out["qiskit_known_K"] = dict(iters=k_opt, oracle_calls=k_opt, p_success_theory=p_theory,
        p_success_measured=hits/shots, shots=shots, p_true_cell_measured=counts.get(format(c_true, f"0{n}b"), 0)/shots,
        top_cell=int(top, 2), err_cells_top=torus_dist(int(top, 2), c_true, nx, ny), **st)

    # --- Qiskit/Aer: BBHT (K unknown), several trials
    calls = []; errs = []
    for t in range(trials):
        c, k = bbht(n, lambda c: bool(mbool[c]), ("mask", orc), runner, np.random.default_rng(seed*1000+t))
        calls.append(k); errs.append(torus_dist(c, c_true, nx, ny) if c is not None else None)
    out["qiskit_bbht_unknown_K"] = dict(trials=trials, oracle_calls_mean=float(np.mean(calls)),
        oracle_calls_median=float(np.median(calls)), oracle_calls_max=int(np.max(calls)),
        sqrt_M_over_K=math.sqrt(M/K), M_over_K=M/K,
        err_cells_mean=float(np.mean([e for e in errs if e is not None])))

    # --- Qiskit/Aer: Dürr–Høyer argmin (several runs)
    dh = []
    for t in range(min(10, trials)):
        y, k, s = durr_hoyer(n, r, runner, np.random.default_rng(seed*7777+t))
        dh.append((y == c_argmin, k, s, torus_dist(y, c_true, nx, ny)))
    out["qiskit_durr_hoyer_argmin"] = dict(runs=len(dh), p_found_argmin=float(np.mean([d[0] for d in dh])),
        oracle_calls_mean=float(np.mean([d[1] for d in dh])), bbht_rounds_mean=float(np.mean([d[2] for d in dh])),
        err_cells_mean=float(np.mean([d[3] for d in dh])), budget=int(22.5*math.sqrt(M))+1,
        note="the oracle of every round is built from a bitmask: the classical side already knows argmin")
    return out


def aer_scaling(ns, seed=0):
    """Time of one Grover step (H + 1 iteration, oracle with one MCZ) and statevector memory on Aer."""
    sim = AerSimulator(method="statevector", seed_simulator=seed)
    rows = []
    for n in ns:
        orc = mask_oracle(n, [1])
        qc = grover_circuit(n, orc, 1)
        t0 = time.perf_counter(); tqc = transpile(qc, sim, optimization_level=1); t1 = time.perf_counter()
        sim.run(tqc, shots=100).result(); t2 = time.perf_counter()
        row = dict(n=n, M=2**n, statevector_MiB=16*2**n/2**20, t_transpile_s=t1-t0, t_run_one_iter_s=t2-t1)
        if n <= 16:
            hw = hw_cost(qc); row.update(hw_cx_one_iter=hw["cx"], hw_depth_one_iter=hw["depth"])
        rows.append(row)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[6, 8, 10])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--scaling", type=int, nargs="*", default=[6, 8, 10, 12, 14, 16, 20, 24])
    ap.add_argument("--out", default="grover_residual_results.json")
    a = ap.parse_args()
    env = dict(python=platform.python_version(), qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__,
               numpy=np.__version__, machine=platform.machine(), processor=platform.processor() or "n/a")
    res = dict(env=env, runs=[run_one(n, a.seed + n) for n in a.n], aer_scaling=aer_scaling(a.scaling))
    print(json.dumps(res, indent=1, ensure_ascii=False, default=str))
    with open(a.out, "w") as f: json.dump(res, f, indent=1, ensure_ascii=False, default=str)
