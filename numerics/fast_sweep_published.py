"""THE SCRIPT THAT PRODUCED EVERY PUBLISHED DATASET (MC_d{2,3,4,5}_full_adapted.npz,
MC_d3_tnr_adapted.npz, MC_d5_tnr_adapted.npz, MC_d3_shortt.npz).
Kept verbatim apart from (i) os.makedirs on the output directory, (ii) a
resumable checkpoint every 5000 configurations, and (iii) the --convention
switch below.  For new sweeps (Theta-adapted late measurement, per-index
reproducible sampling, part files) use fast_sweep.py.

Measurement-basis convention.  The archived files were computed with
--convention raw: Alice's Fourier partner built from the raw numpy.linalg.eigh
eigenvectors (ascending order, no phase fixing).  This is reproducible only on
the same LAPACK build; --convention canonical (bases.adapted_settings: eigenvalues
descending, Gram-Schmidt inside degenerate clusters, first non-zero component
real positive) is deterministic and is the convention stated in the paper.
Switching conventions changes TNR in ~12 % of configurations.

Optimized, vectorized, parallel sweep with rho-ADAPTED measurements.

Adapted scheme: Alice and Bob measure in the eigenbasis of rho_A and its Fourier
MUB -- the scheme used by thm:necessity / cor:tnr_iff.  TER^sep is channel-only
(measurement-independent), so only TSR, TNR and V_NSIT change under adaptation.

Speed:
  * TSR, TER^sep  -> prebuilt DPP-parameterized cvxpy SDPs solved repeatedly
                     (no per-call canonicalisation; MOSEK).
  * TNR           -> prebuilt HiGHS LP (fast_tnr).
  * states/channels/projectors -> numpy, built once per config.
  * configs       -> ProcessPoolExecutor across cores.

V_NSIT here is the no-intervention monitor  max_x || sum_a rho~_{a|x} - E(rho) ||_1.

  python fast_sweep.py --d 3 --mode full --N 100000 --out data/MC_d3_full_adapted.npz
  python fast_sweep.py --d 3 --mode tnr  --N 1000000 --out data/MC_d3_tnr_adapted.npz
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import time, argparse, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import product as iprod
import numpy as np

CH = ["amp", "phase", "depol"]


def fourier(d):
    j = np.arange(d)
    return np.exp(2j * np.pi * np.outer(j, j) / d) / np.sqrt(d)


def trace_norm(X):
    H = (X + X.conj().T) / 2
    return float(np.sum(np.abs(np.linalg.eigvalsh(H))))


CONVENTION = "raw"      # "raw" reproduces the archived files; "canonical" = bases.py


def set_convention(name):
    global CONVENTION
    assert name in ("raw", "canonical"), name
    CONVENTION = name


def adapted_settings(rho, d, Fd):
    """Eigenbasis (Z) of rho and its Fourier MUB (F): rank-1 projector lists.
    See the module docstring for the two conventions."""
    import bases
    if CONVENTION == "canonical":
        return bases.adapted_settings(rho, d, Fd)
    return bases.adapted_settings_raw(rho, d, Fd)


# ---- prebuilt parameterized solvers (built once per worker) ----
def make_tsr_param(nx, na, d, solver):
    import cvxpy as cp
    lam = list(iprod(range(na), repeat=nx)); L = len(lam)
    rho_l = [cp.Variable((d, d), hermitian=True) for _ in range(L)]
    par = [[cp.Parameter((d, d), hermitian=True) for _ in range(na)] for _ in range(nx)]
    cons = [r >> 0 for r in rho_l]
    for x in range(nx):
        for a in range(na):
            S = sum(rho_l[i] for i, l in enumerate(lam) if l[x] == a)
            cons.append(S - par[x][a] >> 0)
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(sum(rho_l))) - 1), cons)

    def tsr(asm):
        for x in range(nx):
            for a in range(na):
                A = asm[x][a]; par[x][a].value = (A + A.conj().T) / 2
        try:
            prob.solve(solver=solver)
        except Exception:
            return np.nan
        return float(prob.value) if prob.value is not None else np.nan
    return tsr


def make_terppt_param(d, solver):
    import cvxpy as cp
    n = d * d
    Rt = cp.Variable((n, n), hermitian=True)
    Rp = cp.Parameter((n, n), hermitian=True)
    M = Rp + Rt
    rows = []
    for a in range(d):
        for j in range(d):
            rows.append(cp.hstack([M[a * d + i, b * d + j]
                                   for b in range(d) for i in range(d)]))
    M_PT = cp.vstack(rows)
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(Rt))), [Rt >> 0, M_PT >> 0])

    def ter(R):
        Rp.value = (R + R.conj().T) / 2
        try:
            prob.solve(solver=solver)
        except Exception:
            return np.nan
        return float(prob.value) if prob.value is not None else np.nan
    return ter


# ---- worker globals ----
_D = _MODE = _F = _TNR = _TSR = _TER = _APPLY = _CHOI = None


def _init(d, mode, convention=None):
    global _D, _MODE, _F, _TNR, _TSR, _TER, _APPLY, _CHOI
    from fast_tnr import make_tnr
    if convention is not None:
        set_convention(convention)
    _D, _MODE, _F = d, mode, fourier(d)
    _TNR = make_tnr(nx=2, ny=2, na=d, nb=d)
    if d == 3:
        import lib as L
        chans = L.CHANNELS
        _APPLY = lambda c, X, tt: chans[c](X, tt)
        _CHOI = lambda c, tt: L.make_choi(chans[c], tt, d=3)
    else:
        import lib_dgen as L
        chans = L.CHANNELS_D
        _APPLY = lambda c, X, tt: chans[c](X, tt, 1.0, d)
        _CHOI = lambda c, tt: L.make_choi_d(chans[c], tt, d)
    if mode == "full":
        _TSR = make_tsr_param(2, d, d, L.DEFAULT_SOLVER)
        _TER = make_terppt_param(d, L.DEFAULT_SOLVER)


def _work(arg):
    rho, ch, t, lab = arg
    d = _D

    def fn(X, tt=t):
        return _APPLY(ch, X, tt)
    sett = adapted_settings(rho, d, _F)
    # assemblage rho~_{a|x} = E(Pi rho Pi); behaviour P[x,y,a,b]
    asm = [[fn(P @ rho @ P, t) for P in sett[x]] for x in range(2)]
    P = np.empty((2, 2, d, d))
    for x in range(2):
        for a in range(d):
            s = asm[x][a]
            for y in range(2):
                for b in range(d):
                    P[x, y, a, b] = np.real(np.trace(sett[y][b] @ s))
    try:
        tn = _TNR(P)
    except Exception:
        tn = np.nan
    pur = float(np.real(np.trace(rho @ rho)))
    cl1 = float(np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho))))
    if _MODE == "tnr":
        return (lab, ch, t, tn, pur, cl1)
    # V_NSIT (no-intervention): max_x || sum_a asm[x][a] - E(rho) ||_1
    Erho = fn(rho, t)
    vns = max(trace_norm(sum(asm[x]) - Erho) for x in range(2))
    ts = _TSR(asm)
    te = _TER(_CHOI(ch, t))                # channel-only TER^sep (via PPT)
    cl1 = float(np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho))))
    return (lab, ch, t, te, ts, tn, vns, pur, cl1)


# ---- state sampling (reuse mc_sweep ensemble for like-for-like comparison) ----
def sample_states(rng, d, N):
    from mc_sweep import sample_states as ss
    return ss(rng, d, N)


def anchors(d, rng, n_t):
    from mc_sweep import anchors as an
    return an(d, rng, n_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--mode", choices=["tnr", "full"], default="full")
    ap.add_argument("--N", type=int, default=100000)
    ap.add_argument("--n_jobs", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20260628)
    ap.add_argument("--n_anchor_t", type=int, default=60)
    ap.add_argument("--t_min", type=float, default=0.02)
    ap.add_argument("--t_max", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--convention", choices=["raw", "canonical"], default="raw",
                    help="raw = as archived (LAPACK-dependent phases); canonical = bases.py")
    a = ap.parse_args()
    set_convention(a.convention)
    rng = np.random.default_rng(a.seed)
    states = sample_states(rng, a.d, a.N)
    ts = np.exp(rng.uniform(np.log(a.t_min), np.log(a.t_max), a.N))
    chs = rng.choice(CH, a.N)
    jobs = [(rho, str(chs[i]), float(ts[i]), lab) for i, (rho, lab) in enumerate(states)]
    jobs += anchors(a.d, rng, a.n_anchor_t)
    print(f"[fast] d={a.d} mode={a.mode} jobs={len(jobs)} jobs_n={a.n_jobs}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ckpt = a.out + ".ckpt.npy"
    done0 = 0
    if os.path.exists(ckpt):                       # resume
        prev = np.load(ckpt, allow_pickle=True)
        done0 = len(prev)
        print(f"[fast] resume: {done0}/{len(jobs)} already computed", flush=True)
    ctx = mp.get_context("fork")
    res = list(np.load(ckpt, allow_pickle=True)) if done0 else []
    res += [None] * (len(jobs) - done0)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.n_jobs, mp_context=ctx,
                             initializer=_init, initargs=(a.d, a.mode, a.convention)) as ex:
        for i, r in enumerate(ex.map(_work, jobs[done0:], chunksize=200), start=done0):
            res[i] = r
            if (i + 1) % 5000 == 0:
                np.save(ckpt + ".tmp.npy", np.array(res[:i + 1], dtype=object))
                os.replace(ckpt + ".tmp.npy", ckpt)   # atomic partial write
                rate = (i + 1) / (time.time() - t0)
                print(f"  {i+1}/{len(jobs)} {rate:.0f}/s ETA {(len(jobs)-i-1)/rate:.0f}s", flush=True)
    print(f"[fast] wall {time.time()-t0:.0f}s", flush=True)

    res = [r for r in res if r is not None]
    lab = np.array([r[0] for r in res]); ch = np.array([r[1] for r in res])
    t = np.array([r[2] for r in res])
    if a.mode == "tnr":
        np.savez_compressed(a.out, label=lab, channel=ch, t=t,
                            TNR=np.array([r[3] for r in res]),
                            purity=np.array([r[4] for r in res]),
                            C_l1=np.array([r[5] for r in res]))
    else:
        np.savez_compressed(
            a.out, label=lab, channel=ch, t=t,
            TER_ppt=np.array([r[3] for r in res]),
            TSR=np.array([r[4] for r in res]),
            TNR=np.array([r[5] for r in res]),
            V_NSIT=np.array([r[6] for r in res]),
            purity=np.array([r[7] for r in res]),
            C_l1=np.array([r[8] for r in res]))
    print(f"[fast] saved {a.out} ({len(res)} rows)", flush=True)
    if os.path.exists(ckpt):
        os.remove(ckpt)


if __name__ == "__main__":
    main()
