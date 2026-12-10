"""Monte-Carlo sweep with CONTINUOUS random times -- de-stratifies the scatter
figures (no fixed time grid -> no banding). One invocation = one (d, mode, N).

  --mode tnr : TNR, purity, C_l1            (cheap, ~12 ms; Figs 1 & 8)
  --mode full: TER,TER_ppt,TSR,TNR,V_NSIT,C_l1,purity  (~0.4 s; Figs 4 & 5)

Each config = (random state, random channel, random log-uniform t in [0.02,6]).
Canonical anchors (|0>,|1>,|2>,I/d for d=3; I/d for d=5) appended at many times
so the basis rings / TNR=0 markers survive.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import time, argparse, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

CH = ["amp", "phase", "depol"]


def basis_state(d, k):
    m = np.zeros((d, d), complex); m[k, k] = 1.0; return m


def sample_states(rng, d, N):
    """Return list of (rho, label) covering the purity range."""
    out = []
    if d == 3:
        import lib as L
        for _ in range(N):
            u = rng.random()
            if u < 0.35:
                out.append((L.random_pure(rng), "pure"))
            elif u < 0.60:
                out.append((L.random_mixed(rng, rank=2), "mixed2"))
            else:
                out.append((L.random_mixed(rng, rank=3), "mixed3"))
    else:
        import lib_dgen as L
        for _ in range(N):
            u = rng.random()
            if u < 0.35:
                out.append((L.random_pure_d(rng, d), "pure"))
            elif u < 0.60:
                out.append((L.random_mixed_d(rng, d, rank=2), "mixed2"))
            else:
                out.append((L.random_mixed_d(rng, d, rank=d), "mixedfull"))
    return out


def anchors(d, rng, n_t):
    """canonical fixed points at many random times (rings / TNR=0 markers)."""
    ts = np.exp(rng.uniform(np.log(0.02), np.log(6.0), n_t))
    items = []
    iod = np.eye(d, dtype=complex) / d
    labels = [("I/%d" % d, iod)]
    if d == 3:
        for k in range(3):
            labels.append(("|%d>" % k, basis_state(3, k)))
    for lab, rho in labels:
        for t in ts:
            for ch in CH:
                items.append((rho, ch, float(t), lab))
    return items


# ---- workers (module-level so fork inherits) ----
_D = None; _MODE = None; _MUBS = None


def _init(d, mode):
    global _D, _MODE, _MUBS
    _D, _MODE = d, mode
    if d == 3:
        import lib as L; _MUBS = L.qutrit_mubs(2)
    else:
        import lib_dgen as L; _MUBS = L.qudit_mubs(d, 2)


def _work(arg):
    rho, ch, t, lab = arg
    if _D == 3:
        import lib as L
        cl1 = float(L.coherence_l1(rho))
        pur = float(np.real(np.trace(rho @ rho)))
        if _MODE == "tnr":
            try:
                TN = L.tnr(L.behaviour(rho, L.CHANNELS[ch], t, _MUBS, _MUBS))
            except Exception:
                TN = np.nan
            return (lab, ch, t, TN, cl1, pur)
        r = L.evaluate_S1(rho, ch, t)
        return (lab, ch, t, r["TER"], r["TER_ppt"], r["TSR"], r["TNR"],
                r["V_NSIT"], cl1, pur)
    else:
        import lib_dgen as L
        pur = float(np.real(np.trace(rho @ rho)))
        try:
            TN = L.tnr_d(L.behaviour_d(rho, L.CHANNELS_D[ch], t, _MUBS, _MUBS, _D), _D)
        except Exception:
            TN = np.nan
        return (lab, ch, t, TN, pur)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--mode", choices=["tnr", "full"], default="tnr")
    ap.add_argument("--N", type=int, default=100000)
    ap.add_argument("--n_jobs", type=int, default=28)
    ap.add_argument("--seed", type=int, default=20260628)
    ap.add_argument("--n_anchor_t", type=int, default=60)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    states = sample_states(rng, a.d, a.N)
    ts = np.exp(rng.uniform(np.log(0.02), np.log(6.0), a.N))
    chs = rng.choice(CH, a.N)
    jobs = [(rho, str(chs[i]), float(ts[i]), lab)
            for i, (rho, lab) in enumerate(states)]
    jobs += anchors(a.d, rng, a.n_anchor_t)
    print(f"[mc] d={a.d} mode={a.mode} N={a.N} (+{len(jobs)-a.N} anchors) "
          f"jobs={len(jobs)} jobs_n={a.n_jobs}", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ctx = mp.get_context("fork")
    res = [None] * len(jobs)
    t0 = time.time()
    # NOTE: this script measures in FIXED MUBs (lib.qutrit_mubs / lib_dgen.qudit_mubs)
    # and is NOT the rho_A-adapted scheme reported in the paper; every published
    # dataset was produced by fast_sweep.py (adapted_settings).
    with ProcessPoolExecutor(max_workers=a.n_jobs, mp_context=ctx,
                             initializer=_init, initargs=(a.d, a.mode)) as ex:
        futs = {ex.submit(_work, j): i for i, j in enumerate(jobs)}
        done = 0
        for f in as_completed(futs):
            res[futs[f]] = f.result(); done += 1
            if done % 5000 == 0:
                r = done / (time.time() - t0)
                print(f"  {done}/{len(jobs)} {r:.0f}/s ETA {(len(jobs)-done)/r:.0f}s",
                      flush=True)
    print(f"[mc] wall {time.time()-t0:.0f}s", flush=True)

    res = [r for r in res if r is not None]
    lab = np.array([r[0] for r in res]); ch = np.array([r[1] for r in res])
    t = np.array([r[2] for r in res])
    if a.mode == "tnr" and a.d == 3:
        TNR = np.array([r[3] for r in res]); C = np.array([r[4] for r in res])
        pur = np.array([r[5] for r in res])
        np.savez_compressed(a.out, label=lab, channel=ch, t=t,
                            TNR=TNR, C_l1=C, purity=pur)
    elif a.mode == "tnr":
        TNR = np.array([r[3] for r in res]); pur = np.array([r[4] for r in res])
        np.savez_compressed(a.out, label=lab, channel=ch, t=t,
                            TNR=TNR, purity=pur)
    else:
        np.savez_compressed(
            a.out, label=lab, channel=ch, t=t,
            TER=np.array([r[3] for r in res]),
            TER_ppt=np.array([r[4] for r in res]),
            TSR=np.array([r[5] for r in res]),
            TNR=np.array([r[6] for r in res]),
            V_NSIT=np.array([r[7] for r in res]),
            C_l1=np.array([r[8] for r in res]),
            purity=np.array([r[9] for r in res]))
    print(f"[mc] saved {a.out} ({len(res)} rows)", flush=True)


if __name__ == "__main__":
    main()
