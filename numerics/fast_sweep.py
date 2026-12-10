"""Monte-Carlo sweep of temporal nonlocality with rho-adapted early settings
and BOTH late-measurement schemes of the manuscript, checkpointed and
resumable.

Schemes (manuscript, def:output_adapted):
  * early (Alice): canonical eigenbasis Z of rho_A and its Fourier MUB F
    (module `bases`, deterministic phase / order / degeneracy convention);
  * late, FIXED scheme   : Bob uses the same pair (Z, F)   -> column TNR_fixed
    (this is the scheme of the published MC_d*_full_adapted.npz files);
  * late, THETA scheme   : Bob uses the canonical eigenbasis of
    Theta = E(rho_A - I/d) and its Fourier MUB          -> column TNR_theta.

Per configuration (state, channel class, time) the sweep stores
  TNR_fixed, TNR_theta, half_V_NSIT = 1/2 || sum_a E(Z_a rho Z_a) - sum_a E(F_a rho F_a) ||_1
  (lib.nsit_violation on the rho-adapted pair), half_theta_norm = 1/2 ||Theta||_1,
  half_V_monitor = 1/2 max_x || sum_a E(Pi_{a|x} rho Pi_{a|x}) - E(rho) ||_1
  (the no-intervention monitor of the published fast_sweep), half_backaction_before
  = 1/2 ||rho - I/d||_1, purity, C_l1, label, channel, t, rho, idx;
  mode "hier" adds TSR (assemblage SDP, Bob independent) and TER_ppt (channel only).

Reproducibility:
  * configuration i depends ONLY on (seed, i): rng = default_rng([seed, i]);
  * results are written in numbered part files every --block configurations;
    a restart skips parts that exist, then merges;  parts carry a hash of the
    code files and a restart with changed code is refused (--force overrides);
  * npz files are written with fixed zip timestamps, so an interrupted and
    resumed run yields a byte-identical output file.

  python fast_sweep.py --d 3 --N 100000 --out data/central_d3.npz
  python fast_sweep.py --d 3 --N 5000 --mode hier --n_anchor_t 0 --out data/central_d3_hier.npz
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import io, sys, time, json, hashlib, zipfile, argparse, multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from itertools import product as iprod
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bases as B                                   # noqa: E402
from bases import fourier, trace_norm, adapted_settings  # noqa: E402,F401  (re-export)

CH = ("amp", "phase", "depol")
KIND_P = (("pure", 0.35), ("mixed2", 0.25), ("mixedfull", 0.40))
CODE_FILES = ("fast_sweep.py", "bases.py", "fast_tnr.py", "lib.py", "lib_dgen.py")


def code_hash():
    h = hashlib.sha256()
    for f in CODE_FILES:
        h.update(open(os.path.join(HERE, f), "rb").read())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------- sampling
def n_anchor_rows(d, n_anchor_t):
    return (d + 1) * n_anchor_t * len(CH)


def realise(seed, d, N, n_anchor_t, t_min, t_max, i):
    """Configuration i: (rho, channel, t, label).  Depends only on (seed, i)
    for i < N; anchors (i >= N) depend on (seed, i - N)."""
    if i < N:
        rng = np.random.default_rng([seed, i])
        u = rng.random()
        if u < KIND_P[0][1]:
            v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
            v /= np.linalg.norm(v)
            rho, lab = np.outer(v, v.conj()), "pure"
        else:
            rank = 2 if u < KIND_P[0][1] + KIND_P[1][1] else d
            lab = "mixed2" if rank == 2 else "mixedfull"
            A = rng.standard_normal((d, rank)) + 1j * rng.standard_normal((d, rank))
            rho = A @ A.conj().T
            rho /= np.real(np.trace(rho))
        t = float(np.exp(rng.uniform(np.log(t_min), np.log(t_max))))
        ch = CH[int(rng.integers(len(CH)))]
        return rho, ch, t, lab
    k = i - N
    n_lab = d + 1
    kc = k % len(CH); k //= len(CH)
    kt = k % n_anchor_t; k //= n_anchor_t
    kl = k
    assert kl < n_lab, "anchor index out of range"
    rng = np.random.default_rng([seed, 10 ** 9 + kt])
    t = float(np.exp(rng.uniform(np.log(t_min), np.log(t_max))))
    if kl == 0:
        rho, lab = np.eye(d, dtype=complex) / d, "I/%d" % d
    else:
        rho = np.zeros((d, d), complex); rho[kl - 1, kl - 1] = 1.0
        lab = "|%d>" % (kl - 1)
    return rho, CH[kc], t, lab


# ------------------------------------------------- prebuilt SDPs (mode hier)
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


# ------------------------------------------------------------------ workers
_G = {}


def _init(d, mode, seed, N, n_anchor_t, t_min, t_max, convention):
    from fast_tnr import make_tnr
    _G.update(d=d, mode=mode, seed=seed, N=N, n_anchor_t=n_anchor_t,
              t_min=t_min, t_max=t_max, convention=convention,
              F=fourier(d), tnr=make_tnr(nx=2, ny=2, na=d, nb=d))
    if d == 3:
        import lib as L
        chans = L.CHANNELS
        _G["apply"] = lambda c, X, tt: chans[c](X, tt, 1.0)
        _G["choi"] = lambda c, tt: L.make_choi(chans[c], tt, d=3)
    else:
        import lib_dgen as L
        chans = L.CHANNELS_D
        _G["apply"] = lambda c, X, tt: chans[c](X, tt, 1.0, d)
        _G["choi"] = lambda c, tt: L.make_choi_d(chans[c], tt, d)
    if mode == "hier":
        _G["tsr"] = make_tsr_param(2, d, d, L.DEFAULT_SOLVER)
        _G["ter"] = make_terppt_param(d, L.DEFAULT_SOLVER)


def behaviour_from_asm(asm, settB, d):
    P = np.empty((2, 2, d, d))
    for x in range(2):
        for a in range(d):
            s = asm[x][a]
            for y in range(2):
                for b in range(d):
                    P[x, y, a, b] = np.real(np.trace(settB[y][b] @ s))
    return P


def _work(i):
    g = _G; d = g["d"]; F = g["F"]; ap = g["apply"]
    rho, ch, t, lab = realise(g["seed"], d, g["N"], g["n_anchor_t"], g["t_min"], g["t_max"], i)
    Id = np.eye(d, dtype=complex) / d
    if g["convention"] == "raw":
        sA = B.adapted_settings_raw(rho, d, F)
    else:
        sA = B.adapted_settings(rho, d, F)
    asm = [[ap(ch, P @ rho @ P, t) for P in sA[x]] for x in range(2)]
    Erho = ap(ch, rho, t)
    Theta = ap(ch, rho - Id, t); Theta = (Theta + Theta.conj().T) / 2
    sB = B.theta_settings(Theta, d, F)
    try:
        tnr_fixed = g["tnr"](behaviour_from_asm(asm, sA, d))
    except Exception:
        tnr_fixed = np.nan
    try:
        tnr_theta = g["tnr"](behaviour_from_asm(asm, sB, d))
    except Exception:
        tnr_theta = np.nan
    half_V = 0.5 * trace_norm(sum(asm[0]) - sum(asm[1]))
    half_theta = 0.5 * trace_norm(Theta)
    half_mon = 0.5 * max(trace_norm(sum(asm[x]) - Erho) for x in range(2))
    half_before = 0.5 * trace_norm(rho - Id)
    pur = float(np.real(np.trace(rho @ rho)))
    cl1 = float(np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho))))
    out = dict(idx=i, label=lab, channel=ch, t=t, rho=rho,
               TNR_fixed=tnr_fixed, TNR_theta=tnr_theta,
               half_V_NSIT=half_V, half_theta_norm=half_theta,
               half_V_monitor=half_mon, half_backaction_before=half_before,
               purity=pur, C_l1=cl1)
    if g["mode"] == "hier":
        out["TSR"] = g["tsr"](asm)
        out["TER_ppt"] = g["ter"](g["choi"](ch, t))
    return out


# ------------------------------------------------------- deterministic npz
def savez_deterministic(path, **arrays):
    """np.savez_compressed with fixed zip timestamps -> byte-reproducible."""
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for k in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.asanyarray(arrays[k]), allow_pickle=False)
            zi = zipfile.ZipInfo(k + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, buf.getvalue())
    os.replace(tmp, path)


def rows_to_arrays(rows):
    keys = [k for k in rows[0] if k != "rho"]
    arrs = {k: np.array([r[k] for r in rows]) for k in keys}
    arrs["rho"] = np.array([r["rho"] for r in rows])
    return arrs


# --------------------------------------------------------------------- main
class Log:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
        print(line, flush=True); self.f.write(line + "\n"); self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=3)
    ap.add_argument("--mode", choices=["central", "hier"], default="central")
    ap.add_argument("--convention", choices=["canonical", "raw"], default="canonical",
                    help="Alice's basis convention; 'raw' = eigenvectors as returned by numpy.linalg.eigh")
    ap.add_argument("--N", type=int, default=100000)
    ap.add_argument("--block", type=int, default=5000, help="configurations per part file")
    ap.add_argument("--n_jobs", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20260916)
    ap.add_argument("--n_anchor_t", type=int, default=60)
    ap.add_argument("--t_min", type=float, default=0.02)
    ap.add_argument("--t_max", type=float, default=6.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--logdir", default=None)
    ap.add_argument("--force", action="store_true", help="accept parts produced by different code")
    a = ap.parse_args()

    stem = os.path.splitext(os.path.basename(a.out))[0]
    outdir = os.path.dirname(os.path.abspath(a.out)); os.makedirs(outdir, exist_ok=True)
    logdir = a.logdir or os.path.join(os.path.dirname(outdir), "logs"); os.makedirs(logdir, exist_ok=True)
    log = Log(os.path.join(logdir, stem + ".log"))
    open(os.path.join(logdir, stem + ".pid"), "w").write(str(os.getpid()) + "\n")
    partdir = os.path.join(outdir, "parts", stem); os.makedirs(partdir, exist_ok=True)

    M = a.N + n_anchor_rows(a.d, a.n_anchor_t)
    blocks = [np.arange(k, min(k + a.block, M)) for k in range(0, M, a.block)]
    chash = code_hash()
    meta = dict(seed=a.seed, d=a.d, N=a.N, mode=a.mode, convention=a.convention,
                n_anchor_t=a.n_anchor_t, t_min=a.t_min, t_max=a.t_max, block=a.block,
                code_hash=chash, rows=M)
    log(f"[fast] start pid={os.getpid()} d={a.d} mode={a.mode} N={a.N} rows={M} "
        f"blocks={len(blocks)} n_jobs={a.n_jobs} seed={a.seed} code={chash}")

    def part_path(b):
        return os.path.join(partdir, f"part_{b:05d}.npz")

    def part_ok(b):
        p = part_path(b)
        if not os.path.exists(p):
            return False
        try:
            z = np.load(p, allow_pickle=False)
            m = json.loads(str(z["meta"]))
            n = int(z["idx"].shape[0])
        except Exception as e:
            log(f"  part {b} unreadable ({e}); recomputing"); return False
        keys = ("seed", "d", "N", "mode", "convention", "n_anchor_t", "t_min", "t_max", "block")
        if any(m.get(k) != meta[k] for k in keys) or n != len(blocks[b]):
            log(f"  part {b} has different parameters; recomputing"); return False
        if m.get("code_hash") != chash:
            if a.force:
                log(f"  part {b} produced by code {m.get('code_hash')} != {chash}; kept (--force)")
            else:
                log(f"  part {b} produced by code {m.get('code_hash')} != {chash}; REFUSED "
                    "(older than code). Delete the part or pass --force."); sys.exit(2)
        return True

    todo = [b for b in range(len(blocks)) if not part_ok(b)]
    log(f"[fast] parts present={len(blocks) - len(todo)} todo={len(todo)}")
    t0 = time.time(); done_rows = 0
    if todo:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=a.n_jobs, mp_context=ctx, initializer=_init,
                                 initargs=(a.d, a.mode, a.seed, a.N, a.n_anchor_t,
                                           a.t_min, a.t_max, a.convention)) as ex:
            total = sum(len(blocks[b]) for b in todo)
            for nb, b in enumerate(todo):
                rows = list(ex.map(_work, blocks[b].tolist(), chunksize=max(1, len(blocks[b]) // (4 * a.n_jobs))))
                arrs = rows_to_arrays(rows)
                arrs["meta"] = np.array(json.dumps(meta))
                savez_deterministic(part_path(b), **arrs)
                done_rows += len(rows); el = time.time() - t0; rate = done_rows / el
                log(f"  part {b:5d} saved  rows {done_rows}/{total}  {rate:.1f}/s  "
                    f"ETA {(total - done_rows) / rate:.0f}s")
    # ---- merge
    parts = [np.load(part_path(b), allow_pickle=False) for b in range(len(blocks))]
    keys = [k for k in parts[0].files if k != "meta"]
    merged = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    order = np.argsort(merged["idx"], kind="stable")
    merged = {k: v[order] for k, v in merged.items()}
    merged["meta"] = np.array(json.dumps(meta))
    savez_deterministic(a.out, **merged)
    h = hashlib.sha256(open(a.out, "rb").read()).hexdigest()
    summary = dict(meta, wall_s=round(time.time() - t0, 1), rows_written=int(merged["idx"].shape[0]),
                   out=os.path.abspath(a.out), sha256=h, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(summary, open(os.path.splitext(a.out)[0] + ".run.json", "w"), indent=1)
    log(f"[fast] saved {a.out} rows={summary['rows_written']} sha256={h[:16]} wall={summary['wall_s']}s")


if __name__ == "__main__":
    main()
