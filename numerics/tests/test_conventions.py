"""Regression test for the deterministic basis convention.

For 200 random complex states (full rank, rank 2, pure, exactly degenerate)
and random standard channels we feed `canonical_eigenbasis` with a legal but
scrambled eigendecomposition (random phases, random unitary inside every
degenerate cluster, reversed column order) and require that
  * the canonical basis U is identical            (max |dU|   < 1e-12),
  * the behaviour P(a,b|x,y) is identical         (max |dP|   < 1e-12),
  * TNR_fixed and TNR_theta are identical         (max |dTNR| < 1e-12).
For contrast the PUBLISHED implementation (raw eigh) is subjected to the
same scrambling and its TNR spread is reported.

Run:  ~/anaconda3/bin/python tests/test_conventions.py   (from numerics/)
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import bases as B                      # noqa: E402
from fast_tnr import make_tnr          # noqa: E402
import lib as L3                       # noqa: E402
import lib_dgen as LD                  # noqa: E402

SEED = 20260916
NCONF = 200
TOL = 1e-12
CH = ("amp", "phase", "depol")


def apply(ch, X, t, d):
    if d == 3:
        return L3.CHANNELS[ch](X, t, 1.0)
    return LD.CHANNELS_D[ch](X, t, 1.0, d)


def scrambled_eigh(rng, degen_tol=1e-9):
    """A legal eigh: same eigenvalues, eigenvectors rephased, rotated inside
    degenerate clusters, and returned in reversed order."""
    def eigh(H):
        w, U = np.linalg.eigh(H)
        U = U.astype(complex).copy()
        d = len(w)
        U *= np.exp(2j * np.pi * rng.random(d))[None, :]
        i = 0
        while i < d:
            j = i + 1
            while j < d and abs(w[j - 1] - w[j]) < degen_tol:
                j += 1
            if j - i > 1:
                A = rng.standard_normal((j - i, j - i)) + 1j * rng.standard_normal((j - i, j - i))
                Q, _ = np.linalg.qr(A)
                U[:, i:j] = U[:, i:j] @ Q
            i = j
        return w[::-1].copy(), U[:, ::-1].copy()
    return eigh


def random_state(rng, d, kind):
    if kind == "pure":
        v = rng.standard_normal(d) + 1j * rng.standard_normal(d); v /= np.linalg.norm(v)
        return np.outer(v, v.conj())
    if kind == "mixed2":
        A = rng.standard_normal((d, 2)) + 1j * rng.standard_normal((d, 2))
    elif kind == "full":
        A = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
    elif kind == "degenerate":            # exact repeated eigenvalue, random basis
        p = rng.dirichlet(np.ones(d)); p[1] = p[0]; p /= p.sum()
        A = rng.standard_normal((d, d)) + 1j * rng.standard_normal((d, d))
        U, _ = np.linalg.qr(A)
        rho = U @ np.diag(p) @ U.conj().T
        return (rho + rho.conj().T) / 2
    elif kind == "maxmixed":
        return np.eye(d, dtype=complex) / d
    rho = A @ A.conj().T
    return rho / np.real(np.trace(rho))


def behaviour(rho, ch, t, d, sA, sB):
    P = np.empty((2, 2, d, d))
    for x in range(2):
        for a in range(d):
            s = apply(ch, sA[x][a] @ rho @ sA[x][a], t, d)
            for y in range(2):
                for b in range(d):
                    P[x, y, a, b] = np.real(np.trace(sB[y][b] @ s))
    return P


def main():
    rng = np.random.default_rng(SEED)
    kinds = ["full"] * 90 + ["mixed2"] * 40 + ["pure"] * 40 + ["degenerate"] * 20 + ["maxmixed"] * 10
    dims = [3] * 120 + [2] * 30 + [4] * 50
    rng.shuffle(kinds); rng.shuffle(dims)
    tnr_lp = {d: make_tnr(2, 2, d, d) for d in (2, 3, 4)}
    Fd = {d: B.fourier(d) for d in (2, 3, 4)}
    dU = dP = dT = 0.0
    dT_raw = []
    t0 = time.time()
    for i in range(NCONF):
        d, kind = dims[i], kinds[i]
        rho = random_state(rng, d, kind)
        ch = CH[i % 3]; t = float(np.exp(rng.uniform(np.log(0.02), np.log(6.0))))
        Theta = apply(ch, rho - np.eye(d) / d, t, d)
        # reference (LAPACK eigh) and 3 scrambled variants
        vals = []
        for v in range(4):
            eigh = np.linalg.eigh if v == 0 else scrambled_eigh(rng)
            _, U = B.canonical_eigenbasis(rho, eigh=eigh)
            _, W = B.canonical_eigenbasis(Theta, eigh=eigh)
            sA = B.mub_pair(U, Fd[d]); sB = B.mub_pair(W, Fd[d])
            Pf = behaviour(rho, ch, t, d, sA, sA)
            Pt = behaviour(rho, ch, t, d, sA, sB)
            vals.append((U, W, Pf, Pt, tnr_lp[d](Pf), tnr_lp[d](Pt)))
        for v in range(1, 4):
            dU = max(dU, np.abs(vals[v][0] - vals[0][0]).max(), np.abs(vals[v][1] - vals[0][1]).max())
            dP = max(dP, np.abs(vals[v][2] - vals[0][2]).max(), np.abs(vals[v][3] - vals[0][3]).max())
            dT = max(dT, abs(vals[v][4] - vals[0][4]), abs(vals[v][5] - vals[0][5]))
        # contrast: the published raw-eigh implementation under the same scrambling
        raw = []
        for v in range(3):
            eigh = np.linalg.eigh if v == 0 else scrambled_eigh(rng)
            _, U = eigh((rho + rho.conj().T) / 2)
            sA = B.mub_pair(U, Fd[d])
            raw.append(tnr_lp[d](behaviour(rho, ch, t, d, sA, sA)))
        dT_raw.append(max(abs(raw[1] - raw[0]), abs(raw[2] - raw[0])))
    dT_raw = np.asarray(dT_raw)
    res = dict(n_configs=NCONF, seed=SEED, tol=TOL,
               max_dU=float(dU), max_dP=float(dP), max_dTNR=float(dT),
               passed=bool(dU < TOL and dP < TOL and dT < TOL),
               raw_eigh_max_dTNR=float(dT_raw.max()),
               raw_eigh_median_dTNR=float(np.median(dT_raw)),
               raw_eigh_frac_above_1e6=float(np.mean(dT_raw > 1e-6)),
               kinds=dict(zip(*np.unique(kinds, return_counts=True))),
               dims=dict(zip(*[list(map(int, a)) for a in np.unique(dims, return_counts=True)])),
               seconds=round(time.time() - t0, 1))
    res["kinds"] = {k: int(v) for k, v in res["kinds"].items()}
    print(json.dumps(res, indent=1))
    out = os.path.join(HERE, "test_conventions_result.json")
    json.dump(res, open(out, "w"), indent=1)
    print("PASS" if res["passed"] else "FAIL")
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()
