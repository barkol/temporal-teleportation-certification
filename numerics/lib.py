"""
Common utilities for the TER/TSR/TNR sweep.

Nothing here depends on qutip; we use numpy + scipy + cvxpy only.
"""

import numpy as np
import cvxpy as cp
from functools import lru_cache

# Solver used for all published numbers: MOSEK (commercial, free academic
# licence).  Falls back to the open-source SCS solver when MOSEK is not
# installed; individual robustness values may then differ by up to ~1e-4
# (the TNR = 0 classification is unaffected).  The fallback is announced once.
DEFAULT_SOLVER = "MOSEK" if "MOSEK" in cp.installed_solvers() else "SCS"
if DEFAULT_SOLVER != "MOSEK":
    import warnings
    warnings.warn("MOSEK not available: falling back to SCS (published values used MOSEK; "
                  "expect differences up to ~1e-4 on individual robustness values)")

# ---------- Wigner phase-space point operators for d=3 ----------

_w = (-1 - 1j*np.sqrt(3))/2
_wc = np.conj(_w)

K = np.zeros((9, 3, 3), dtype=complex)
K[0] = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=complex)
K[1] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=complex)
K[2] = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=complex)
K[3] = np.array([[1, 0, 0], [0, 0, _w], [0, _wc, 0]], dtype=complex)
K[4] = np.array([[0, _w, 0], [_wc, 0, 0], [0, 0, 1]], dtype=complex)
K[5] = np.array([[0, 0, _w], [0, 1, 0], [_wc, 0, 0]], dtype=complex)
K[6] = K[3].T
K[7] = K[4].T
K[8] = K[5].T

# Cached eigendecomposition (Hermitian)
_K_eig = []
for i in range(9):
    H = (K[i] + K[i].conj().T) / 2
    w, V = np.linalg.eigh(H)
    _K_eig.append((w, V))

def K_eigendecomp(i):
    return _K_eig[i]


# ---------- Standard channels (qutrit) ----------

def chan_phase(rho, t, kappa=1.0):
    e = np.exp(-kappa * t)
    out = rho.copy()
    out[0, 1] *= e; out[1, 0] *= e
    out[0, 2] *= e; out[2, 0] *= e
    out[1, 2] *= e; out[2, 1] *= e
    return out


def chan_depol(rho, t, kappa=1.0, d=3):
    """Depolarizing channel: E(rho) = e*rho + (1-e)*(I/d)*tr(rho).
    Linear in rho so it can be applied to sub-normalised inputs."""
    e = np.exp(-kappa * t)
    return e * rho + (1 - e) * np.eye(d) / d * np.trace(rho)


def chan_amp(rho, t, kappa=1.0):
    """Cascade amplitude damping for a qutrit, exponential form from Eqn (App)."""
    e = np.exp(-kappa * t)
    e2 = np.exp(-2 * kappa * t)
    e1h = np.exp(-kappa * t / 2)
    e3h = np.exp(-3 * kappa * t / 2)
    out = np.zeros_like(rho)
    out[0, 0] = e2 * rho[0, 0]
    out[0, 1] = e3h * rho[0, 1]
    out[0, 2] = e * rho[0, 2]
    out[1, 0] = e3h * rho[1, 0]
    out[1, 1] = 2 * (e - e2) * rho[0, 0] + e * rho[1, 1]
    out[1, 2] = np.sqrt(2) * (e1h - e3h) * rho[0, 1] + e1h * rho[1, 2]
    out[2, 0] = e * rho[2, 0]
    out[2, 1] = np.sqrt(2) * (e1h - e3h) * rho[1, 0] + e1h * rho[2, 1]
    out[2, 2] = (e2 - 2 * e + 1) * rho[0, 0] + (1 - e) * rho[1, 1] + rho[2, 2]
    return out


CHANNELS = {"amp": chan_amp, "phase": chan_phase, "depol": chan_depol}


# ---------- State sampling ----------

def random_pure(rng):
    v = rng.standard_normal(3) + 1j * rng.standard_normal(3)
    v /= np.linalg.norm(v)
    return np.outer(v, v.conj())


def random_mixed(rng, rank=3):
    A = rng.standard_normal((3, rank)) + 1j * rng.standard_normal((3, rank))
    rho = A @ A.conj().T
    return rho / np.real(np.trace(rho))


def random_wigner(rng, max_tries=400):
    for _ in range(max_tries):
        c = rng.uniform(0, 1, 9)
        rho = sum(c[i] * K[i] for i in range(9))
        rho = rho / np.real(np.trace(rho))
        H = (rho + rho.conj().T) / 2
        if np.linalg.eigvalsh(H).min() < -1e-10:
            continue
        if all(np.real(np.trace(rho @ K[i])) > -1e-10 for i in range(9)):
            return H
    return None


# ---------- Coherence measures ----------

def coherence_l1(rho):
    return float(np.sum(np.abs(rho)) - np.sum(np.abs(np.diag(rho))))


def coherence_relent(rho):
    H = (rho + rho.conj().T) / 2
    eigs = np.linalg.eigvalsh(H)
    eigs = np.clip(np.real(eigs), 1e-15, None)
    diag = np.clip(np.real(np.diag(rho)), 1e-15, None)
    S_diag = -float(np.sum(diag * np.log(diag)))
    S_rho = -float(np.sum(eigs * np.log(eigs)))
    return max(0.0, S_diag - S_rho)


# ---------- MUB measurements for qutrit ----------

def qutrit_mubs(num_settings=2):
    """Return projectors {Pi_{a|x}}_{a,x} for `num_settings` MUBs."""
    settings = []
    # Computational basis
    settings.append([np.outer(e, e.conj()) for e in np.eye(3)])
    # Fourier basis
    w = np.exp(2j * np.pi / 3)
    F = np.array([[1, 1, 1], [1, w, w**2], [1, w**2, w]]) / np.sqrt(3)
    settings.append([np.outer(F[:, k], F[:, k].conj()) for k in range(3)])
    # Two more MUBs (full 4 for d=3): D_+ and D_- bases
    if num_settings >= 3:
        D1 = np.array([[1, 1, 1], [w, w**2, 1], [w, 1, w**2]]) / np.sqrt(3)
        settings.append([np.outer(D1[:, k], D1[:, k].conj()) for k in range(3)])
    if num_settings >= 4:
        D2 = np.array([[1, 1, 1], [w**2, w, 1], [w**2, 1, w]]) / np.sqrt(3)
        settings.append([np.outer(D2[:, k], D2[:, k].conj()) for k in range(3)])
    return settings[:num_settings]


# ---------- PDO construction (non-contextual, Wigner basis) ----------

def make_choi(channel, t, kappa=1.0, d=3):
    """Choi state of the channel: rho_E = (id (x) E)(|Phi+><Phi+|) where
    |Phi+> = (1/sqrt(d)) sum_k |kk>. Equivalently rho_E = (1/d) sum_kl |k><l| (x) E(|k><l|).
    This is unit-trace and positive semidefinite for any CP channel."""
    R = np.zeros((d * d, d * d), dtype=complex)
    for k in range(d):
        for l in range(d):
            E_kl = channel(np.outer(np.eye(d)[k], np.eye(d)[l]).astype(complex), t, kappa)
            R += np.kron(np.outer(np.eye(d)[k], np.eye(d)[l]), E_kl)
    return R / d


def make_pdo(rho_A, channel, t, kappa=1.0):
    """
    R^PDO = (1/N) sum_{ij} <K_i x K_j> K_i x K_j
    with <K_i x K_j> = sum_a a * tr[K_j . E(Pi_{i,a} rho_A Pi_{i,a})].
    """
    R = np.zeros((9, 9), dtype=complex)
    # Precompute E(Pi_{i,a} rho_A Pi_{i,a}) once per (i,a)
    evolved = []  # evolved[i] = list over eigenvalues with (a, E(rho_{i,a}))
    for i in range(9):
        a_vals, V = K_eigendecomp(i)
        rec = []
        for k in range(3):
            v = V[:, k:k + 1]
            Pk = v @ v.conj().T
            rho_ka = Pk @ rho_A @ Pk
            E_rho = channel(rho_ka, t, kappa)
            rec.append((a_vals[k], E_rho))
        evolved.append(rec)
    for i in range(9):
        for j in range(9):
            cij = 0 + 0j
            for a, E_rho in evolved[i]:
                cij += a * np.trace(K[j] @ E_rho)
            R += cij * np.kron(K[i], K[j])
    R /= np.trace(R)
    return R


# ---------- Assemblage and behaviour ----------

def assemblage(rho_A, channel, t, settings, kappa=1.0):
    """
    Returns assemblage[x][a] = tilde_rho_{a|x} =
        E(sqrt(M_{a|x}) rho_A sqrt(M_{a|x})).
    For projective M, sqrt(M)=M.
    """
    out = []
    for x_meas in settings:
        out.append([])
        for Pi in x_meas:
            sigma = Pi @ rho_A @ Pi
            out[-1].append(channel(sigma, t, kappa))
    return out  # list[x] -> list[a] -> 3x3


def behaviour(rho_A, channel, t, settings_A, settings_B, kappa=1.0):
    """P[x,y,a,b] = tr[M_{b|y} E(sqrt(M_{a|x}) rho sqrt(M_{a|x}))]."""
    nx = len(settings_A)
    ny = len(settings_B)
    P = np.zeros((nx, ny, 3, 3))
    for x in range(nx):
        for a in range(3):
            sigma = settings_A[x][a] @ rho_A @ settings_A[x][a]
            sigma_t = channel(sigma, t, kappa)
            for y in range(ny):
                for b in range(3):
                    val = np.trace(settings_B[y][b] @ sigma_t)
                    P[x, y, a, b] = np.real(val)
    return P


def nsit_violation(rho_A, channel, t, settings, kappa=1.0):
    """V_NSIT = max over x1,x2 of trace-norm of sum_a (rho_{a|x1} - rho_{a|x2})."""
    asm = assemblage(rho_A, channel, t, settings, kappa)
    sums = [sum(asm[x]) for x in range(len(settings))]
    nx = len(sums)
    best = 0.0
    for x1 in range(nx):
        for x2 in range(x1 + 1, nx):
            D = sums[x1] - sums[x2]
            best = max(best, float(np.sum(np.abs(np.linalg.eigvalsh((D + D.conj().T) / 2)))))
    return best


# ---------- SDPs ----------

def partial_transpose_B(M, d=3):
    """Partial transpose on subsystem B for a d^2 x d^2 matrix on H_A (x) H_B."""
    M_rs = np.reshape(M, (d, d, d, d))
    return np.reshape(np.transpose(M_rs, (0, 3, 2, 1)), (d * d, d * d))


def ter_ppt(R, d=3, solver=DEFAULT_SOLVER, solver_opts=None):
    """PPT-robustness of R: minimal R_tilde >= 0 with (R + R_tilde) PPT.

    For qubits this coincides with the entanglement robustness used in the
    Mal--Pal--Banerjee hierarchy proof. For d>=3 it is an upper bound on
    the separability-robustness; bound entangled (PPT) Choi states can
    leave a gap.
    """
    if solver_opts is None:
        solver_opts = {}
    n = d * d
    Rtil = cp.Variable((n, n), hermitian=True)
    # Build a CVXPY expression for the partial transpose of (R + Rtil).
    # We use the fact that partial transpose is a linear map; we encode it
    # explicitly as a permutation on the indices.
    M = R + Rtil
    # M[ai, bj] -> M_PT[ai, bj] where (a,i)->row, (b,j)->col indices.
    # PT on B swaps col-j and row-j of B.
    rows = []
    for a in range(d):
        for j in range(d):
            cols = []
            for b in range(d):
                for i in range(d):
                    # M_PT[a*d+j, b*d+i] = M[a*d+i, b*d+j]
                    cols.append(M[a * d + i, b * d + j])
            rows.append(cp.hstack(cols))
    M_PT = cp.vstack(rows)
    cons = [Rtil >> 0, M_PT >> 0]
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(Rtil))), cons)
    prob.solve(solver=solver, **solver_opts)
    return float(prob.value) if prob.value is not None else np.nan


def ter(R, solver=DEFAULT_SOLVER, solver_opts=None):
    """TER = min tr(R_tilde) s.t. R + R_tilde >= 0, R_tilde >= 0.

    The PSD constraint on R_tilde is required for the SDP to be bounded;
    it is implicit in the original definition (R_tilde = gamma * R' with
    gamma >= 0 and R' a positive multiple of a unit-trace PDO arising
    from noise). Without it the SDP is degenerate.
    """
    if solver_opts is None:
        solver_opts = {}
    Rtil = cp.Variable((9, 9), hermitian=True)
    cons = [R + Rtil >> 0, Rtil >> 0]
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(Rtil))), cons)
    prob.solve(solver=solver, **solver_opts)
    return float(prob.value) if prob.value is not None else np.nan


def tsr(asm, settings, solver=DEFAULT_SOLVER, solver_opts=None):
    """
    TSR via the SDP (Eq.~TSR_SDP in paper):
      min sum_lambda tr(rho_lambda) - 1
      s.t. sum_lambda D(a|x,lambda) rho_lambda  >=  rho_{a|x},
           rho_lambda  >=  0.
    Deterministic strategies lambda enumerate functions x -> a.
    """
    if solver_opts is None:
        solver_opts = {}
    nx = len(settings)
    na = len(settings[0])
    # Deterministic strategies: each lambda is a tuple (a_for_x=0, a_for_x=1, ...)
    from itertools import product as iprod
    lambdas = list(iprod(range(na), repeat=nx))
    L = len(lambdas)
    rho_l = [cp.Variable((3, 3), hermitian=True) for _ in range(L)]
    cons = [r >> 0 for r in rho_l]
    for x in range(nx):
        for a in range(na):
            S = sum(rho_l[idx] for idx, lam in enumerate(lambdas) if lam[x] == a)
            cons.append(S - asm[x][a] >> 0)
    obj = cp.Minimize(cp.real(cp.trace(sum(rho_l))) - 1)
    prob = cp.Problem(obj, cons)
    prob.solve(solver=solver, **solver_opts)
    return float(prob.value) if prob.value is not None else np.nan


# ---------- Worker entry points (importable so multiprocessing can pickle them) ----------

def evaluate_S1(rho, channel_name, t, num_settings=2):
    settings = qutrit_mubs(num_settings)
    chan = CHANNELS[channel_name]
    R = make_pdo(rho, chan, t)
    R_choi = make_choi(chan, t, d=3)  # the Choi state-over-time
    asm = assemblage(rho, chan, t, settings)
    P = behaviour(rho, chan, t, settings, settings)
    v = nsit_violation(rho, chan, t, settings)
    cl1 = coherence_l1(rho)
    cre = coherence_relent(rho)
    try:
        TE = ter(R)
    except Exception:
        TE = np.nan
    try:
        TE_choi = ter(R_choi)
    except Exception:
        TE_choi = np.nan
    try:
        TE_ppt = ter_ppt(R_choi)
    except Exception:
        TE_ppt = np.nan
    try:
        TS = tsr(asm, settings)
    except Exception:
        TS = np.nan
    try:
        TN = tnr(P)
    except Exception:
        TN = np.nan
    purity = float(np.real(np.trace(rho @ rho)))
    return dict(t=t, channel=channel_name,
                TER=TE, TER_choi=TE_choi, TER_ppt=TE_ppt,
                TSR=TS, TNR=TN, V_NSIT=v,
                C_l1=cl1, C_rel=cre, purity=purity)


def evaluate_S4(rho, t, num_settings=2,
                solver_opts=None):
    settings = qutrit_mubs(num_settings)
    if solver_opts is None:
        solver_opts = dict(eps=1e-9, max_iters=200_000, verbose=False)
    chan = CHANNELS["phase"]
    asm = assemblage(rho, chan, t, settings)
    P = behaviour(rho, chan, t, settings, settings)
    v = nsit_violation(rho, chan, t, settings)
    TS = tsr(asm, settings, solver_opts=solver_opts)
    TN = tnr(P, solver_opts=solver_opts)
    return dict(t=t, TSR=TS, TNR=TN, V_NSIT=v)


def tnr(P, solver=DEFAULT_SOLVER, solver_opts=None):
    """
    TNR via the LP (paper Eq. TNR_SDP):
      min  [sum_{x,y,a,b,mu,nu} r_munu D(a|x,mu) D(b|y,nu) / sum_{x,y,a,b} P(a,b|x,y)] - 1
      s.t. sum_{mu,nu} r_munu D(a|x,mu) D(b|y,nu) >= P(a,b|x,y),
           r_munu >= 0.
    P shape: (nx, ny, na, nb).
    """
    if solver_opts is None:
        solver_opts = {}
    nx, ny, na, nb = P.shape
    from itertools import product as iprod
    mus = list(iprod(range(na), repeat=nx))
    nus = list(iprod(range(nb), repeat=ny))
    Lm, Ln = len(mus), len(nus)
    r = cp.Variable((Lm, Ln), nonneg=True)
    # Build constraint coefficients D_a_x_mu and D_b_y_nu
    Dmu = np.zeros((nx, na, Lm))
    for mi, mu in enumerate(mus):
        for x in range(nx):
            Dmu[x, mu[x], mi] = 1.0
    Dnu = np.zeros((ny, nb, Ln))
    for ni, nu in enumerate(nus):
        for y in range(ny):
            Dnu[y, nu[y], ni] = 1.0
    cons = []
    for x in range(nx):
        for y in range(ny):
            for a in range(na):
                for b in range(nb):
                    coeff = np.outer(Dmu[x, a, :], Dnu[y, b, :])
                    cons.append(cp.sum(cp.multiply(coeff, r)) >= P[x, y, a, b])
    obj_num = cp.sum(r) * (na * nb)  # sum over a,b of D(a|x,mu)D(b|y,nu) is 1 for each (x,y); summed over (x,y,a,b) it's nx*ny - WAIT
    # Actually: for fixed (x,y), sum_{a,b} sum_{mu,nu} r_munu D D  = sum_{mu,nu} r_munu (sum_a D)(sum_b D) = sum_{mu,nu} r_munu * 1 * 1 = sum r.
    # Summed over (x,y), it's nx*ny * sum r.
    denom = float(P.sum())
    obj_val = (cp.sum(r) * nx * ny) / denom - 1
    prob = cp.Problem(cp.Minimize(obj_val), cons)
    prob.solve(solver=solver, **solver_opts)
    return float(prob.value) if prob.value is not None else np.nan
