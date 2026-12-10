"""Independent solvers for the TNR linear program.

Written from the definitions in the manuscript:
  eq:born   P(a,b|x,y) = tr[ M_{b|y} E( sqrt(M_{a|x}) rho sqrt(M_{a|x}) ) ]
  eq:LHV    P = sum_{mu,nu} p(mu,nu) D(a|x,mu) D(b|y,nu)
  eq:TNR    TNR = min beta s.t. (P + beta Q)/(1+beta) in LHV, Q a behavior
  eq:TSR_SDP  TSR = min tr(sum_l sigma_l) - 1 s.t. sum_l D(a|x,l) sigma_l >= sigma_{a|x}
  eq:Vnsit  V = max_x || sum_a sigma_{a|x} - E(rho) ||_1
Nothing here is copied from numerics/ (fast_tnr.py, lib.py).
"""
import json
import logging
import time
from itertools import product

import numpy as np
import scipy.sparse as sps
from scipy.linalg import expm
from scipy.optimize import linprog

# ----------------------------------------------------------------- basics


def log_setup(path):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(path, mode="a"), logging.StreamHandler()],
    )
    return logging.getLogger()


def fourier(d):
    """Columns |+_k> = d^{-1/2} sum_j omega^{kj} |j>, omega = exp(2 pi i/d)."""
    j = np.arange(d)
    return np.exp(2j * np.pi * np.outer(j, j) / d) / np.sqrt(d)


def rand_unitary(d, rng):
    z = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(z)
    return q * (np.diag(r) / np.abs(np.diag(r)))


def rand_state(d, rng, rank=None):
    if rank is None:
        rank = d
    g = rng.normal(size=(d, rank)) + 1j * rng.normal(size=(d, rank))
    rho = g @ g.conj().T
    return rho / np.trace(rho).real


def unitary_from_params(theta, d):
    """theta: d*d real parameters -> Hermitian generator -> U = exp(iH)."""
    H = np.zeros((d, d), dtype=complex)
    k = 0
    for i in range(d):
        H[i, i] = theta[k]
        k += 1
    for i in range(d):
        for j in range(i + 1, d):
            H[i, j] = theta[k] + 1j * theta[k + 1]
            H[j, i] = np.conj(H[i, j])
            k += 2
    return expm(1j * H)


# ---------------------------------------------------------------- channels


class Channel:
    """CPTP map given by Kraus operators."""

    def __init__(self, kraus, name=""):
        self.K = [np.asarray(k, dtype=complex) for k in kraus]
        self.d = self.K[0].shape[0]
        self.name = name

    def __call__(self, X):
        return sum(k @ X @ k.conj().T for k in self.K)

    def check_tp(self):
        S = sum(k.conj().T @ k for k in self.K)
        return np.max(np.abs(S - np.eye(self.d)))

    def transfer(self):
        d = self.d
        T = np.zeros((d * d, d * d), dtype=complex)
        for i in range(d):
            for j in range(d):
                E = np.zeros((d, d), dtype=complex)
                E[i, j] = 1
                T[:, i * d + j] = self(E).ravel()
        return T

    def min_sv_traceless(self):
        """Smallest singular value of the map restricted to traceless
        Hermitian operators (injectivity in the sense of thm:necessity_inj)."""
        d = self.d
        basis = traceless_hermitian_basis(d)
        cols = []
        for B in basis:
            Y = self(B)
            cols.append(np.concatenate([Y.real.ravel(), Y.imag.ravel()]))
        M = np.array(cols).T
        return np.linalg.svd(M, compute_uv=False).min()

    def unital_defect(self):
        return np.max(np.abs(self(np.eye(self.d)) - np.eye(self.d)))


def traceless_hermitian_basis(d):
    out = []
    for i in range(d):
        for j in range(i + 1, d):
            B = np.zeros((d, d), dtype=complex)
            B[i, j] = B[j, i] = 1
            out.append(B / np.sqrt(2))
            B = np.zeros((d, d), dtype=complex)
            B[i, j] = -1j
            B[j, i] = 1j
            out.append(B / np.sqrt(2))
    for k in range(1, d):
        B = np.zeros((d, d), dtype=complex)
        for i in range(k):
            B[i, i] = 1
        B[k, k] = -k
        out.append(B / np.sqrt(k * (k + 1)))
    return out


def identity_channel(d):
    return Channel([np.eye(d)], "id")


def unitary_channel(U):
    return Channel([U], "unitary")


def rand_channel(d, rng, kraus_rank=None):
    """Random CPTP map from a Haar-random isometry d -> d*r (generically
    non-unital, generically injective)."""
    if kraus_rank is None:
        kraus_rank = rng.integers(1, d * d + 1)
    r = kraus_rank
    V = rand_unitary(d * r, rng)[:, :d]  # isometry d -> d r
    K = [V[i * d:(i + 1) * d, :] for i in range(r)]
    return Channel(K, f"randKraus{r}")


def rand_unital(d, rng, n=3):
    p = rng.dirichlet(np.ones(n))
    K = [np.sqrt(p[i]) * rand_unitary(d, rng) for i in range(n)]
    return Channel(K, f"mixU{n}")


def depol(d, eta):
    """E(s) = eta s + (1-eta) tr(s) I/d, Kraus via Heisenberg-Weyl."""
    X = np.roll(np.eye(d), 1, axis=0)
    Z = np.diag(np.exp(2j * np.pi * np.arange(d) / d))
    K = [np.sqrt(eta + (1 - eta) / d**2) * np.eye(d)]
    for a in range(d):
        for b in range(d):
            if a == 0 and b == 0:
                continue
            K.append(np.sqrt((1 - eta) / d**2) * np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b))
    return Channel(K, f"depol{eta:.3f}")


def phase_damp(d, lam):
    """Off-diagonals multiplied by lam (computational basis)."""
    K = [np.sqrt(lam) * np.eye(d)]
    for k in range(d):
        P = np.zeros((d, d))
        P[k, k] = 1
        K.append(np.sqrt(1 - lam) * P)
    return Channel(K, f"phase{lam:.3f}")


def amp_damp_qubit(gamma):
    K0 = np.array([[1, 0], [0, np.sqrt(1 - gamma)]])
    K1 = np.array([[0, np.sqrt(gamma)], [0, 0]])
    return Channel([K0, K1], f"amp{gamma:.3f}")


def amp_cascade(d, gamma):
    """Cascade amplitude damping |k> -> |k-1> with rate gamma per step
    (single-step Kraus form, real Kraus operators)."""
    K0 = np.diag([1.0] + [np.sqrt(1 - gamma)] * (d - 1))
    K = [K0]
    for k in range(1, d):
        L = np.zeros((d, d))
        L[k - 1, k] = np.sqrt(gamma)
        K.append(L)
    return Channel(K, f"ampc{gamma:.3f}")


# ------------------------------------------------------------- quantities


def theta_op(rho, E):
    d = rho.shape[0]
    return E(rho - np.eye(d) / d)


def half_trace_norm(H):
    return 0.5 * np.sum(np.abs(np.linalg.eigvalsh((H + H.conj().T) / 2)))


def eig_basis(H):
    """Columns = eigenvectors of Hermitian H (ascending eigenvalues)."""
    w, V = np.linalg.eigh((H + H.conj().T) / 2)
    return V, w


def dephase(rho, B):
    """D_x(rho) = sum_a Pi_a rho Pi_a for basis B (columns)."""
    d = rho.shape[0]
    out = np.zeros(rho.shape, dtype=complex)
    for a in range(d):
        v = B[:, a:a + 1]
        P = v @ v.conj().T
        out += P @ rho @ P
    return out


def v_nsit(rho, E, basesA):
    """eq:Vnsit with the no-intervention marginal E(rho)."""
    ref = E(rho)
    return max(2 * half_trace_norm(E(dephase(rho, B)) - ref) for B in basesA)


def assemblage(rho, E, basesA):
    """sigma[x][a] = E(Pi_{a|x} rho Pi_{a|x})."""
    d = rho.shape[0]
    out = []
    for B in basesA:
        row = []
        for a in range(d):
            v = B[:, a:a + 1]
            P = v @ v.conj().T
            row.append(E(P @ rho @ P))
        out.append(row)
    return out


def behavior(rho, E, basesA, basesB):
    """P[x,y,a,b] from eq:born with rank-one projective settings."""
    d = rho.shape[0]
    sig = assemblage(rho, E, basesA)
    X, Y = len(basesA), len(basesB)
    P = np.zeros((X, Y, d, d))
    for x in range(X):
        for y in range(Y):
            B = basesB[y]
            for a in range(d):
                for b in range(d):
                    v = B[:, b]
                    P[x, y, a, b] = np.real(v.conj() @ sig[x][a] @ v)
    return P


def behavior_povm(rho, E, basesA, povmsB):
    d = rho.shape[0]
    sig = assemblage(rho, E, basesA)
    X, Y = len(basesA), len(povmsB)
    nb = max(len(M) for M in povmsB)
    P = np.zeros((X, Y, d, nb))
    for x in range(X):
        for y in range(Y):
            for a in range(d):
                for b, M in enumerate(povmsB[y]):
                    P[x, y, a, b] = np.real(np.trace(M @ sig[x][a]))
    return P


# ---------------------------------------------------------------- TNR LP


class TNR:
    """min sum_l w_l  s.t.  sum_l w_l D_A(a|x,l) D_B(b|y,l) >= P(a,b|x,y), w>=0.
    TNR = optimum - 1.  Deterministic strategies l = (a_1..a_X, b_1..b_Y).
    Built once per (X,Y,na,nb) shape; independent of fast_tnr.py."""

    def __init__(self, X, Y, na, nb):
        self.shape = (X, Y, na, nb)
        stratA = list(product(range(na), repeat=X))
        stratB = list(product(range(nb), repeat=Y))
        nA, nB = len(stratA), len(stratB)
        rows, cols = [], []
        # row index r = ((x*Y + y)*na + a)*nb + b ; column c = iA*nB + iB
        for iA, sa in enumerate(stratA):
            for iB, sb in enumerate(stratB):
                c = iA * nB + iB
                for x in range(X):
                    for y in range(Y):
                        r = ((x * Y + y) * na + sa[x]) * nb + sb[y]
                        rows.append(r)
                        cols.append(c)
        nrow = X * Y * na * nb
        self.A = sps.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(nrow, nA * nB))
        self.n = nA * nB

    def __call__(self, P, return_w=False):
        b = np.asarray(P, dtype=float).ravel()
        res = linprog(np.ones(self.n), A_ub=-self.A, b_ub=-b, bounds=(0, None), method="highs")
        if not res.success:
            raise RuntimeError(res.message)
        val = res.fun - 1.0
        if return_w:
            return val, res.x
        return val


class TNR_LHVnoise:
    """LHV-TNR variant (manuscript after eq:TNR_SDP): Q itself LHV.
    P + beta Q = (1+beta) R,  Q, R in LHV.  Variables wR >= 0, wQ >= 0 with
    sum_l (wR_l - wQ_l) D_l = P exactly; beta = sum wQ (= sum wR - 1).
    Returns beta or np.inf when infeasible."""

    def __init__(self, X, Y, na, nb):
        self.base = TNR(X, Y, na, nb)

    def __call__(self, P):
        A = self.base.A
        n = self.base.n
        Aeq = sps.hstack([A, -A]).tocsr()
        beq = np.asarray(P, dtype=float).ravel()
        c = np.concatenate([np.zeros(n), np.ones(n)])
        res = linprog(c, A_eq=Aeq, b_eq=beq, bounds=(0, None), method="highs")
        if res.status == 2:
            return np.inf
        if not res.success:
            raise RuntimeError(res.message)
        return res.fun


def tnr_cvx(P, solver="MOSEK"):
    """Cross-check of the LP with cvxpy (different code path)."""
    import cvxpy as cp
    X, Y, na, nb = P.shape
    stratA = list(product(range(na), repeat=X))
    stratB = list(product(range(nb), repeat=Y))
    w = cp.Variable((len(stratA), len(stratB)), nonneg=True)
    cons = []
    for x in range(X):
        for y in range(Y):
            for a in range(na):
                for b in range(nb):
                    ia = [i for i, s in enumerate(stratA) if s[x] == a]
                    ib = [i for i, s in enumerate(stratB) if s[y] == b]
                    cons.append(cp.sum(w[np.ix_(ia, ib)]) >= P[x, y, a, b])
    prob = cp.Problem(cp.Minimize(cp.sum(w)), cons)
    prob.solve(solver=solver)
    return prob.value - 1.0


# ---------------------------------------------------------------- TSR SDP


def tsr_sdp(sig, solver="MOSEK"):
    """eq:TSR_SDP. sig[x][a] assemblage, hidden variable l = (a_1..a_X)."""
    import cvxpy as cp
    X = len(sig)
    na = len(sig[0])
    d = sig[0][0].shape[0]
    strat = list(product(range(na), repeat=X))
    S = [cp.Variable((d, d), hermitian=True) for _ in strat]
    cons = [s >> 0 for s in S]
    for x in range(X):
        for a in range(na):
            tot = sum(S[i] for i, st in enumerate(strat) if st[x] == a)
            cons.append(tot - sig[x][a] >> 0)
    obj = cp.real(sum(cp.trace(s) for s in S))
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=solver)
    return prob.value - 1.0


# ------------------------------------------------------------- schemes


def canonical_alice(rho):
    """Z = eigenbasis of rho, F = its Fourier MUB (Z F)."""
    Z, _ = eig_basis(rho)
    return [Z, Z @ fourier(rho.shape[0])]


def theta_bob(rho, E, second="fourier", rng=None, phases=None):
    """Bob: eigenbasis of Theta, plus a second basis."""
    d = rho.shape[0]
    W, w = eig_basis(theta_op(rho, E))
    if phases is not None:
        W = W @ np.diag(np.exp(1j * phases))
    if second == "fourier":
        B2 = W @ fourier(d)
    elif second == "random":
        B2 = rand_unitary(d, rng)
    elif second == "randphase_fourier":
        B2 = W @ np.diag(np.exp(2j * np.pi * rng.random(d))) @ fourier(d)
    elif second == "none":
        return [W]
    else:
        raise ValueError(second)
    return [W, B2]


def save_json(path, obj):
    def conv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, complex):
            return [o.real, o.imag]
        raise TypeError(type(o))
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=conv)


class Stopwatch:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self):
        return time.time() - self.t0
