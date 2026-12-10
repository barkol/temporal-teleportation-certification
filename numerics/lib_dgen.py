"""
General odd-prime dimension extension of lib.py.

Implements Heisenberg-Weyl Wigner phase-space operators K_{(p,q)} for
any odd prime d, generalised channels (phase damping, depolarizing,
amp-cascade), MUBs, and the SDPs (TER, TER^PPT, TSR, TNR).

The d=3 case agrees with lib.py up to an irrelevant relabelling of the
nine point operators.
"""

import numpy as np
import cvxpy as cp
DEFAULT_SOLVER = "MOSEK" if "MOSEK" in cp.installed_solvers() else "SCS"
from itertools import product as iprod


def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    for k in range(3, int(np.sqrt(n)) + 1, 2):
        if n % k == 0: return False
    return True


def modular_inverse(a, n):
    """a^{-1} mod n, for gcd(a,n)=1."""
    g, x, _ = _extended_gcd(a, n)
    if g != 1:
        raise ValueError(f"No modular inverse for {a} mod {n}")
    return x % n


def _extended_gcd(a, b):
    if b == 0:
        return a, 1, 0
    g, x1, y1 = _extended_gcd(b, a % b)
    return g, y1, x1 - (a // b) * y1


def hw_displacement(p, q, d):
    """Heisenberg-Weyl displacement operator D_{(p,q)} for odd prime d.
    D_{(p,q)} = omega^{-pq/2} Z^p X^q  (with /2 = inverse of 2 mod d)."""
    omega = np.exp(2j * np.pi / d)
    half = modular_inverse(2, d)
    Z = np.diag([omega**k for k in range(d)])
    X = np.zeros((d, d), dtype=complex)
    for k in range(d):
        X[(k + 1) % d, k] = 1.0
    Zp = np.linalg.matrix_power(Z, p)
    Xq = np.linalg.matrix_power(X, q)
    return omega ** (-p * q * half % d) * Zp @ Xq


def parity_op(d):
    """Parity P|k> = |-k mod d>."""
    P = np.zeros((d, d), dtype=complex)
    for k in range(d):
        P[(-k) % d, k] = 1.0
    return P


def wigner_K(d):
    """Return d^2 Wigner phase-space point operators K_{(p,q)} as a (d^2, d, d) array.
    Properties: sum K = d*I, tr(K_i K_j) = d delta_ij, tr(K_i) = 1."""
    if not is_prime(d) or d % 2 == 0:
        raise ValueError(f"d={d} must be an odd prime")
    P = parity_op(d)
    K = np.zeros((d * d, d, d), dtype=complex)
    for i, (p, q) in enumerate(iprod(range(d), repeat=2)):
        D = hw_displacement(p, q, d)
        K[i] = D @ P @ D.conj().T
    return K


def qudit_mubs(d, num_settings=2):
    """Computational and Fourier MUBs for odd prime d. Optionally
    additional MUBs from Heisenberg-Weyl."""
    settings = []
    settings.append([np.outer(e, e.conj()) for e in np.eye(d)])
    omega = np.exp(2j * np.pi / d)
    F = np.array([[omega ** (k * j) / np.sqrt(d) for j in range(d)] for k in range(d)])
    settings.append([np.outer(F[:, k], F[:, k].conj()) for k in range(d)])
    return settings[:num_settings]


# ---------- Channels for general d ----------

def chan_id(rho, t, kappa=1.0, d=None):
    return rho.copy()


def chan_phase_d(rho, t, kappa=1.0, d=None):
    """Phase damping: E(rho) = e*rho + (1-e)*diag(rho).
    Linear; trace-preserving. Off-diagonals dampen by factor e."""
    e = np.exp(-kappa * t)
    out = rho.copy()
    n = rho.shape[0]
    for i in range(n):
        for j in range(n):
            if i != j:
                out[i, j] *= e
    return out


def chan_depol_d(rho, t, kappa=1.0, d=None):
    """Depolarizing: E(rho) = e*rho + (1-e)*(I/d)*tr(rho). Linear."""
    if d is None:
        d = rho.shape[0]
    e = np.exp(-kappa * t)
    return e * rho + (1 - e) * np.eye(d, dtype=complex) / d * np.trace(rho)


def chan_amp_d(rho, t, kappa=1.0, d=None):
    """Cascade amplitude damping for d-dim system. Lowering operator
    a|k> = sqrt(k)|k-1>; integrates the master equation
    drho/dt = kappa(2 a rho a^dag - {a^dag a, rho})/2."""
    if d is None:
        d = rho.shape[0]
    a = np.zeros((d, d), dtype=complex)
    for k in range(1, d):
        a[k - 1, k] = np.sqrt(k)
    adag_a = a.conj().T @ a
    # Solve master equation by matrix exponential of the Liouvillian
    # vec(drho/dt) = L vec(rho) with L = kappa[a (x) a* - 0.5*(adag_a (x) I + I (x) adag_a^T)]
    I = np.eye(d, dtype=complex)
    L = kappa * (np.kron(a, a.conj())
                 - 0.5 * np.kron(adag_a, I)
                 - 0.5 * np.kron(I, adag_a.T))
    from scipy.linalg import expm
    Ut = expm(L * t)
    rho_vec = rho.flatten(order='F')
    out_vec = Ut @ rho_vec
    return out_vec.reshape((d, d), order='F')


CHANNELS_D = {"phase": chan_phase_d, "depol": chan_depol_d, "amp": chan_amp_d, "id": chan_id}


# ---------- State sampling ----------

def random_pure_d(rng, d):
    v = rng.standard_normal(d) + 1j * rng.standard_normal(d)
    v /= np.linalg.norm(v)
    return np.outer(v, v.conj())


def random_mixed_d(rng, d, rank=None):
    if rank is None:
        rank = d
    A = rng.standard_normal((d, rank)) + 1j * rng.standard_normal((d, rank))
    rho = A @ A.conj().T
    return rho / np.real(np.trace(rho))


# ---------- PDO and Choi for general d ----------

def make_pdo_d(rho_A, channel, t, d, kappa=1.0):
    """Wigner-basis non-contextual PDO for arbitrary odd prime d."""
    K = wigner_K(d)
    n = d * d
    R = np.zeros((n, n), dtype=complex)
    evolved = []
    for i in range(n):
        H = (K[i] + K[i].conj().T) / 2
        a_vals, V = np.linalg.eigh(H)
        rec = []
        for k in range(d):
            v = V[:, k:k+1]
            Pk = v @ v.conj().T
            rho_ka = Pk @ rho_A @ Pk
            E_rho = channel(rho_ka, t, kappa, d)
            rec.append((a_vals[k], E_rho))
        evolved.append(rec)
    for i in range(n):
        for j in range(n):
            cij = 0 + 0j
            for a, E_rho in evolved[i]:
                cij += a * np.trace(K[j] @ E_rho)
            R += cij * np.kron(K[i], K[j])
    R /= np.trace(R)
    return R


def make_choi_d(channel, t, d, kappa=1.0):
    """Choi state of the channel."""
    R = np.zeros((d * d, d * d), dtype=complex)
    I = np.eye(d, dtype=complex)
    for k in range(d):
        for l in range(d):
            E_kl = channel(np.outer(I[k], I[l]).astype(complex), t, kappa, d)
            R += np.kron(np.outer(I[k], I[l]), E_kl)
    return R / d


# ---------- Assemblage / behaviour / NSIT ----------

def assemblage_d(rho_A, channel, t, settings, d, kappa=1.0):
    out = []
    for x_meas in settings:
        out.append([])
        for Pi in x_meas:
            sigma = Pi @ rho_A @ Pi
            out[-1].append(channel(sigma, t, kappa, d))
    return out


def behaviour_d(rho_A, channel, t, settings_A, settings_B, d, kappa=1.0):
    nx = len(settings_A); ny = len(settings_B)
    P = np.zeros((nx, ny, d, d))
    for x in range(nx):
        for a in range(d):
            sigma = settings_A[x][a] @ rho_A @ settings_A[x][a]
            sigma_t = channel(sigma, t, kappa, d)
            for y in range(ny):
                for b in range(d):
                    P[x, y, a, b] = float(np.real(np.trace(settings_B[y][b] @ sigma_t)))
    return P


def nsit_violation_d(rho_A, channel, t, settings, d, kappa=1.0):
    asm = assemblage_d(rho_A, channel, t, settings, d, kappa)
    sums = [sum(asm[x]) for x in range(len(settings))]
    nx = len(sums)
    best = 0.0
    for x1 in range(nx):
        for x2 in range(x1 + 1, nx):
            D = sums[x1] - sums[x2]
            best = max(best, float(np.sum(np.abs(np.linalg.eigvalsh((D + D.conj().T) / 2)))))
    return best


# ---------- SDPs ----------

def ter_d(R, d, solver=DEFAULT_SOLVER):
    n = d * d
    Rtil = cp.Variable((n, n), hermitian=True)
    cons = [R + Rtil >> 0, Rtil >> 0]
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(Rtil))), cons)
    prob.solve(solver=solver)
    return float(prob.value) if prob.value is not None else np.nan


def partial_transpose_B_d(M, d):
    M_rs = np.reshape(M, (d, d, d, d))
    return np.reshape(np.transpose(M_rs, (0, 3, 2, 1)), (d * d, d * d))


def ter_ppt_d(R, d, solver=DEFAULT_SOLVER):
    n = d * d
    Rtil = cp.Variable((n, n), hermitian=True)
    M = R + Rtil
    rows = []
    for a in range(d):
        for j in range(d):
            cols = []
            for b in range(d):
                for i in range(d):
                    cols.append(M[a * d + i, b * d + j])
            rows.append(cp.hstack(cols))
    M_PT = cp.vstack(rows)
    cons = [Rtil >> 0, M_PT >> 0]
    prob = cp.Problem(cp.Minimize(cp.real(cp.trace(Rtil))), cons)
    prob.solve(solver=solver)
    return float(prob.value) if prob.value is not None else np.nan


def tsr_d(asm, settings, d, solver=DEFAULT_SOLVER):
    nx = len(settings); na = d
    lambdas = list(iprod(range(na), repeat=nx))
    L = len(lambdas)
    rho_l = [cp.Variable((d, d), hermitian=True) for _ in range(L)]
    cons = [r >> 0 for r in rho_l]
    for x in range(nx):
        for a in range(na):
            S = sum(rho_l[idx] for idx, lam in enumerate(lambdas) if lam[x] == a)
            cons.append(S - asm[x][a] >> 0)
    obj = cp.Minimize(cp.real(cp.trace(sum(rho_l))) - 1)
    prob = cp.Problem(obj, cons)
    prob.solve(solver=solver)
    return float(prob.value) if prob.value is not None else np.nan


def tnr_d(P, d, solver=DEFAULT_SOLVER):
    nx, ny, na, nb = P.shape
    mus = list(iprod(range(na), repeat=nx))
    nus = list(iprod(range(nb), repeat=ny))
    Lm, Ln = len(mus), len(nus)
    r = cp.Variable((Lm, Ln), nonneg=True)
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
    denom = float(P.sum())
    obj_val = (cp.sum(r) * nx * ny) / denom - 1
    prob = cp.Problem(cp.Minimize(obj_val), cons)
    prob.solve(solver=solver)
    return float(prob.value) if prob.value is not None else np.nan


def evaluate_S1_d(rho, channel_name, t, d, num_settings=2):
    settings = qudit_mubs(d, num_settings)
    chan = CHANNELS_D[channel_name]
    asm = assemblage_d(rho, chan, t, settings, d)
    P = behaviour_d(rho, chan, t, settings, settings, d)
    v = nsit_violation_d(rho, chan, t, settings, d)
    R_choi = make_choi_d(chan, t, d)
    try: TS = tsr_d(asm, settings, d)
    except Exception: TS = np.nan
    try: TN = tnr_d(P, d)
    except Exception: TN = np.nan
    try: TE_ppt = ter_ppt_d(R_choi, d)
    except Exception: TE_ppt = np.nan
    purity = float(np.real(np.trace(rho @ rho)))
    return dict(t=t, channel=channel_name, d=d,
                TER_ppt=TE_ppt, TSR=TS, TNR=TN, V_NSIT=v, purity=purity)
