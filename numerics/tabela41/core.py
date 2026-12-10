"""Core tools: output-adapted measurements and the signalling engine.

Conventions follow the manuscript:
    P(a,b|x,y) = tr[ Pi_{b|y} E( Pi_{a|x} rho Pi_{a|x} ) ]
TNR is computed with the paper's own LP (numerics/fast_tnr.make_tnr).
"""
import sys, os
import numpy as np

NUMDIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, NUMDIR)
from fast_tnr import make_tnr  # noqa: E402
import bases                    # noqa: E402  (deterministic eigenbasis convention)

# ---------------------------------------------------------------- bases ----

def fourier_basis(d, U=None):
    """Columns = Fourier MUB vectors, optionally rotated by U (i.e. in the
    basis whose columns are U)."""
    F = bases.fourier(d)              # F[j,k] = w^{jk}/sqrt d, identical to the sweep
    if U is not None:
        F = U @ F
    return F


def projs_from_basis(B):
    """B: columns are orthonormal vectors -> list of rank-1 projectors."""
    return [np.outer(B[:, k], B[:, k].conj()) for k in range(B.shape[1])]


def eigbasis(H):
    """Deterministic orthonormal eigenbasis (columns), eigenvalues DESCENDING,
    phases / degeneracies fixed by bases.canonical_eigenbasis."""
    return bases.canonical_eigenbasis(H)


def mub_pair_from_basis(B):
    """Two settings: the basis B itself and its Fourier partner inside B."""
    d = B.shape[0]
    return [projs_from_basis(B), projs_from_basis(fourier_basis(d, U=B))]


# ------------------------------------------------------------ behaviour ----

def behaviour(rho, chan, settings_A, settings_B):
    nx, ny = len(settings_A), len(settings_B)
    da = len(settings_A[0]); db = len(settings_B[0])
    P = np.zeros((nx, ny, da, db))
    for x in range(nx):
        for a in range(da):
            Pi = settings_A[x][a]
            sig = chan(Pi @ rho @ Pi)
            for y in range(ny):
                for b in range(db):
                    P[x, y, a, b] = float(np.real(np.trace(settings_B[y][b] @ sig)))
    return P


_TNR_CACHE = {}

def tnr(P):
    key = P.shape
    if key not in _TNR_CACHE:
        _TNR_CACHE[key] = make_tnr(nx=key[0], ny=key[1], na=key[2], nb=key[3])
    return float(_TNR_CACHE[key](P))


def signalling_l1(P):
    """max over (x,x',y) of sum_b |sum_a P(a,b|x,y) - sum_a P(a,b|x',y)|.
    Any LHV behaviour has this equal to 0."""
    nx, ny = P.shape[0], P.shape[1]
    M = P.sum(axis=2)          # M[x,y,b] = Bob's marginal
    best = 0.0
    for y in range(ny):
        for x in range(nx):
            for xp in range(x + 1, nx):
                best = max(best, float(np.abs(M[x, y] - M[xp, y]).sum()))
    return best


# -------------------------------------------------------------- channels ---

def transfer_matrix(chan, d):
    """d^2 x d^2 matrix of the linear map chan in the basis |i><j|."""
    T = np.zeros((d * d, d * d), dtype=complex)
    for i in range(d):
        for j in range(d):
            E = np.zeros((d, d), dtype=complex); E[i, j] = 1.0
            T[:, i * d + j] = chan(E).reshape(-1)
    return T


def injectivity(chan, d):
    """Smallest singular value of the transfer matrix (0 <=> not injective)."""
    return float(np.linalg.svd(transfer_matrix(chan, d), compute_uv=False).min())


def chan_identity(d):
    return lambda r: r.copy()


def chan_unitary(U):
    return lambda r: U @ r @ U.conj().T


def chan_depol(d, e):
    """E(r) = e r + (1-e) tr(r) I/d.  Injective iff e != 0 and e != -1/(d^2-1)."""
    return lambda r: e * r + (1 - e) * np.trace(r) * np.eye(d) / d


def chan_phase(d, e):
    """Phase damping: off-diagonals scaled by e. Unital."""
    def f(r):
        out = np.array(r, dtype=complex)
        mask = ~np.eye(d, dtype=bool)
        out[mask] *= e
        return out
    return f


def kraus_channel(Ks):
    return lambda r: sum(K @ r @ K.conj().T for K in Ks)


def amp_damp_qutrit_kraus(g):
    """Cascade amplitude damping |2>->|1>->|0> for a qutrit, damping prob g.
    NON-unital. Injective for 0 <= g < 1."""
    s = np.sqrt(g); c = np.sqrt(1 - g)
    K0 = np.diag([1.0, c, c * c]).astype(complex)          # no jump
    K1 = np.zeros((3, 3), complex); K1[0, 1] = s           # |1> -> |0>
    K1[1, 2] = np.sqrt(2) * s * c                          # |2> -> |1>
    K2 = np.zeros((3, 3), complex); K2[0, 2] = s * s       # |2> -> |0>
    Ks = [K0, K1, K2]
    # enforce TP by construction check
    S = sum(K.conj().T @ K for K in Ks)
    assert np.allclose(S, np.eye(3), atol=1e-10), S
    return Ks


def amp_damp_generic(d, g):
    """Generic ladder amplitude damping, TP-completed numerically. NON-unital."""
    Ks = []
    K0 = np.diag([np.sqrt((1 - g) ** k) for k in range(d)]).astype(complex)
    Ks.append(K0)
    for k in range(1, d):
        K = np.zeros((d, d), complex)
        K[k - 1, k] = np.sqrt(1 - (1 - g) ** 1) * np.sqrt((1 - g) ** (k - 1))
        Ks.append(K)
    # complete to TP by adding a residual Kraus operator
    S = sum(K.conj().T @ K for K in Ks)
    R = np.eye(d) - S
    wv, V = np.linalg.eigh((R + R.conj().T) / 2)
    wv = np.clip(wv, 0, None)
    for k in range(d):
        if wv[k] > 1e-14:
            K = np.zeros((d, d), complex)
            K[0, :] = np.sqrt(wv[k]) * V[:, k].conj()
            Ks.append(K)
    S = sum(K.conj().T @ K for K in Ks)
    assert np.allclose(S, np.eye(d), atol=1e-9)
    return Ks


def random_cptp(d, rng, n_kraus=None, unital=False):
    """Random CPTP map via Stinespring: K_i = <i| V, V isometry (d*k, d)."""
    k = n_kraus or d * d
    A = rng.standard_normal((d * k, d)) + 1j * rng.standard_normal((d * k, d))
    Q, _ = np.linalg.qr(A)           # isometry d*k x d
    Ks = [Q[i * d:(i + 1) * d, :] for i in range(k)]
    if unital:
        # project onto unital by the standard trick: symmetrise with adjoint-mix
        # (simpler: mix a random unitary twirl). Not used in main runs.
        pass
    return Ks


def is_unital(chan, d, tol=1e-10):
    return float(np.abs(chan(np.eye(d) / d) - np.eye(d) / d).max()) < tol


# ------------------------------------------------- adapted measurements ----

def D_backaction(rho, chan):
    """D = E(rho - I/d) = E(rho) - E(I/d).  Hermitian, traceless."""
    d = rho.shape[0]
    D = chan(rho - np.eye(d) / d)
    return (D + D.conj().T) / 2


def alice_settings(rho):
    """Input-adapted pair: eigenbasis of rho + its Fourier MUB.
    Guarantees Delta_Z(rho) - Delta_F(rho) = rho - I/d."""
    _, V = eigbasis(rho)
    return mub_pair_from_basis(V), V


def bob_settings_fixed(V):
    """The manuscript's fixed scheme: Bob uses Alice's bases."""
    return mub_pair_from_basis(V)


def bob_settings_adaptedD(rho, chan):
    """VARIANT (iii): eigenbasis of D = E(rho - I/d), plus its Fourier MUB."""
    D = D_backaction(rho, chan)
    _, W = eigbasis(D)
    return mub_pair_from_basis(W), W


def bob_settings_adaptedErho(rho, chan):
    """VARIANT (i): eigenbasis of E(rho), plus its Fourier MUB."""
    Er = chan(rho); Er = (Er + Er.conj().T) / 2
    _, W = eigbasis(Er)
    return mub_pair_from_basis(W), W


def tnr_lower_bound(rho, chan):
    """TNR >= ||E(rho - I/d)||_1 / 2  (proved in the report)."""
    D = D_backaction(rho, chan)
    return float(np.abs(np.linalg.eigvalsh(D)).sum() / 2)


# --------------------------------------------------------------- runners ---

def run_scheme(rho, chan, bob):
    sA, V = alice_settings(rho)
    P = behaviour(rho, chan, sA, bob)
    return dict(tnr=tnr(P), sig=signalling_l1(P), P=P)


def all_schemes(rho, chan):
    sA, V = alice_settings(rho)
    out = {}
    out["fixed"] = run_scheme(rho, chan, bob_settings_fixed(V))
    bD, _ = bob_settings_adaptedD(rho, chan)
    out["adaptD"] = run_scheme(rho, chan, bD)
    bE, _ = bob_settings_adaptedErho(rho, chan)
    out["adaptErho"] = run_scheme(rho, chan, bE)
    out["bound"] = tnr_lower_bound(rho, chan)
    out["inj"] = injectivity(chan, rho.shape[0])
    out["unital"] = is_unital(chan, rho.shape[0])
    return out
