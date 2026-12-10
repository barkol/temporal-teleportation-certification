"""Two decisive searches for the non-unitality question (point 3 of the task).

S1.  A NON-UNITAL injective CPTP map with  E(rho) = I/d  exactly.
     Then the "output deviation from the maximally mixed state",
     E(rho) - I/d, is ZERO, yet rho != I/d.  If TNR > 0 there, the quantity
     driving TNR is NOT E(rho) - I/d but D = E(rho) - E(I/d) = E(rho - I/d).

S2.  A channel on which VARIANT (i) (Bob = eigenbasis of E(rho) + MUB) fails
     while VARIANT (iii) (Bob = eigenbasis of D) works.
"""
import numpy as np
from scipy.optimize import minimize
import core

d = 3
RHO = np.diag([0.5, 0.3, 0.2]).astype(complex)
NK = 3          # number of Kraus operators


def isometry(p):
    A = (p[:2 * NK * d * d:2] + 1j * p[1:2 * NK * d * d:2]).reshape(NK * d, d)
    Q, R = np.linalg.qr(A)
    # fix phases for smoothness
    Q = Q * (np.sign(np.real(np.diag(R))) + 0j)
    return Q


def kraus(p):
    Q = isometry(p)
    return [Q[i * d:(i + 1) * d, :] for i in range(NK)]


def chan_of(p):
    Ks = kraus(p)
    return lambda r: sum(K @ r @ K.conj().T for K in Ks)


# ---------------------------------------------------------------- S1 ------
def cost_S1(p):
    ch = chan_of(p)
    Er = ch(RHO)
    c = np.abs(Er - np.eye(d) / d).sum() ** 2
    # push away from unitality and from non-injectivity
    nonunital = np.abs(ch(np.eye(d) / d) - np.eye(d) / d).sum()
    inj = core.injectivity(ch, d)
    return c - 0.05 * min(nonunital, 0.30) - 0.05 * min(inj, 0.20)


def search_S1(seed=1, tries=60):
    rng = np.random.default_rng(seed)
    best, bv = None, np.inf
    for _ in range(tries):
        p0 = rng.standard_normal(2 * NK * d * d)
        r = minimize(cost_S1, p0, method="Nelder-Mead",
                     options=dict(maxiter=60000, maxfev=60000, xatol=1e-10, fatol=1e-14))
        ch = chan_of(r.x)
        err = np.abs(ch(RHO) - np.eye(d) / d).sum()
        if err < 1e-7 and not core.is_unital(ch, d) and core.injectivity(ch, d) > 1e-3:
            return r.x, err
        if r.fun < bv:
            bv, best = r.fun, r.x
    return best, np.abs(chan_of(best)(RHO) - np.eye(d) / d).sum()


# ---------------------------------------------------------------- S2 ------
def cost_S2(p):
    ch = chan_of(p)
    inj = core.injectivity(ch, d)
    if inj < 1e-4:
        return 10.0
    bE, _ = core.bob_settings_adaptedErho(RHO, ch)
    sA, _ = core.alice_settings(RHO)
    P = core.behaviour(RHO, ch, sA, bE)
    s = core.signalling_l1(P)
    return s - 0.02 * min(inj, 0.1) - 0.02 * min(core.tnr_lower_bound(RHO, ch), 0.05)


def search_S2(seed=2, tries=40):
    rng = np.random.default_rng(seed)
    best, bv = None, np.inf
    for _ in range(tries):
        p0 = rng.standard_normal(2 * NK * d * d)
        r = minimize(cost_S2, p0, method="Nelder-Mead",
                     options=dict(maxiter=40000, maxfev=40000, xatol=1e-9, fatol=1e-12))
        if r.fun < bv:
            bv, best = r.fun, r.x
    return best, bv


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=150)

    print("=" * 78)
    print("S1: non-unital injective CPTP with E(rho) = I/d exactly")
    print("=" * 78)
    p, err = search_S1()
    ch = chan_of(p)
    print("  || E(rho) - I/d ||_1        = %.3e   <-- output deviation VANISHES" % err)
    print("  E(I/d) eigenvalues          =", np.linalg.eigvalsh(ch(np.eye(d) / d)))
    print("  unital?                     =", core.is_unital(ch, d))
    print("  injectivity (min sing val)  = %.6f" % core.injectivity(ch, d))
    D = core.D_backaction(RHO, ch)
    print("  ||D||_1 = ||E(rho-I/d)||_1  = %.6f" % np.abs(np.linalg.eigvalsh(D)).sum())
    res = core.all_schemes(RHO, ch)
    print("  lower bound ||D||_1/2       = %.6f" % res["bound"])
    for k in ("fixed", "adaptErho", "adaptD"):
        print("  %-10s TNR = %.6f   signalling = %.6f" % (k, res[k]["tnr"], res[k]["sig"]))
    np.save("chan_S1_params.npy", p)

    print()
    print("=" * 78)
    print("S2: channel defeating VARIANT (i) (Bob = eigenbasis of E(rho))")
    print("=" * 78)
    p2, v2 = search_S2()
    ch2 = chan_of(p2)
    res2 = core.all_schemes(RHO, ch2)
    print("  injectivity = %.6f   unital = %s" % (res2["inj"], res2["unital"]))
    print("  ||E(rho)-I/d||_1 = %.6f" % np.abs(np.linalg.eigvalsh(
        (ch2(RHO) - np.eye(d) / d + (ch2(RHO) - np.eye(d) / d).conj().T) / 2)).sum())
    print("  ||D||_1 = %.6f    lower bound = %.6f" % (2 * res2["bound"], res2["bound"]))
    for k in ("fixed", "adaptErho", "adaptD"):
        print("  %-10s TNR = %.6f   signalling = %.6f" % (k, res2[k]["tnr"], res2[k]["sig"]))
    np.save("chan_S2_params.npy", p2)
