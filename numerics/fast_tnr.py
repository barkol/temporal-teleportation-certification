"""Fast TNR via a prebuilt HiGHS LP.

TNR is a Linear Program whose constraint matrix (LHV-vertex incidence) is the
SAME for every configuration -- only the target behaviour P changes. Building it
once and solving with scipy HiGHS is ~8x faster than rebuilding a cvxpy problem
per call, and agrees with the cvxpy+SCS value to solver tolerance (~1e-5).

    from fast_tnr import make_tnr
    tnr = make_tnr(nx=2, ny=2, na=3, nb=3)   # build LP once
    val = tnr(P)                              # P shape (nx,ny,na,nb)
"""
import numpy as np
from itertools import product as iprod
from scipy.optimize import linprog


# HiGHS default feasibility tolerances (1e-7) leave residuals ~1e-8 at d=4
# (256 variables); tightening them to 1e-10 removes that at no time cost
# (measured 15 ms/LP either way on 50 d=4 configurations).
HIGHS_OPTS = dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10)


def make_tnr(nx=2, ny=2, na=3, nb=3, options=None):
    opts = HIGHS_OPTS if options is None else options
    mus = list(iprod(range(na), repeat=nx))
    nus = list(iprod(range(nb), repeat=ny))
    Lm, Ln = len(mus), len(nus)
    Dmu = np.zeros((nx, na, Lm)); Dnu = np.zeros((ny, nb, Ln))
    for mi, mu in enumerate(mus):
        for x in range(nx):
            Dmu[x, mu[x], mi] = 1.0
    for ni, nu in enumerate(nus):
        for y in range(ny):
            Dnu[y, nu[y], ni] = 1.0
    rows = [np.outer(Dmu[x, a, :], Dnu[y, b, :]).ravel()
            for x in range(nx) for y in range(ny)
            for a in range(na) for b in range(nb)]
    A = np.asarray(rows)                       # (nx*ny*na*nb) x (Lm*Ln), fixed
    c = np.ones(A.shape[1])
    bounds = [(0, None)] * A.shape[1]

    def tnr(P):
        b = np.asarray(P).ravel()
        denom = float(b.sum())
        res = linprog(c, A_ub=-A, b_ub=-b, bounds=bounds, method="highs", options=opts)
        if not res.success or res.fun is None:
            return np.nan
        return (res.fun * nx * ny) / denom - 1.0

    return tnr
