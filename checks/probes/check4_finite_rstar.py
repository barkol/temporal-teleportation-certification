"""Check 4: finite-statistics example of the paper recomputed for the probe rho_{r*} at d=3
Bob's marginals for Alice x in {Z,F}, Bob y in {Z,F}; eq:Tlow with eps = sqrt(2/n ln(4(2^d-2)/delta))."""
import numpy as np
rng = np.random.default_rng(20261124)
d, delta = 3, 0.01
rs = 9*(np.sqrt(2)-1)/8
def case(e):
    # depolarizing and phase damping give the same Bob marginals for this probe (Z-diagonal 1/3, unital channels)
    pF_afterF = np.array([1/3 + 2*e*rs/3, 1/3 - e*rs/3, 1/3 - e*rs/3])   # <+_b|E(rho)|+_b>
    pU = np.ones(3)/3                                                    # all other (x,y) marginals
    return pF_afterF, pU
lnK = np.log(4*(2**d - 2)/delta)
eps = lambda n: np.sqrt(2/n*lnK)
for label, e in (("t=0.1", np.exp(-0.1)), ("t->0", 1.0)):
    pFF, pU = case(e); W = 0.5*np.abs(pFF - pU).sum()
    nmin = 2*lnK/(W - 0.25)**2
    print(f"{label}: W=T={W:.4f}  asymptotic F>={1/3+2*W/3:.4f}  n_min(T_low>1/4)={nmin:.0f}  "
          f"exact F: depol {1/3+2*e/3:.4f}, phase {1/3+2*(1+3*e)/4/3:.4f}")
    for n in (10**4, 2*10**4, 10**5):
        Tl = max(0, W - eps(n))
        R = 20000
        cZF = rng.multinomial(n, pU, R)/n;  cFF = rng.multinomial(n, pFF, R)/n   # Bob y=F after Alice Z, F
        cZZ = rng.multinomial(n, pU, R)/n;  cFZ = rng.multinomial(n, pU, R)/n    # Bob y=Z after Alice Z, F
        What = np.maximum(0.5*np.abs(cZF - cFF).sum(1), 0.5*np.abs(cZZ - cFZ).sum(1))
        Tsim = np.maximum(0, What - eps(n))
        print(f"   n={n:>6}: eps={eps(n):.4f}  T_low(W)={Tl:.4f}  F>={1/3+2*Tl/3:.4f}  | sim: P(T_low>1/4)={np.mean(Tsim>0.25):.2f}  "
              f"max T_low={Tsim.max():.4f}  exceed W: {int(np.sum(Tsim>W))}")
