import numpy as np
from scipy.optimize import linprog, brentq
from ter_check import *
rho = lambda r: (1-r)*I/d + r*plus
def tnr_tight(P):
    n=Dm.shape[1]
    r=linprog(np.ones(n),A_ub=-Dm,b_ub=-P.ravel(),bounds=[(0,None)]*n,method="highs",
              options=dict(primal_feasibility_tolerance=1e-10,dual_feasibility_tolerance=1e-10))
    return r.fun-1
# exact channel, large t
for r in (0.4672,):
    for t in (8,12,16,20,24):
        ch=amp(t); P=behavior(rho(r),ch,[Zb,Fb],[Zb,Fb]); print(f"r={r} t={t}: T/p={tnr_tight(P)/p_of(ch):.6f}")
# linearised channel: E(X) ~ tr X |0><0| + eta*(c|0><1| + h.c.), c = X01 + sqrt2 X12
def lin(eta):
    def E(X):
        c = X[0,1] + np.sqrt(2)*X[1,2]
        Y = np.zeros((d,d),complex); Y[0,0]=np.trace(X); Y[0,1]=eta*c; Y[1,0]=eta*np.conj(c); return Y
    return E
def g(r, eta=1e-4):
    return tnr_tight(behavior(rho(r),lin(eta),[Zb,Fb],[Zb,Fb]))/eta
for r in (0.3,0.4,0.4672,0.5):
    print(f"r={r}: lim T/p = 4g = {4*g(r):.6f}  (eta=1e-3: {4*g(r,1e-3):.6f})")
rs = brentq(lambda r: 4*g(r)-1, 0.3, 0.6, xtol=1e-10)
print("r* =", rs, " F_sup = 1/3+4r*/9 =", 1/3+4*rs/9, " T_max=2r*/3 =", 2*rs/3)
