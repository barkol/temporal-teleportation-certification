"""Check 5: (a) optimal honest Fourier-diagonal probe at d=3 and d=4 (grid + Nelder-Mead over the simplex);
(b) thermal amplitude damping (L_down = sqrt(nbar+1) a, L_up = sqrt(nbar) a^dag, truncated) for rho_{r*} (d=3) and rho_e (d=4)."""
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
def ops(d):
    w = np.exp(2j*np.pi/d); F = np.array([[w**(a*j) for a in range(d)] for j in range(d)])/np.sqrt(d)
    a = sum(np.sqrt(k)*np.outer(np.eye(d)[k-1], np.eye(d)[k]) for k in range(1, d)); return F, a, np.eye(d)
def lind(Ls_list, d):
    I = np.eye(d); G = 0
    for L in Ls_list:
        G = G + np.kron(L, L.conj()) - 0.5*np.kron(L.conj().T@L, I) - 0.5*np.kron(I, (L.conj().T@L).T)
    return G
TS = np.concatenate([np.linspace(1e-3, 4, 400), np.linspace(4, 30, 200)])
def prep(d, nbar=0.0):
    F, a, I = ops(d); G = lind([np.sqrt(nbar+1)*a] + ([np.sqrt(nbar)*a.conj().T] if nbar > 0 else []), d)
    Ss = np.array([expm(G*t) for t in TS])
    # p from Choi: F_e = 1/d^2 sum_ij <i|E(|i><j|)|j>
    idx = [(i*d + j, i*d + j) for i in range(d) for j in range(d)]
    Fe = np.array([sum(S[i*d+j, i*d+j] for i in range(d) for j in range(d)).real/d**2 for S in Ss])
    p = (d*d*Fe - 1)/(d*d - 1)
    M = np.array([np.outer(F[:, b].conj(), F[:, b]).reshape(-1) for b in range(d)])   # <+b|X|+b> = sum_jk conj(F_jb) X_jk F_kb
    return F, I, Ss, p, M
def worst(q, d, F, I, Ss, p, M, fam=True):
    X = (sum(q[b]*np.outer(F[:, b], F[:, b].conj()) for b in range(d)) - I/d).reshape(-1)
    Th = Ss@X; T = 0.5*np.abs((Th@M.T).real).sum(1)
    r = np.max(T/p)
    T0 = 0.5*np.abs(q - 1/d).sum()
    if fam:  # depolarizing and phase damping: max ratio T0 (at e=1)
        r = max(r, T0)
    return T0, r
def honest_T0(q, d, *args):
    q = np.abs(q)/np.abs(q).sum(); T0, r = worst(q, d, *args); return T0/max(1.0, r)
for d in (3, 4):
    args = prep(d); rng = np.random.default_rng(d)
    best = (0, None)
    for _ in range(4000):
        q = rng.dirichlet(np.ones(d)*rng.choice([0.2, 1, 5])); v = honest_T0(q, d, *args)
        if v > best[0]: best = (v, q)
    for _ in range(3):   # Nelder-Mead refinements from the best and perturbed starts
        res = minimize(lambda q: -honest_T0(q, d, *args), best[1] + rng.normal(0, 0.02, d), method="Nelder-Mead",
                       options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000})
        if -res.fun > best[0]: best = (-res.fun, np.abs(res.x)/np.abs(res.x).sum())
    Tb = best[0]; print(f"(a) d={d}: max honest T0 over Fourier-diagonal probes = {Tb:.6f} -> guarantee {1/d+(d-1)*Tb/d:.6f}")
r3 = 9*(np.sqrt(2)-1)/8
for d, q, lab in ((3, np.array([r3+(1-r3)/3, (1-r3)/3, (1-r3)/3]), "rho_r* (d=3)"), (4, np.array([.5, 0, .5, 0]), "rho_e (d=4)")):
    for nbar in (0.0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        F, I, Ss, p, M = prep(d, nbar); T0, r = worst(q, d, F, I, Ss, p, M, fam=False)
        print(f"(b) {lab}, nbar={nbar}: max_t T/p (thermal AD) = {r:.4f}")
