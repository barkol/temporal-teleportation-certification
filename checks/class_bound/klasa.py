"""Niezależna weryfikacja granicy klasy p >= phi(T). Schemat stały: obie strony Z i F.
T z LP po deterministycznych strategiach lokalnych; p z wierności splątania F_e = p + (1-p)/d^2."""
import itertools, numpy as np
from scipy.optimize import linprog
from scipy.linalg import expm

class Q:
    def __init__(s, d):
        s.d = d; s.I = np.eye(d); w = np.exp(2j*np.pi/d)
        s.F = np.array([[w**(j*k) for k in range(d)] for j in range(d)])/np.sqrt(d)
        ST = list(itertools.product(range(d), repeat=2)); A = []
        for sa, sb in itertools.product(ST, ST):
            D = np.zeros((d, d, 2, 2))
            for x, y in itertools.product(range(2), repeat=2): D[sa[x], sb[y], x, y] = 1
            A.append(D.ravel())
        s.A = np.array(A).T
        s.L = sum(np.sqrt(k)*np.outer(s.I[k-1], s.I[k]) for k in range(1, d))
    def apply(s, S, X): return (S @ X.reshape(-1)).reshape(s.d, s.d)
    def dep(s, e): return e*np.eye(s.d**2) + (1-e)*np.outer(s.I.reshape(-1)/s.d, s.I.reshape(-1))
    def pd(s, e):
        d = s.d; S = np.zeros((d*d, d*d))
        for j, k in itertools.product(range(d), repeat=2):
            S[j*d+k, j*d+k] = 1 if j == k else e
        return S
    def lind(s, Ls):
        I = s.I; G = 0
        for L in Ls:
            LdL = L.conj().T @ L; G = G + np.kron(L, L.conj()) - 0.5*(np.kron(LdL, I) + np.kron(I, LdL.T))
        return G
    def ad(s, t, nbar=0.0):
        Ls = [np.sqrt(nbar+1)*s.L] + ([np.sqrt(nbar)*s.L.conj().T] if nbar > 0 else [])
        return expm(t*s.lind(Ls))
    def p_of(s, S):
        d = s.d; I = s.I; phi = I.reshape(-1)/np.sqrt(d)
        J = sum(np.kron(np.outer(I[a], I[b]), s.apply(S, np.outer(I[a], I[b]))) for a in range(d) for b in range(d))/d
        Fe = np.real(phi @ J @ phi); return (Fe - 1/d**2)/(1 - 1/d**2)
    def T_of(s, rho, S):
        d = s.d; B = [s.I, s.F]; P = np.zeros((d, d, 2, 2))
        for x in range(2):
            for a in range(d):
                v = B[x][:, a]; pa = np.real(v.conj() @ rho @ v); out = s.apply(S, np.outer(v, v.conj()))
                for y in range(2):
                    for b in range(d):
                        u = B[y][:, b]; P[a, b, x, y] = pa*np.real(u.conj() @ out @ u)
        r = linprog(np.ones(s.A.shape[1]), A_ub=-s.A, b_ub=-P.ravel(), bounds=(0, None), method="highs",
                    options=dict(primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10))
        assert r.status == 0; return r.fun - 1
    def plus(s, k=0): v = s.F[:, k]; return np.outer(v, v.conj())

def krzywa(q, rho, ts):
    """(T_amp(t), p_amp(t)) dla czystego tłumienia amplitudy -- krzywa phi."""
    return np.array([[q.T_of(rho, q.ad(t)), q.p_of(q.ad(t))] for t in ts])

def phi_from(curve):
    """phi(T): interpolacja p po T na krzywej (T maleje z t)."""
    c = curve[np.argsort(curve[:, 0])]
    return lambda T: np.interp(T, c[:, 0], c[:, 1])

def otoczka(curve):
    """dolna otoczka wypukła punktów (T,p) z dodanym (0,0)."""
    pts = sorted(set(map(tuple, np.vstack([curve, [[0, 0]]]))))
    h = []
    for p in pts:
        while len(h) >= 2 and np.cross(np.subtract(h[-1], h[-2]), np.subtract(p, h[-2])) <= 0: h.pop()
        h.append(p)
    h = np.array(h); return lambda T: np.interp(T, h[:, 0], h[:, 1])
