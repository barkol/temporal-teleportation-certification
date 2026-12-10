"""Dokładna phi z wzorów zamkniętych (d=2,3) i liczby do tekstu wariantu B."""
import json, numpy as np
from scipy.optimize import brentq
from klasa import Q, krzywa, otoczka
s2 = np.sqrt(2); rs = 9*(s2-1)/8
def T3(eta, r): return 2*r/9*((1+s2)*eta + eta**2 + (1-s2)*eta**3)
def p3(eta): return eta*(2+3*eta+2*eta**2+eta**3)/8
def phi3(T, r):
    if T <= 0: return 0.0
    if T >= T3(1, r): return 1.0
    return p3(brentq(lambda e: T3(e, r)-T, 0, 1, xtol=1e-15))
def phi2(T): return 4*T*(1+T)/3
def F(d, p): return 1/d + (d-1)*p/d
def eps(n, d, delta): return np.sqrt(2/n*np.log(4*(2**d-2)/delta))
R = {}
# kontrola wzorów zamkniętych z LP
q3 = Q(3); q2 = Q(2); q4 = Q(4)
dev = 0
for r in (rs, 1.0):
    rho = (1-r)*q3.I/3 + r*q3.plus(0)
    for t in (0.05, 0.3, 1, 3, 8):
        e = np.exp(-t/2); dev = max(dev, abs(q3.T_of(rho, q3.ad(t)) - T3(e, r)), abs(q3.p_of(q3.ad(t)) - p3(e)))
for t in (0.05, 0.3, 1, 3):
    e = np.exp(-t/2); dev = max(dev, abs(q2.T_of(q2.plus(0), q2.ad(t)) - e/2), abs(q2.p_of(q2.ad(t)) - e*(2+e)/3))
R["max_odchylenie_wzorow_zamknietych"] = dev
# losowe złożenia/mieszaniny d=3 z dokładną phi (r=1 i r*), d=2
rng = np.random.default_rng(1209)
def rnd(q):
    S = np.eye(q.d**2)
    for _ in range(rng.integers(2, 5)):
        k = rng.integers(3); S = (q.dep(rng.random()) if k == 0 else q.pd(rng.random()) if k == 1 else q.ad(rng.uniform(0, 3))) @ S
    return S
for d, q, cases in ((3, q3, (("pure", 1.0), ("rstar", rs))), (2, q2, (("plus", None),))):
    for nm, r in cases:
        rho = q.plus(0) if r in (None, 1.0) else (1-r)*q.I/3 + r*q.plus(0)
        m = 1e9
        for k in range(300):
            S = rnd(q) if k < 150 else sum(w*rnd(q) for w in rng.dirichlet(np.ones(3)))
            T = q.T_of(rho, S); p = q.p_of(S)
            m = min(m, p - (phi3(T, r) if d == 3 else phi2(T)))
        R[f"min_p_minus_phi_d{d}_{nm}"] = m
# szum termiczny, dokładnie (d=3, r=1; d=2)
for d, q in ((3, q3), (2, q2)):
    for nb in (0.01, 0.05, 0.1, 0.5, 1.0):
        v = []; rat = []
        for t in np.linspace(0.01, 8, 400):
            S = q.ad(t, nb); T = q.T_of(q.plus(0), S); p = q.p_of(S)
            v.append(p - (phi3(T, 1.0) if d == 3 else phi2(T))); rat.append(T/p)
        R[f"termiczny_d{d}_nbar{nb}"] = dict(min_p_minus_phi=float(min(v)), max_T_over_p_pure=float(max(rat)))
# przykłady t=0.1 (depol e^{-t}, PD e^{-t}), d=3 r=1 i r*, d=2, d=4 rho_ev i pure (otoczka)
ex = {}
for nm, S in (("depol", q3.dep(np.exp(-0.1))), ("pd", q3.pd(np.exp(-0.1)))):
    for lab, r in (("pure", 1.0), ("rstar", rs)):
        rho = (1-r)*q3.I/3 + r*q3.plus(0); T = q3.T_of(rho, S); p = q3.p_of(S)
        row = dict(T=T, F_exact=F(3, p), F_lin=F(3, T), F_klasa=F(3, phi3(T, r)))
        for n in (1e3, 1e4, 1e5):
            Tl = max(0, T - eps(n, 3, 0.01)); row[f"n{int(n)}"] = dict(T_low=Tl, F_klasa=F(3, phi3(Tl, r)), F_lin=F(3, Tl))
        ex[f"d3_{lab}_{nm}"] = row
S = q2.dep(np.exp(-0.1)); T = q2.T_of(q2.plus(0), S); p = q2.p_of(S)
ex["d2_plus_depol"] = dict(T=T, F_exact=F(2, p), F_lin=F(2, T), F_klasa=F(2, phi2(T)),
                           **{f"n{int(n)}": F(2, phi2(max(0, T-eps(n, 2, .01)))) for n in (1e3, 1e4, 1e5)})
ts = np.concatenate([np.linspace(1e-4, 0.05, 300), np.linspace(0.05, 40, 3000)])
for lab, rho in (("ev", 0.5*(q4.plus(0)+q4.plus(2))), ("pure", q4.plus(0))):
    env = otoczka(krzywa(q4, rho, ts)); S = q4.dep(np.exp(-0.1)); T = q4.T_of(rho, S); p = q4.p_of(S)
    ex[f"d4_{lab}_depol"] = dict(T=T, F_exact=F(4, p), F_lin=F(4, T), F_klasa=F(4, float(env(T))),
                                 **{f"n{int(n)}": F(4, float(env(max(0, T-eps(n, 4, .01))))) for n in (1e3, 1e4, 1e5)})
    v = []
    for nb in (0.05, 0.1, 0.5):
        v.append((nb, min(q4.p_of(q4.ad(t, nb)) - float(env(q4.T_of(rho, q4.ad(t, nb)))) for t in np.linspace(0.02, 6, 150))))
    ex[f"d4_{lab}_termiczny"] = v
R["przyklady"] = ex
json.dump(R, open("dokladne.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=lambda x: round(float(x), 6))[:6000])
