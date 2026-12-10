#!/usr/bin/env python3
"""Rys. 1 TER (3D): geometria Blocha dla d=2 z definicji kanalow pracy + kontrola TNR programem liniowym.
Kanaly (sekcja ditit pracy): depol e*id+(1-e)tr(.)1/d; phase damping mnozy elementy pozadiagonalne przez e (= e*id+(1-e)Delta);
amplitude damping: L=|0><1|, kappa=1, czas t (d=2: x,y -> eta, z -> eta^2 z + 1-eta^2, eta=e^{-t/2}; z=+1 to |0>).
Wyjscie: figures/data/kalk_fig1.npz (licz-jesli-brak; FORCE=1 przelicza)."""
from __future__ import annotations
import os, itertools, json
import numpy as np
from scipy.optimize import linprog
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "figures", "data", "kalk_fig1.npz")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
if os.path.exists(OUT) and not os.environ.get("FORCE"):
    print("cache:", OUT); raise SystemExit
nrm = lambda v: np.asarray(v, float) / np.linalg.norm(v)

def ch_ad(t):
    eta = np.exp(-t / 2); return np.diag([eta, eta, eta ** 2]), np.array([0, 0, 1 - eta ** 2])
def ch_pd(e):
    return np.diag([e, e, 1.0]), np.zeros(3)
def ch_dep(e):
    return e * np.eye(3), np.zeros(3)

# ---------- TNR (rownanie eq:TNR) jako LP: min sum w - 1, sum_l w_l D_l >= P, w >= 0 ----------
STRAT = list(itertools.product([0, 1], repeat=2))          # deterministyczne odpowiedzi (a dla x=0, a dla x=1)
def behavior(r, T, c, nA, nB):
    """P[a,b,x,y] = p(a|x) tr[M_b|y E(Pi_a|x)] dla kubitu; nA, nB: osie Blocha ustawien (2 x 3)."""
    s = (1, -1); P = np.zeros((2, 2, 2, 2))
    for x, a, y, b in itertools.product(range(2), range(2), range(2), range(2)):
        pa = (1 + s[a] * nA[x] @ r) / 2; out = T @ (s[a] * nA[x]) + c
        P[a, b, x, y] = pa * (1 + s[b] * nB[y] @ out) / 2
    return P
def tnr(P):
    cols = []
    for sa, sb in itertools.product(STRAT, STRAT):
        D = np.zeros((2, 2, 2, 2))
        for x, y in itertools.product(range(2), range(2)): D[sa[x], sb[y], x, y] = 1
        cols.append(D.ravel())
    A = np.array(cols).T
    res = linprog(np.ones(A.shape[1]), A_ub=-A, b_ub=-P.ravel(), bounds=(0, None), method="highs")
    assert res.status == 0; return res.fun - 1
def perp(n, hint):
    v = np.asarray(hint, float) - (np.asarray(hint, float) @ n) * n; return nrm(v)
def scheme(r, T, c, f_hint=(0, 1, 0), g_hint=(0, 1, 0)):
    """schemat dopasowany do wyjscia: Alicja Z = os r, F prostopadla; Bob: os Theta i prostopadla."""
    z = nrm(r); f = perp(z, f_hint); th = T @ r; b0 = nrm(th); b1 = perp(b0, g_hint)
    return np.array([z, f]), np.array([b0, b1]), th

rep = {}
# ---------- (a) amplitude damping, sonda mieszana w bazie zaniku (rezim certyfikatu) ----------
# Sonda wzdluz osi zaniku z, |r|=0.75, r_z<0 (w strone stanu wzbudzonego |1>): Theta = eta^2 r_z z wskazuje w dol, wiec nie nakrywa
# wektorow E(1/d)=c i E(rho_A) (oba w gore). Dla r_z>0 TNR i 1/2||Theta||_1 sa te same, ale Theta lezy na tych wektorach.
tA = 0.7; T_a, c_a = ch_ad(tA); eta = np.exp(-tA / 2); d = 2
r_a = np.array([0.0, 0.0, -0.75])
nA_a, nB_a, th_a = scheme(r_a, T_a, c_a, f_hint=(1, 0, 0), g_hint=(1, 0, 0))
half_a = np.linalg.norm(th_a) / 2
# Theta = E(rho_A - 1/d): wektor Blocha = czesc liniowa T r (przesuniecie c sie skraca); kontrola wprost z macierzy 2x2
_s = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1., -1])]
_E = lambda v: 0.5 * (np.eye(2) + sum(x * m for x, m in zip(T_a @ v + c_a, _s)))
_Th = _E(r_a) - _E(np.zeros(3)); assert abs(np.abs(np.linalg.eigvalsh(_Th)).sum() / 2 - half_a) < 1e-12 and abs(np.trace(_Th)) < 1e-12                  # 1/2 ||Theta||_1 kubitu = |T r|/2
M_a = eta / 2                                      # max_psi |T n|/2 = najwieksza wartosc osobliwa T / 2
tnr_a = min(tnr(behavior(r_a, T_a, c_a, nA_a, nB_a)), 9)
tnr_a_rhoA = tnr(behavior(r_a, T_a, c_a, nA_a, nA_a))           # schemat rho_A-dopasowany (Bob w Z,F sondy) = ten sam, bo Theta || z
tnr_a_flip = tnr(behavior(-r_a, T_a, c_a, *scheme(-r_a, T_a, c_a, (1, 0, 0), (1, 0, 0))[:2]))   # znak przeciwny (kontrola)
tnr_a_zero = tnr(behavior(np.zeros(3), T_a, c_a, nA_a, nB_a))   # TNR(1/d)=0: para zawiera baze zaniku
# wiernosc splatania z operatorow Krausa (d=2: K0=diag(1,eta), K1=sqrt(1-eta^2)|0><1|), p = (d^2 F_e - 1)/(d^2 - 1)
K = [np.diag([1.0, eta]), np.sqrt(1 - eta ** 2) * np.array([[0, 1.0], [0, 0]])]
assert np.allclose(sum(k.conj().T @ k for k in K), np.eye(2))
for v in (np.array([0.3, -0.2, 0.5]), np.array([0, 0, -1.0])):      # Kraus == mapa Blocha
    rr = 0.5 * (np.eye(2) + sum(x * m for x, m in zip(v, _s))); assert np.allclose(sum(k @ rr @ k.conj().T for k in K), _E(v))
Fe_a = sum(abs(np.trace(k)) ** 2 for k in K) / d ** 2            # = (1+eta)^2/4
p_a = (d * d * Fe_a - 1) / (d * d - 1)                           # = (2 eta + eta^2)/3
assert abs(p_a - ((1 + eta) ** 2 - 1) / 3) < 1e-12
p_a_d3formula = ((1 + eta + eta ** 2) ** 2 - 1) / 8               # wzor pracy dla kaskady d=3 -- NIE dotyczy kubitu (tylko do raportu)
F_DI_a = 1 / d + (d - 1) / d * p_a                               # eq:ditit_exact
_n = np.random.default_rng(2).normal(size=(200000, 3)); _n /= np.linalg.norm(_n, axis=1)[:, None]
F_mc_a = np.mean((1 + np.einsum("ij,ij->i", _n, _n @ T_a.T + c_a)) / 2)   # srednia Haara wiernosci <psi|E(psi)|psi>
bound_a = 1 / d + (d - 1) / d * tnr_a                            # eq:ditit_bound
lam_min_a = (1 - np.linalg.norm(r_a)) / 2; lam_crit_a = 1 / d - p_a / (d - 1)   # eq:mixcrit
# kontrole: rownosc dla czystych sond (eq:cap_attained) i M jako maksimum
tnr_a_pure = tnr(behavior(nrm(r_a), T_a, c_a, nA_a, nB_a)); half_a_pure = np.linalg.norm(T_a @ nrm(r_a)) / 2
tnr_a_eq = tnr(behavior(np.array([1., 0, 0]), T_a, c_a, *scheme(np.array([1., 0, 0]), T_a, c_a, (0, 0, 1), (0, 0, 1))[:2]))
rep["a"] = dict(t=tA, eta=eta, r=r_a.tolist(), Theta=th_a.tolist(), half_norm=half_a, TNR_LP=tnr_a, TNR_LP_rhoA_adapted=tnr_a_rhoA,
                TNR_LP_opposite_sign=tnr_a_flip, TNR_maximally_mixed=tnr_a_zero, M=M_a, F_e=Fe_a, p=p_a, p_d3_formula_not_applicable=p_a_d3formula,
                F_DI=F_DI_a, F_DI_MC=F_mc_a, bound_from_T=bound_a, honest=bool(tnr_a <= p_a + 1e-12), lam_min=lam_min_a, lam_crit=lam_crit_a,
                mixcrit_ok=bool(lam_min_a >= lam_crit_a), pure_check=dict(TNR=tnr_a_pure, half=half_a_pure), equatorial_pure_TNR=tnr_a_eq)
# siatka kuli -> elipsoida (dla nakladki/sprawdzen)
# ---------- (b) phase damping, sonda chroniona |0> ----------
e_b = 0.10; T_b, c_b = ch_pd(e_b)
p_b = (1 + d * e_b) / (d + 1)                       # p_phase = (1+de)/(d+1)
F_DI_b = 1 / d + (d - 1) / d * p_b                  # eq:ditit_exact
r_b = np.array([0, 0, 1.0])
nA_b, nB_b, th_b = scheme(r_b, T_b, c_b, (1, 0, 0), (1, 0, 0))
tnr_b = tnr(behavior(r_b, T_b, c_b, nA_b, nB_b)); half_b = np.linalg.norm(th_b) / 2
bound_b = 1 / d + (d - 1) / d * tnr_b               # eq:ditit_bound (falszywe, bo T>p)
F_eq_b = (1 + e_b) / 2                              # wiernosc stanow rownikowych = F_e
Fe_b = (1 + e_b) / 2                                # F_e qubitu PD: (1+e)/2
assert abs(F_DI_b - (d * Fe_b + 1) / (d + 1)) < 1e-12
# Monte Carlo: srednia po Haarze wiernosci przeslania przez kanal (twirl nie zmienia F_e)
rng = np.random.default_rng(1); n = rng.normal(size=(200000, 3)); n /= np.linalg.norm(n, axis=1)[:, None]
F_mc = np.mean((1 + np.einsum("ij,ij->i", n, n @ T_b.T)) / 2)
ring_phi = np.linspace(0, 2 * np.pi, 8, endpoint=False) + np.pi / 8
ring_in = np.stack([np.cos(ring_phi), np.sin(ring_phi), 0 * ring_phi], 1)
ring_out = ring_in @ T_b.T + c_b
ring_F = (1 + np.einsum("ij,ij->i", ring_in, ring_out)) / 2
e_onset = (d * d - d - 1) / d ** 2                  # nadcertyfikacja dla e < (d^2-d-1)/d^2 = 1/4 przy d=2
rep["b"] = dict(e=e_b, p=p_b, F_DI=F_DI_b, F_DI_MC=F_mc, TNR_LP=tnr_b, half_norm=half_b, bound_from_T=bound_b, F_equatorial=F_eq_b,
                ring_F=ring_F.tolist(), e_onset=e_onset, overcert=bool(tnr_b > p_b))
# ---------- (c) ten sam kanal, sonda dostatecznie mieszana ----------
r_c_len = 0.6; r_c = np.array([0, 0, r_c_len])
lam_min = (1 - r_c_len) / 2; lam_crit = 1 / d - p_b / (d - 1)          # eq:mixcrit
nA_c, nB_c, th_c = scheme(r_c, T_b, c_b, (1, 0, 0), (1, 0, 0))
tnr_c = tnr(behavior(r_c, T_b, c_b, nA_c, nB_c)); half_c = np.linalg.norm(th_c) / 2
cap_c = (1 - d * lam_min) * 0.5                                        # eq:mixcap, M=(d-1)/d
bound_c = 1 / d + (d - 1) / d * tnr_c
rep["c"] = dict(r=r_c_len, lam_min=lam_min, lam_crit=lam_crit, TNR_LP=tnr_c, half_norm=half_c, mixcap=cap_c, bound_from_T=bound_c,
                F_DI=F_DI_b, honest=bool(tnr_c <= p_b + 1e-12))
for k in "abc": print(k, json.dumps(rep[k], default=float))
np.savez(OUT, tA=tA, eta=eta, T_a=T_a, c_a=c_a, r_a=r_a, nA_a=nA_a, nB_a=nB_a, th_a=th_a, half_a=half_a, tnr_a=tnr_a, M_a=M_a, p_a=p_a, F_DI_a=F_DI_a, bound_a=bound_a, lam_min_a=lam_min_a, lam_crit_a=lam_crit_a,
         e_b=e_b, T_b=T_b, c_b=c_b, r_b=r_b, nA_b=nA_b, nB_b=nB_b, th_b=th_b, half_b=half_b, tnr_b=tnr_b, p_b=p_b, F_DI_b=F_DI_b,
         bound_b=bound_b, F_eq_b=F_eq_b, ring_in=ring_in, ring_out=ring_out, ring_F=ring_F, ring_phi=ring_phi,
         r_c=r_c, th_c=th_c, half_c=half_c, tnr_c=tnr_c, lam_min=lam_min, lam_crit=lam_crit, bound_c=bound_c,
         raport=json.dumps(rep, default=float))
json.dump(rep, open(os.path.join(HERE, "figures", "data", "kalk_fig1_kontrola.json"), "w"), indent=1, default=float)
print("zapisano", OUT)

# ---------- (c) Hopf: kanaly unitarne kubitu = jedno wlokno S^3 drugiego odwzorowania Hopfa S^7 -> S^4 ----------
def hopf2(psi):
    """psi=(a00,a01,a10,a11); q1=a00+a01 j, q2=a10+a11 j -> (2 q1 conj(q2), |q1|^2-|q2|^2) w R^5 (jak hopf_sprawdzenie.py)"""
    a, b, c_, d_ = psi
    mul = lambda p, q: (p[0] * q[0] - p[1] * np.conj(q[1]), p[0] * q[1] + p[1] * np.conj(q[0]))
    z, w = mul((a, b), (np.conj(c_), -d_))
    return np.real(np.array([2 * z.real, 2 * z.imag, 2 * w.real, 2 * w.imag, abs(a) ** 2 + abs(b) ** 2 - abs(c_) ** 2 - abs(d_) ** 2]))
PHI = np.array([1, 0, 0, 1]) / np.sqrt(2); I2 = np.eye(2)
SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.diag([1, -1]).astype(complex)
su2 = lambda U: U / np.sqrt(complex(np.linalg.det(U)))
def haar():
    X = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); Q, R = np.linalg.qr(X); return Q @ np.diag(np.diag(R) / abs(np.diag(R)))
base = hopf2(PHI)
dev = max(np.linalg.norm(hopf2(np.kron(I2, su2(haar())) @ PHI) - base) for _ in range(5000))
prod_pt = hopf2(np.array([1, 0, 0, 0.]))
F_U = lambda U: (abs(np.trace(U)) ** 2 + 2) / 6
# TNR w schemacie dopasowanym do wyjscia dla czystej sondy |0>: stale wzdluz wlokna (= M = 1/2)
def bloch_T(U):
    P = [SX, SY, SZ]; return np.array([[0.5 * np.trace(P[i] @ U @ P[j] @ U.conj().T).real for j in range(3)] for i in range(3)])
hopf_rows = []
for nm, U in [("id", I2), ("X", SX), ("Y", SY), ("Z", SZ)] + [("haar%d" % k, haar()) for k in range(4)]:
    Tu = bloch_T(U); r0 = np.array([0, 0, 1.0]); nA_, nB_, th_ = scheme(r0, Tu, np.zeros(3), (1, 0, 0), (1, 0, 0))
    hopf_rows.append(dict(U=nm, F=F_U(U), TNR=tnr(behavior(r0, Tu, np.zeros(3), nA_, nB_)), half=np.linalg.norm(th_) / 2,
                          base=np.round(hopf2(np.kron(I2, su2(U)) @ PHI), 12).tolist()))
# geometria: rzut stereograficzny S^3 (V = cos th 1 + i sin th n.sigma) z -1: x = tan(th/2) n; F = (2 cos^2 th + 1)/3
lev_theta = np.array([np.pi / 4, np.pi / 2]); lev_R = np.tan(lev_theta / 2); lev_F = (2 * np.cos(lev_theta) ** 2 + 1) / 3
# okregi Hopfa S^3 -> S^2 (q0 * e^{k t}) dla q0 = cos a + sin a (cos b i + sin b j), a = pi/3: tory Villarceau
def hopf_circle(al, be, n=240):
    t = np.linspace(0, 2 * np.pi, n); q0 = np.array([np.cos(al), np.sin(al) * np.cos(be), np.sin(al) * np.sin(be), 0.0])
    w0, x0, y0, z0 = q0; ct, st = np.cos(t), np.sin(t)          # q0*(cos t + k sin t)
    w = w0 * ct - z0 * st; x = x0 * ct + y0 * st; y = y0 * ct - x0 * st; z = z0 * ct + w0 * st
    P = np.stack([x, y, z], 1) / (1 + w)[:, None]; Fv = (2 * w ** 2 + 1) / 3   # w = cos(theta) = tr V / 2
    return P, Fv
circ = [hopf_circle(0.4 * np.pi, b) for b in (0.25 * np.pi, 1.25 * np.pi)]
hopf_rep = dict(base_point=base.tolist(), max_dev_5000_haar=dev, product_00=prod_pt.tolist(), rows=hopf_rows, lev_R=lev_R.tolist(), lev_F=lev_F.tolist())
print("hopf", json.dumps(hopf_rep, default=float))
rep["hopf"] = hopf_rep
d0 = dict(np.load(OUT, allow_pickle=True)); d0.update(dict(hopf_base=base, hopf_dev=dev, hopf_prod=prod_pt, lev_R=lev_R, lev_F=lev_F, lev_theta=lev_theta,
    circ_P=np.array([c[0] for c in circ]), circ_F=np.array([c[1] for c in circ]), hopf_tnr=np.array([r["TNR"] for r in hopf_rows]),
    hopf_F=np.array([r["F"] for r in hopf_rows]), raport=json.dumps(rep, default=float)))
np.savez(OUT, **d0)
json.dump(rep, open(os.path.join(HERE, "figures", "data", "kalk_fig1_kontrola.json"), "w"), indent=1, default=float)
