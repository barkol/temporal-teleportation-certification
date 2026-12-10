#!/usr/bin/env python3
"""Rys. 2(a) TER: kanaly unitarne kubitu U = exp(-i theta n.sigma/2), theta in [0, pi].
Liczy z definicji (nic nie wpisane recznie):
  * F_e = |<Phi+| (1 x U) |Phi+>|^2 ze stanu Choi J(U) = (1 x U)|Phi+>  (== |tr U|^2/4),
    srednia wiernosc teleportacji/przeslania F = (2 F_e + 1)/3 (d = 2)   (== (|tr U|^2+2)/6 == (2cos^2(theta/2)+1)/3),
    kontrola Monte Carlo: srednia po Haarze |<psi|U|psi>|^2;
  * TNR z programu liniowego (eq:TNR, 16 strategii deterministycznych; te same funkcje co kalk_fig1.py),
    czysta sonda, schemat dopasowany do wyjscia (Bob obraca ustawienie razem z U), dla siatki theta x osie n;
  * certyfikat F_cert = 1/2 + T/2, prog theta_c: cos^2(theta_c/2) = 5/8.
Ponadto T = TNR_fix dla U = exp(-i theta sigma_z/2) w schemacie stalym ({Z,F} po obu stronach, sonda |0>); T_cert = ten T.
Wyjscie: figures/data/kalk_panel_unitarny.npz + kalk_panel_unitarny_kontrola.json (licz-jesli-brak; FORCE=1 przelicza)."""
from __future__ import annotations
import os, json, itertools
import numpy as np
from scipy.optimize import linprog
from scipy.linalg import expm
HERE = os.path.dirname(os.path.abspath(__file__)); DD = os.path.join(HERE, "figures", "data"); OUT = os.path.join(DD, "kalk_panel_unitarny.npz")
os.makedirs(DD, exist_ok=True)
if os.path.exists(OUT) and not os.environ.get("FORCE"):
    print("cache:", OUT); raise SystemExit
d = 2
SX = np.array([[0, 1], [1, 0]], complex); SY = np.array([[0, -1j], [1j, 0]]); SZ = np.diag([1, -1]).astype(complex); PAULI = [SX, SY, SZ]
PHI = np.array([1, 0, 0, 1], complex) / np.sqrt(2)
nrm = lambda v: np.asarray(v, float) / np.linalg.norm(v)
U_of = lambda th, n: expm(-1j * th / 2 * sum(c * s for c, s in zip(n, PAULI)))

# ---------- LP dla TNR: kopia 1:1 funkcji z kalk_fig1.py (behavior, tnr, perp, scheme) ----------
STRAT = list(itertools.product([0, 1], repeat=2))
def behavior(r, T, c, nA, nB):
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
    z = nrm(r); f = perp(z, f_hint); th = T @ r; b0 = nrm(th); b1 = perp(b0, g_hint)
    return np.array([z, f]), np.array([b0, b1]), th
def bloch_T(U):
    return np.array([[0.5 * np.trace(PAULI[i] @ U @ PAULI[j] @ U.conj().T).real for j in range(3)] for i in range(3)])

# ---------- wiernosc: z Choi, ze sladu, ze wzoru zamknietego, Monte Carlo ----------
theta = np.linspace(0, np.pi, 721)
rng = np.random.default_rng(24112026)
N_AX = [np.array([1., 0, 0]), np.array([0, 1., 0]), np.array([0, 0, 1.])] + [nrm(rng.normal(size=3)) for _ in range(3)]
F_choi = np.zeros((len(N_AX), theta.size)); F_tr = np.zeros_like(F_choi)
for i, n in enumerate(N_AX):
    for k, th in enumerate(theta):
        U = U_of(th, n); J = np.kron(np.eye(2), U) @ PHI
        Fe = abs(PHI.conj() @ J) ** 2; F_choi[i, k] = (d * Fe + 1) / (d + 1)
        F_tr[i, k] = (abs(np.trace(U)) ** 2 + 2) / 6
F_closed = (2 * np.cos(theta / 2) ** 2 + 1) / 3
err_choi_closed = float(np.max(np.abs(F_choi - F_closed[None]))); err_tr_closed = float(np.max(np.abs(F_tr - F_closed[None])))
# Monte Carlo po Haarze (stany czyste) dla kilku theta
psi = rng.normal(size=(200000, 2)) + 1j * rng.normal(size=(200000, 2)); psi /= np.linalg.norm(psi, axis=1)[:, None]
th_mc = np.array([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]); F_mc = []
for th in th_mc:
    U = U_of(th, N_AX[3]); F_mc.append(float(np.mean(np.abs(np.einsum("ij,ij->i", psi.conj(), psi @ U.T)) ** 2)))
F_mc = np.array(F_mc); err_mc = float(np.max(np.abs(F_mc - (2 * np.cos(th_mc / 2) ** 2 + 1) / 3)))

# ---------- TNR (LP): czysta sonda, schemat dopasowany do wyjscia ----------
th_lp = np.array([0, np.pi / 6, np.pi / 3, np.pi / 2, 1.318116071652818, 2 * np.pi / 3, 5 * np.pi / 6, np.pi])
probes = [np.array([0, 0, 1.]), np.array([1., 0, 0]), nrm(rng.normal(size=3))]
TNR = np.zeros((th_lp.size, len(N_AX), len(probes))); HALF = np.zeros_like(TNR)
for a, th in enumerate(th_lp):
    for i, n in enumerate(N_AX):
        Tu = bloch_T(U_of(th, n))
        for j, r0 in enumerate(probes):
            fh = (1, 0, 0) if abs(r0[0]) < 0.9 else (0, 0, 1)
            nA, nB, th_v = scheme(r0, Tu, np.zeros(3), fh, fh)
            TNR[a, i, j] = tnr(behavior(r0, Tu, np.zeros(3), nA, nB)); HALF[a, i, j] = np.linalg.norm(th_v) / 2
# kontrola wrazliwosci: ten sam U, ale Bob NIE obraca ustawienia (schemat ustalony dla U = 1) -> TNR spada
fixed_nB = scheme(probes[0], np.eye(3), np.zeros(3), (1, 0, 0), (1, 0, 0))[1]
TNR_fixed = np.array([tnr(behavior(probes[0], bloch_T(U_of(th, N_AX[0])), np.zeros(3),
                                   scheme(probes[0], np.eye(3), np.zeros(3), (1, 0, 0), (1, 0, 0))[0], fixed_nB)) for th in th_lp])
T_cert = float(np.max(TNR)); assert np.allclose(TNR, 0.5, atol=1e-8) and np.allclose(HALF, 0.5, atol=1e-12)
# SCHEMAT STALY dla obrotow wokol z (tak jest teraz przedstawiony Rys. 2(a)): sonda |0>, Alicja i Bob mierza {Z, F}
# (F = baza Fouriera = baza X dla d = 2), Bob NIE obraca ustawienia razem z U; T = TNR_fix z tego samego LP
theta_fix = np.linspace(0, np.pi, 25); ZF = np.array([[0, 0, 1.], [1., 0, 0]])
TNR_fix_z = np.array([tnr(behavior(np.array([0, 0, 1.]), bloch_T(U_of(th, np.array([0, 0, 1.]))), np.zeros(3), ZF, ZF)) for th in theta_fix])
assert np.allclose(TNR_fix_z, 0.5, atol=1e-8), TNR_fix_z
T_cert = float(np.max(TNR_fix_z))
F_cert = 1 / d + (d - 1) / d * 0.5                      # eq:ditit_bound przy T = 1/2 -> 3/4
theta_c = 2 * np.arccos(np.sqrt(5 / 8))                 # (2c+1)/3 = 3/4 -> c = cos^2(theta_c/2) = 5/8
assert abs((2 * np.cos(theta_c / 2) ** 2 + 1) / 3 - F_cert) < 1e-14
F_mp, F_floor = 2 / 3, 1 / d                            # measure-and-prepare 2/(d+1), brak zasobu 1/d
chk = dict(err_F_choi_vs_closed=err_choi_closed, err_F_trace_vs_closed=err_tr_closed, F_MC_theta=th_mc.tolist(), F_MC=F_mc.tolist(),
           err_F_MC=err_mc, TNR_theta=th_lp.tolist(), TNR_min=float(TNR.min()), TNR_max=float(TNR.max()), half_norm_min=float(HALF.min()),
           half_norm_max=float(HALF.max()), n_axes=[v.tolist() for v in N_AX], probes=[v.tolist() for v in probes],
           TNR_fixed_scheme_n_x_probe_z=TNR_fixed.tolist(), F_cert=F_cert, theta_c_rad=float(theta_c), theta_c_deg=float(np.degrees(theta_c)),
           theta_c_over_pi=float(theta_c / np.pi), TNR_fix_z_theta=theta_fix.tolist(), TNR_fix_z_min=float(TNR_fix_z.min()), TNR_fix_z_max=float(TNR_fix_z.max()), F_at_0=float(F_closed[0]), F_at_pi=float(F_closed[-1]), F_mp=F_mp, F_floor=F_floor)
print(json.dumps(chk, indent=1))
np.savez(OUT, theta=theta, F=F_closed, F_choi=F_choi, theta_lp=th_lp, TNR=TNR, T_cert=T_cert, theta_fix=theta_fix, TNR_fix_z=TNR_fix_z, F_cert=F_cert, theta_c=theta_c,
         F_mp=F_mp, F_floor=F_floor, d=d, raport=json.dumps(chk))
json.dump(chk, open(os.path.join(DD, "kalk_panel_unitarny_kontrola.json"), "w"), indent=1)
print("zapisano", OUT)
