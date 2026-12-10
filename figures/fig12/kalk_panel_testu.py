#!/usr/bin/env python3
"""Panel (a) Rys. 1 TER: schemat testu dwuczasowego. Geometria ikon Blocha (plaszczyzna radialna sondy) dla przykladu
amplitude damping z panelu (b) + kontrole z definicji pracy: D_Z(rho_A)=rho_A, D_F(rho_A)=1/d (baza Fouriera wzgledem bazy
wlasnej), V_NSIT = ||E(D_F rho)-E(rho)||_1 = ||Theta||_1, Theta = E(rho_A-1/d).
Wejscie: figures/data/kalk_fig1.npz. Wyjscie: figures/data/kalk_panel_testu.npz (licz-jesli-brak; FORCE=1 przelicza)."""
from __future__ import annotations
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DD = os.path.join(HERE, "figures", "data")
OUT = os.path.join(DD, "kalk_panel_testu.npz")
if os.path.exists(OUT) and not os.environ.get("FORCE"):
    print("cache:", OUT); raise SystemExit
D = np.load(os.path.join(DD, "kalk_fig1.npz"), allow_pickle=True)
r, T, c, eta = D["r_a"], D["T_a"], D["c_a"], float(D["eta"])
d = 2
I2 = np.eye(2); X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Zp = np.diag([1., -1.]).astype(complex)
rho = lambda v: 0.5 * (I2 + v[0] * X + v[1] * Y + v[2] * Zp)
vec = lambda m: np.real([np.trace(m @ P) for P in (X, Y, Zp)])
E = lambda m: 0.5 * (np.real(np.trace(m)) * I2 + sum(w * P for w, P in zip(T @ vec(m) + c * np.real(np.trace(m)), (X, Y, Zp))))   # kanal liniowy na operatorach
rhoA = rho(r); lam, V = np.linalg.eigh(rhoA)                        # baza Z = baza wlasna rho_A
om = np.exp(2j * np.pi / d); F = np.array([[om ** (a * j) for j in range(d)] for a in range(d)]).T / np.sqrt(d)
Fv = V @ F                                                           # |+_a> = d^{-1/2} sum_j om^{aj} |j>
deph = lambda m, B: sum(np.outer(B[:, k], B[:, k].conj()) @ m @ np.outer(B[:, k], B[:, k].conj()) for k in range(d))
DZ, DF = deph(rhoA, V), deph(rhoA, Fv)
pF = np.real([Fv[:, k].conj() @ rhoA @ Fv[:, k] for k in range(d)])
tn = lambda m: np.abs(np.linalg.eigvalsh(m)).sum()
Theta = E(rhoA) - E(I2 / d)
V_nsit = max(tn(E(DZ) - E(rhoA)), tn(E(DF) - E(rhoA)))
chk = {"DZ_eq_rho": float(np.abs(DZ - rhoA).max()), "DF_eq_id_over_d": float(np.abs(DF - I2 / d).max()), "pF": pF.tolist(),
       "V_nsit": V_nsit, "norm_Theta": tn(Theta), "half_Theta": tn(Theta) / 2, "half_a_npz": float(D["half_a"]),
       "Theta_lin_eq": float(np.abs(Theta - (E(rhoA - I2 / d))).max())}
assert chk["DZ_eq_rho"] < 1e-12 and chk["DF_eq_id_over_d"] < 1e-12 and np.allclose(pF, 1 / d)
assert chk["Theta_lin_eq"] < 1e-12 and abs(V_nsit - tn(Theta)) < 1e-12 and abs(chk["half_Theta"] - chk["half_a_npz"]) < 1e-9
# plaszczyzna radialna: u wzdluz (r_x, r_y) (sonda na osi z: u = x), v wzdluz z (kanal AD jest osiowo symetryczny, wiec plaszczyzna jest niezmiennicza)
eu = np.array([r[0], r[1], 0.0]); eu = eu / np.linalg.norm(eu) if np.linalg.norm(eu) > 1e-12 else np.array([1.0, 0, 0]); p2 = lambda v3: np.array([v3 @ eu, v3[2]])
rA2, c2, Er2, th2 = p2(r), p2(c), p2(T @ r + c), p2(T @ r)
assert abs(np.linalg.norm(th2) - np.linalg.norm(T @ r)) < 1e-12
np.savez(OUT, rA2=rA2, c2=c2, Er2=Er2, th2=th2, ell=np.array([eta, eta ** 2]), V_nsit=V_nsit, half_theta=chk["half_Theta"])
json.dump(chk, open(os.path.join(DD, "kalk_panel_testu_kontrola.json"), "w"), indent=1)
print(json.dumps(chk)); print("rA2", rA2, "c2", c2, "Er2", Er2, "th2", th2)
