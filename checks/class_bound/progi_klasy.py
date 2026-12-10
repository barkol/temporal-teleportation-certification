"""Wariant B: sprawdzenie dowodu wypukłości phi (d=3) i progi granicy klasy (splątany Choi), liczby do sekcji 4.
Uruchomienie: python progi_klasy.py  (zapisuje progi_klasy.json)."""
import json, numpy as np, sympy as sp
from scipy.optimize import brentq
R = {}
# --- wypukłość phi przy d=3 (próbnik rho_r; stała 2r/9 nie zmienia znaku) ---
e = sp.symbols('eta', positive=True); s2 = sp.sqrt(2)
T = (1+s2)*e + e**2 + (1-s2)*e**3
p = e*(2+3*e+2*e**2+e**3)/8
Tp, pp = sp.diff(T, e), sp.diff(p, e)
N = sp.expand(sp.diff(pp, e)*Tp - pp*sp.diff(Tp, e))        # znak d2p/dT2 = znak N / T'^3
brief4N = (6-6*s2)*e**4 + 8*e**3 + (15*s2+3)*e**2 + 12*s2*e + 3*s2 + 1
R["N_razy_4_minus_brief"] = str(sp.simplify(sp.expand(4*N - brief4N)))
R["Tprim"] = str(sp.expand(Tp))
R["min_4N_na_0_1"] = float(min(sp.lambdify(e, 4*N)(np.linspace(0, 1, 10001))))
R["min_Tprim_na_0_1"] = float(min(sp.lambdify(e, Tp)(np.linspace(0, 1, 10001))))
# --- progi splątania Choi z granicy klasy ---
def T3(eta, r): return 2*r/9*((1+np.sqrt(2))*eta + eta**2 + (1-np.sqrt(2))*eta**3)
def p3(eta): return eta*(2+3*eta+2*eta**2+eta**3)/8
eta3 = brentq(lambda x: p3(x)-0.25, 1e-9, 1)          # p > 1/4 = p dla F = 2/(d+1) przy d=3
R["d3_prog_T_klasa_r1"] = T3(eta3, 1.0)                # próbnik |+0>
R["d3_prog_T_klasa_rstar"] = T3(eta3, 9*(np.sqrt(2)-1)/8)
R["d2_prog_T_klasa"] = (np.sqrt(2)-1)/2                # 4T(1+T)/3 > 1/3
def eps(n, d, delta=0.01): return np.sqrt(2/n*np.log(4*(2**d-2)/delta))
def n_needed(Tval, Tprog, d):                          # najmniejsze n z T - eps(n) > Tprog
    return float(2*np.log(4*(2**d-2)/0.01)/(Tval-Tprog)**2)
T01 = T3(1, 1.0)*np.exp(-0.1)                          # depolaryzacja v=e^{-0.1}: T = v*T_amp(0)
R["d3_r1_T_t01"] = T01
R["d3_r1_n_splatanie_t01"] = n_needed(T01, R["d3_prog_T_klasa_r1"], 3)
R["d3_r1_n_splatanie_t0"] = n_needed(2/3, R["d3_prog_T_klasa_r1"], 3)
# dla porównania: liniowy (30) z rho_r*: prog T > 1/4
Ts = 2*(9*(np.sqrt(2)-1)/8)/3
R["d3_rstar_n_lin_t01"] = n_needed(Ts*np.exp(-0.1), 0.25, 3)
R["d3_rstar_n_lin_t0"] = n_needed(Ts, 0.25, 3)
# graniczny czas splatania z granicy klasy przy depolaryzacji: v*T_amp(0) > prog
R["d3_r1_t_max_depol"] = float(-np.log(R["d3_prog_T_klasa_r1"]/(2/3)))
R["d3_t_max_AD"] = float(-2*np.log(eta3))
json.dump(R, open("progi_klasy.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float))
