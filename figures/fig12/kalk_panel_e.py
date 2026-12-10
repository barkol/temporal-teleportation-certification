#!/usr/bin/env python3
"""Panel (e) Rys. 1 TER: mapa certyfikacji F_DI wzgledem T=TNR dla d=2. Zbiera punkty z kalk_fig1.npz (wszystkie liczby z definicji
kanalow i programu liniowego, nic nie wpisane recznie) i sprawdza, po ktorej stronie prostej F_DI = 1/d + (d-1)T/d (eq:ditit_bound) leza.
Wejscie: figures/data/kalk_fig1.npz. Wyjscie: figures/data/kalk_panel_e.npz + kalk_panel_e_kontrola.json (licz-jesli-brak; FORCE=1)."""
from __future__ import annotations
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); DD = os.path.join(HERE, "figures", "data"); OUT = os.path.join(DD, "kalk_panel_e.npz")
if os.path.exists(OUT) and not os.environ.get("FORCE"):
    print("cache:", OUT); raise SystemExit
D = np.load(os.path.join(DD, "kalk_fig1.npz"), allow_pickle=True); d = 2
bnd = lambda T: 1 / d + (d - 1) / d * T
hT, hF = D["hopf_tnr"], D["hopf_F"]                       # wiersze: id, X, Y, Z, 4 x Haar
assert np.allclose(hT, hT[0], atol=1e-9)
pts = [  # (klucz, panel zrodlowy, T, F_DI)
    ("ad", "b", float(D["tnr_a"]), float(D["F_DI_a"])),
    ("pd_pure", "c", float(D["tnr_b"]), float(D["F_DI_b"])),
    ("pd_mixed", "c", float(D["tnr_c"]), float(D["F_DI_b"])),
    ("U_id", "d", float(hT[0]), float(hF[0])),
    ("U_pauli", "d", float(np.mean(hT[1:4])), float(np.mean(hF[1:4])))]
assert np.allclose(hF[1:4], hF[1]) and np.allclose(hT[1:4], hT[1])
rows = [dict(key=k, panel=pn, T=T, F_DI=F, bound=bnd(T), honest=bool(F >= bnd(T) - 1e-12)) for k, pn, T, F in pts]
seg = np.array([float(hT[0]), 1 / 3, 1.0])                 # SU(2): T stale, F_DI = (|tr U|^2+2)/6 w [1/3, 1]
assert abs(hF.min() - 1 / 3) < 1e-2 and np.all(hF >= 1 / 3 - 1e-12) and np.all(hF <= 1 + 1e-12)
chk = dict(rows=rows, su2_segment=seg.tolist(), no_resource=1 / d, T_max_honest=(d - 1) / d)
for r in rows: print(r)
exp = {"ad": True, "pd_pure": False, "pd_mixed": True, "U_id": True, "U_pauli": False}
assert all(r["honest"] == exp[r["key"]] for r in rows), "nieoczekiwana strona prostej"
np.savez(OUT, keys=np.array([r["key"] for r in rows]), panels=np.array([r["panel"] for r in rows]), T=np.array([r["T"] for r in rows]),
         F=np.array([r["F_DI"] for r in rows]), honest=np.array([r["honest"] for r in rows]), seg=seg, d=d)
json.dump(chk, open(os.path.join(DD, "kalk_panel_e_kontrola.json"), "w"), indent=1)
print("zapisano", OUT)
