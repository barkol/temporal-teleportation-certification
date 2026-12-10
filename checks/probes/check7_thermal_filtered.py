"""Check 7: thermal AD, ratio T/p restricted to times with T, p > 1e-9 (below that double precision is noise; LP gives T=0)."""
import sys, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from check6_thermal_detail import curve, q3, qe
for lab, d, q in (("rho_r* d=3", 3, q3), ("rho_e d=4", 4, qe)):
    res = []
    for nbar in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0):
        c, *_ = curve(d, q, nbar); m = (c[:, 1] > 1e-9) & (c[:, 2] > 1e-9); R = c[m, 1]/c[m, 2]
        res.append(f"nbar={nbar}: {R.max():.3f}")
    print(lab, "| max T/p:", "; ".join(res))
