"""Wariant B: zapas certyfikatu liniowego (30) przy szumie termicznym: max_t T/p dla rho_{r*} (d=3), rho_ev (d=4), |+> (d=2).
T ze wzoru (tnr_fourier) -- kanał termiczny jest kowariantny fazowo, więc komutuje z Delta; p z F_e. Zapisuje termiczny_zapas.json."""
import json, numpy as np
from klasa import Q
rs = 9*(np.sqrt(2)-1)/8
def T_fourier(q, rho, S):
    Th = q.apply(S, rho - q.I/q.d)
    return 0.5*sum(abs(np.real(q.F[:, b].conj() @ Th @ q.F[:, b])) for b in range(q.d))
R = {}
ts = np.concatenate([np.linspace(1e-3, 1, 200), np.linspace(1, 60, 1200)])
for lab, d, mk in (("d3_rstar", 3, lambda q: (1-rs)*q.I/3 + rs*q.plus(0)), ("d4_ev", 4, lambda q: 0.5*(q.plus(0)+q.plus(2))),
                   ("d2_plus", 2, lambda q: q.plus(0))):
    q = Q(d); rho = mk(q); out = {}
    for nb in (0.0, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0):
        best = 0
        for t in ts:
            S = q.ad(t, nb); T = T_fourier(q, rho, S); p = q.p_of(S)
            if T > 1e-9 and p > 1e-9: best = max(best, T/p)
        out[str(nb)] = best
    R[lab] = out
# kontrola: wzór Fouriera vs LP w kilku punktach termicznych
q = Q(3); rho = (1-rs)*q.I/3 + rs*q.plus(0)
R["max_dev_fourier_vs_LP"] = max(abs(T_fourier(q, rho, q.ad(t, nb)) - q.T_of(rho, q.ad(t, nb))) for t in (0.1, 1, 5) for nb in (0.05, 0.5))
json.dump(R, open("termiczny_zapas.json", "w"), indent=1)
print(json.dumps(R, indent=1))
