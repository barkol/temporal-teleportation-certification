"""Rys. 4 (fig_fdi_main): trajektoria uczciwego probnika rho_{r*} = (1-r*) 1/3 + r* |+0><+0|, r* = 9(sqrt2-1)/8, d = 3,
schemat staly (obie strony Z i F = lib.qutrit_mubs(2); F to baza wlasna rho_r, Z jej MUB), kanaly lib.CHANNELS (kappa = 1).
compute -> figures/data/fig_fdi_main_rstar.npz (licz-jesli-brak; FORCE=1 przelicza); rysowanie (fig_fdi_main.py) tylko wczytuje.
  * F = 1/3 + 2p/3 ze wzorow zamknietych; kontrola: p = (d^2 F_e - 1)/(d^2 - 1), F_e = <Phi+|Choi|Phi+> (lib.make_choi, jak compute() Rys. 4);
  * T ze wzorow zamknietych (depol/defaz. 2vr/3, AD (2r/9)[(1+s2)eta + eta^2 + (1-s2)eta^3]); kontrola: LP lib.tnr(lib.behaviour(...))
    w 6 czasach na kanal; ograniczenie: min_t [F - (1/3 + 2T/3)] >= 0."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dstyle, lib
NPZ = dstyle.data_path("fig_fdi_main_rstar")
d = 3; s2 = np.sqrt(2.0); RSTAR = 9 * (s2 - 1) / 8


def p_closed(c, t):
    v, eta = np.exp(-t), np.exp(-t / 2)
    return {"depol": v, "phase": (1 + 3 * v) / 4, "amp": eta * (2 + 3 * eta + 2 * eta ** 2 + eta ** 3) / 8}[c]


def T_closed(c, t, r=RSTAR):
    v, eta = np.exp(-t), np.exp(-t / 2)
    if c in ("depol", "phase"): return 2 * v * r / 3
    return (2 * r / 9) * ((1 + s2) * eta + eta ** 2 + (1 - s2) * eta ** 3)


def compute():
    plus0 = np.ones(3, complex) / np.sqrt(3); rho = (1 - RSTAR) * np.eye(3) / 3 + RSTAR * np.outer(plus0, plus0.conj())
    S = lib.qutrit_mubs(2); assert np.allclose(S[1][0], np.outer(plus0, plus0.conj()))      # |+0> = pierwszy wektor bazy F
    Phi = np.zeros(d * d, complex); Phi[[j * d + j for j in range(d)]] = 1 / np.sqrt(d)
    t = np.concatenate([np.linspace(0, 0.5, 201), np.geomspace(0.5, 12.0, 400)[1:]])     # gesto przy malym t, do kappa t = 12
    out = dict(t=t, r_star=RSTAR, solver=lib.DEFAULT_SOLVER); chk = dict(r_star=RSTAR, solver=lib.DEFAULT_SOLVER)
    t_lp = np.array([0.05, 0.3, 0.7, 1.5, 3.0, 6.0])
    for c in dstyle.CHS:
        chan = lib.CHANNELS[c]
        F = 1 / 3 + 2 * p_closed(c, t) / 3; T = T_closed(c, t)
        # kontrola p z Choi (jak fdi_of_t w compute() Rys. 4)
        p_choi = []
        for tt in t_lp:
            R = lib.make_choi(chan, tt, d=d); R = R / np.trace(R); Fe = float(np.real(Phi.conj() @ R @ Phi)); p_choi.append((d * d * Fe - 1) / (d * d - 1))
        # kontrola T programem liniowym (schemat staly Z, F po obu stronach)
        T_lp = np.array([lib.tnr(lib.behaviour(rho, chan, tt, S, S)) for tt in t_lp])
        gap = F - (1 / 3 + 2 * T / 3)
        out[f"T_{c}"], out[f"F_{c}"], out[f"gap_{c}"] = T, F, gap
        out[f"tlp_{c}"], out[f"Tlp_{c}"] = t_lp, T_lp
        chk[c] = dict(t_lp=t_lp.tolist(), T_LP=T_lp.tolist(), T_closed=T_closed(c, t_lp).tolist(),
                      max_abs_dev_T=float(np.max(np.abs(T_lp - T_closed(c, t_lp)))),
                      max_abs_dev_p_choi=float(np.max(np.abs(np.array(p_choi) - p_closed(c, t_lp)))),
                      min_gap=float(gap.min()), t_at_min_gap=float(t[np.argmin(gap)]), T0=float(T[0]), F0=float(F[0]), T_end=float(T[-1]), F_end=float(F[-1]))
        print(c, json.dumps(chk[c]))
    chk["max_abs_dev_T_all"] = max(chk[c]["max_abs_dev_T"] for c in dstyle.CHS)
    chk["min_gap_all"] = min(chk[c]["min_gap"] for c in dstyle.CHS)
    out["kontrola"] = json.dumps(chk)
    if chk["max_abs_dev_T_all"] > 1e-5: raise SystemExit("T z LP nie zgadza sie ze wzorem zamknietym: nie rysuje (patrz wydruk)")
    np.savez_compressed(NPZ, **out)
    json.dump(chk, open(NPZ.replace(".npz", "_kontrola.json"), "w"), indent=1)
    print("zapisano", NPZ, "| max|T_LP - T_wzor| =", chk["max_abs_dev_T_all"], "| min odstep od ograniczenia =", chk["min_gap_all"])
    return out


if __name__ == "__main__":
    if os.path.exists(NPZ) and not os.environ.get("FORCE"):
        print("cache:", NPZ)
    else:
        compute()
