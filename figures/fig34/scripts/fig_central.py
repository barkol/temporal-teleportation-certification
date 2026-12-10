"""Figura centralna (jedna kolumna, dwa panele):
 (a) x = 1/2 V_NSIT, y = TNR, hexbin gestosci w szarosci + przekatna (y = x);
 (b) x = 1/2 ||rho_A - 1/d||_1 (back-action PRZED kanalem), y = TNR.
Tryby:
  --pilot : dane starego schematu (data_in/MC_d3_full_adapted.npz); punkty pod przekatna
            SA spodziewane; brak rho_A w pliku -> os (b) to gorna kotwica
            1/2 sqrt(d (tr rho^2 - 1/d)) >= 1/2 ||rho - 1/d||_1 (oznaczone w etykiecie osi);
            wyjscie fig_central_PILOT.pdf.
  (domyslnie) dane numerics/data/central_d3.npz (numerics/data/README.md opisuje kolumny);
            wyjscie fig_central.pdf. TNR nie jest tu liczone, tylko wczytywane.
compute -> figures/data/fig_central[_PILOT].npz (float32), plot tylko wczytuje."""
import os, sys, re, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dstyle
from dstyle import INK, GREY, ORANGE
import matplotlib.pyplot as plt
d = 3
PILOT = "--pilot" in sys.argv
FIXED = "--fixed" in sys.argv          # wariant: y = TNR_fixed (schemat ustalony) zamiast TNR_theta
TAG = "_PILOT" if PILOT else ("_fixed" if FIXED else "")
NPZ = dstyle.data_path("fig_central" + TAG)
C_FILE = os.path.join(dstyle.C_DATA, "central_d3.npz")

# nazwy kolumn w pliku central_d3.npz: dopasowanie po podciagach
# wg numerics/data/README.md: kolumny 'half_*' sa JUZ pomnozone przez 1/2
KEYS = {"tnr": ["TNR_fixed"] if FIXED else ["TNR_theta"], "v": ["half_V_NSIT", "V_NSIT"],
        "ba": ["half_backaction_before", "backaction_before"]}


def _find(files, cands):
    for k in cands:
        if k in files: return k
    for k in cands:
        for f in files:
            if k.lower() in f.lower(): return f
    return None


def compute():
    if PILOT:
        D = np.load(os.path.join(dstyle.DATA_IN, "MC_d3_full_adapted.npz"), allow_pickle=True)
        tnr, v = D["TNR"], D["V_NSIT"]
        ba = 0.5 * np.sqrt(np.maximum(d * (D["purity"] - 1.0 / d), 0.0))     # gorna kotwica, nie wartosc
        src = "data_in/MC_d3_full_adapted.npz (stary schemat; os (b) = kotwica z czystosci)"
    else:
        if not os.path.exists(C_FILE):
            raise SystemExit(f"[czekam] brak {C_FILE}")
        D = np.load(C_FILE, allow_pickle=True); files = list(D.files)
        kt, kv, kb = (_find(files, KEYS[k]) for k in ("tnr", "v", "ba"))
        print("kolumny C:", files, "->", kt, kv, kb)
        if None in (kt, kv, kb):
            raise SystemExit("nie rozpoznano kolumn; popraw KEYS wg README C")
        tnr, v, ba = D[kt], D[kv], D[kb]; src = C_FILE + " [" + kt + "]"
        if not kv.startswith("half_"): v = 0.5 * v
        if not kb.startswith("half_"): ba = 0.5 * ba
        if PILOT is False: v = 2.0 * v          # ujednolicenie: nizej hv = v/2
    m = np.isfinite(tnr) & np.isfinite(v) & np.isfinite(ba)
    tnr, v, ba = tnr[m], v[m], ba[m]
    hv = 0.5 * v
    out = dict(tnr=tnr.astype(np.float32), hv=hv.astype(np.float32), ba=ba.astype(np.float32),
               n=int(m.sum()), src=src, pilot=PILOT,
               frac_below=float(((tnr - hv) < -1e-6).mean()), min_gap=float((tnr - hv).min()),
               frac_below_ba=float(((tnr - ba) < -1e-6).mean()))
    print(f"n={out['n']}  TNR<V/2: {100*out['frac_below']:.3f}%  min(TNR-V/2)={out['min_gap']:.4f}"
          f"  TNR<ba: {100*out['frac_below_ba']:.2f}%")
    if not PILOT and not FIXED:
        assert out["frac_below"] == 0.0, "punkty pod przekatna w danych C: sprawdz schemat / tolerancje"
    np.savez_compressed(NPZ, **out); return out


def plot(R):
    dstyle.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(dstyle.COL1, 1.85), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.985, top=0.90, bottom=0.24, wspace=0.10)
    ymax = float(R["tnr"].max()) * 1.06; xmax_a = max(float(R["hv"].max()), ymax) * 1.02
    xmax_b = float(R["ba"].max()) * 1.03
    hb = dstyle.hexbin_density(a, R["hv"], R["tnr"], gridsize=(44, 34), extent=(0, xmax_a, 0, ymax), zorder=2)
    a.plot([0, xmax_a], [0, xmax_a], color=ORANGE, lw=1.0, ls=(0, (4, 2)), zorder=5)
    a.set_xlim(-0.01, xmax_a); a.set_ylim(-0.01, ymax)
    a.set_xlabel(r"$\tfrac12\mathcal{V}_{\mathrm{NSIT}}$"); a.set_ylabel(r"$\mathrm{TNR}$" + (" (fixed)" if FIXED else " (output-adapted)"))
    dstyle.panel(a, "(a)")
    dstyle.hexbin_density(b, R["ba"], R["tnr"], gridsize=(44, 34), extent=(0, xmax_b, 0, ymax), zorder=2)
    b.plot([0, min(xmax_b, ymax)], [0, min(xmax_b, ymax)], color=ORANGE, lw=1.0, ls=(0, (4, 2)), zorder=5)
    b.set_xlim(-0.01, xmax_b)
    b.set_xlabel(r"$\tfrac12\|\rho_A-\openone/d\|_1$" + (r" (anchor)" if R["pilot"] else ""))
    dstyle.panel(b, "(b)")
    dstyle.scheme_tag(a, "fixed" if FIXED else "theta", loc=(0.97, 0.05))
    if False:
        pass
    if R["pilot"]:
        fig.text(0.5, -0.06, r"\textsc{pilot}: old-scheme data; points below the diagonal in (a) expected",
                 ha="center", va="top", fontsize=7, color=ORANGE)
    dstyle.cap_ticks(fig)
    p = b.get_position()
    cax = fig.add_axes([p.x0 + 0.04, p.y0 + 0.64 * (p.y1 - p.y0), 0.018, 0.28 * (p.y1 - p.y0)])
    cb = fig.colorbar(hb, cax=cax); cb.outline.set_linewidth(0.5); cb.ax.tick_params(labelsize=7, pad=1)
    cb.set_label("count", fontsize=7, labelpad=1)
    dstyle.save(fig, f"fig_central{TAG}.pdf")


if __name__ == "__main__":
    R = dict(np.load(NPZ, allow_pickle=True)) if os.path.exists(NPZ) else compute()
    plot(R)
