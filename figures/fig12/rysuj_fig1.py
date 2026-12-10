#!/usr/bin/env python3
"""Sklada Rys. 1 TER z renderow Blendera + nakladka LaTeX. Uzycie: python3 rysuj_fig1.py <A|B|C> [final]
A: (a)|(b) obok siebie, widok boczny; B: (a)|(b) obok siebie, widok 3/4; C: (a) u gory na cala szerokosc, (b)|(c) pod spodem.
Dane: figures/data/kalk_fig1.npz, figures/data/turbo.json, render/scena_<s>_w<k>.{png,json}. Rysowanie niczego nie przelicza.
Wyjscie: fig1_3d_wariant_<V>.png (podglad) lub fig1_3d.pdf/.png + _szarosc/_daltonizm + pomiar_czcionek_<V>.json.
Indeksy, wykladniki i liczniki/mianowniki ulamkow 6.1 pt zamiast 5 pt (\\DeclareMathSizes),
podzialki osi jako ulamki ukosne 7 pt; Rys. 1: slowa "honest"/"over-certified" w stopkach (b),(c), wiersz "measured T=TNR >= ..." w (a);
Rys. 2(a): zamiast panelu Hopfa zwykly wykres F(theta) dla U=exp(-i theta n.sigma/2) (dane: figures/data/kalk_panel_unitarny.npz)."""
import os, sys, json, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
VAR = sys.argv[1] if len(sys.argv) > 1 else "A"; FINAL = len(sys.argv) > 2 and sys.argv[2] == "final"
FIG = sys.argv[3] if len(sys.argv) > 3 else "fig1"     # podzial: fig1 = test + (b),(c); fig2 = Hopf (a) + mapa certyfikacji (b)
assert VAR == "A" and FIG in ("fig1", "fig2")
D = np.load(os.path.join(HERE, "figures", "data", "kalk_fig1.npz"), allow_pickle=True)
TURBO = json.load(open(os.path.join(HERE, "figures", "data", "turbo.json"))); col = lambda x: tuple(TURBO["cat"][str(x)])
FS_AN, FS_TAG = 7.0, 8.0; INK = "#1a1a1a"; RED = col(0.88); GREY = "#5a5a5e"
FS_SCRIPT = 6.1     # rozmiar indeksow/ulamkow (TeX pt) -> 6.08 bp w PDF; domyslnie LaTeX daje 5 pt przy tekscie 7-8 pt
plt.rcParams.update({"text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}\usepackage{dsfont}"
    + r"\DeclareMathSizes{7}{7}{%.1f}{%.1f}\DeclareMathSizes{8}{8}{%.1f}{%.1f}" % ((FS_SCRIPT,) * 4),
    "font.family": "serif", "font.serif": ["Computer Modern Roman"], "font.size": FS_AN, "text.color": INK, "savefig.dpi": 600 if FINAL else 300, "figure.dpi": 150})
MM = 1 / 25.4; W_MM = 153.0
ID = r"\mathds{1}"
def load(sc, v):
    im = Image.open(os.path.join(HERE, "render", f"scena_{sc}_w{v}.png")).convert("RGBA"); J = json.load(open(os.path.join(HERE, "render", f"scena_{sc}_w{v}.json")))
    a = np.asarray(im)[:, :, 3]; ys, xs = np.where(a > 24); m = 6
    x0, x1, y0, y1 = max(xs.min() - m, 0), min(xs.max() + m, im.width), max(ys.min() - m, 0), min(ys.max() + m, im.height)
    if sc == "c": x0, x1, y0, y1 = 387, 1812, 221, 2233   # kadr sceny z okregami Hopfa: uklad bez zmian
    crop = im.crop((x0, y0, x1, y1)); pts = {k: [p[0] - x0, p[1] - y0] for k, p in J["pts"].items()}
    bg = Image.new("RGBA", crop.size, (255, 255, 255, 255)); bg.alpha_composite(crop)      # strona jest biala: splaszczenie usuwa obwodki alfa przy skalowaniu
    return np.asarray(bg.convert("RGB")), pts
VIEW = {"A": 0, "B": 1, "C": 0}[VAR]
# ------- tresc nakladki (liczby wylacznie z kalk_fig1.npz) -------
half_a, M_a, tnr_a = float(D["half_a"]), float(D["M_a"]), float(D["tnr_a"]); F_a, bnd_a = float(D["F_DI_a"]), float(D["bound_a"])
tnr_b, p_b, F_b, bnd_b, Feq = float(D["tnr_b"]), float(D["p_b"]), float(D["F_DI_b"]), float(D["bound_b"]), float(D["F_eq_b"])
hopf_tnr, hopf_F = D["hopf_tnr"], D["hopf_F"]; assert np.allclose(hopf_tnr, 0.5, atol=1e-9) and abs(hopf_F.max() - 1) < 1e-12 and abs(hopf_F.min() - 1 / 3) < 1e-2
f2 = lambda x: f"{x:.2f}"
# etykiety: klucz kotwicy -> (tekst, dx, dy [pt], ha, va, kolor); osobno dla widoku
def labels(sc, v):
    L = []
    if sc == "c":
        return [("pauli_X", r"$iX$", 4, 3, "left", "bottom", INK), ("pauli_Y", r"$iY$", 4, 3, "left", "bottom", INK),
                ("pauli_Z", r"$iZ$", 6, -1, "left", "center", INK), ("S4", r"$S^4$", 4, -2, "left", "top", INK), ("pi_mid", r"$\pi$", 4, 0, "left", "center", GREY)]
    L += [("tA", r"$t_A$", 0, -2, "center", "top", GREY), ("tB", r"$t_B$", 0, -2, "center", "top", GREY), ("t_end", r"$t$", -2, 4, "right", "bottom", GREY),
          ("glass_top", r"$\mathcal{E}$: " + CHN.get(sc, ""), 0 if v == 0 else 30, 5 if v == 0 else 14, "center", "bottom", INK)]
    if sc == "a":
        L = [l if l[0] != "tB" else ("tB", r"$t_B$", -2.5, 5.5, "right", "bottom", GREY) for l in L]   # nad osia (pod osia wchodzi w dluzsza stopke)
        L += [("rho", r"$\rho_A$", -4, 4, "right", "bottom", INK), ("alice_Z", r"$Z$", 3, 0, "left", "center", GREY), ("alice_Fm", r"$F$", 1 if v == 0 else 2, 4 if v == 0 else 6, "left", "bottom", GREY),
              ("c_in", r"$%s/d$" % ID, -4, -3, "right", "top", GREY), ("Ec", r"$\mathcal{E}(%s/d)$" % ID, 6, 0, "left", "center", GREY), ("Erho", r"$\mathcal{E}(\rho_A)$", 6, -1, "left", "top", GREY),
              ("theta_mid", r"$\Theta_{\mathcal{E}}(\rho_A)$", 7, -6, "left", "top", RED), ("bob_tipm", r"$y_\star$", 4, -1, "left", "center", RED)]
    else:
        L = [l if l[0] != "tB" else ("tB", r"$t_B$", -2.5, 5.5, "right", "bottom", GREY) for l in L]   # jak w (b); pod osia wchodzi w stopke
        lab = r"$|0\rangle$" if sc == "b" else r"$\rho_A$"
        L += [("rho", lab, -4, 2, "right", "bottom", INK), ("alice_Z", r"$Z$", 4, 2, "left", "center", GREY),
              ("theta_mid", r"$\Theta_{\mathcal{E}}(\rho_A)$", -6, 0, "right", "center", RED)]
    return L
def relation(sc):
    if sc == "a":
        assert abs(tnr_a - half_a) < 1e-9          # sonda w bazie zaniku: TNR = 1/2||Theta||_1 (LP)
        assert F_a > bnd_a                          # werdykt w stopce liczony, nie wpisany
        return (r"$T=\tfrac12\|\Theta_{\mathcal{E}}(\rho_A)\|_1=%s<M(\mathcal{E})=%s$" % (f2(tnr_a), f2(M_a)),
                r"$\bar{\mathcal{F}}=%s>\tfrac12+\tfrac12T=%s$" % (f2(F_a), f2(bnd_a)), "holds", col(0.12))
    if sc == "b":
        assert F_b < bnd_b
        return (r"$T=\tfrac12\|\Theta_{\mathcal{E}}(\rho_A)\|_1=M(\mathcal{E})=%s$" % f2(tnr_b),
                r"$\bar{\mathcal{F}}=%s<\tfrac12+\tfrac12T=%s$" % (f2(F_b), f2(bnd_b)), "over-certified", RED)
    return (r"$\bar{\mathcal{F}}=(|\mathrm{tr}\,U|^2+2)/6$", "", "", INK)
FOOT_B1, FOOT_DL = 2.95, 3.55     # stopka jako dwa wiersze z wyrownaniem do linii bazowej [mm]: 1. linia bazowa ponizej gory, odstep
def footer(x, yb, sc):
    """Dwa wiersze relacji + werdykt (kolor jak na Rys. 2(b)) na linii bazowej drugiego wiersza."""
    l1, l2, verdict, vc = relation(sc)
    fig.text(x / W_MM, 1 - (yb + FOOT_B1) / H_MM, l1, ha="left", va="baseline", fontsize=FS_AN)
    t2 = fig.text(x / W_MM, 1 - (yb + FOOT_B1 + FOOT_DL) / H_MM, l2, ha="left", va="baseline", fontsize=FS_AN)
    if verdict:
        fig.canvas.draw(); x1 = t2.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi * 25.4
        fig.text((x1 + 2.0) / W_MM, 1 - (yb + FOOT_B1 + FOOT_DL) / H_MM, verdict, ha="left", va="baseline", fontsize=FS_AN, color=vc)
CHN = {"a": "amplitude damping", "b": "phase damping"}
# ------- uklad strony (mm od gory strony) -------
TAG_H = 4.2; GAP = 2.4; LINE = 3.3; CB_H = 7.5
asp = {}
def aspect(sc):
    if sc not in asp: asp[sc] = imgs[sc][0].shape[0] / imgs[sc][0].shape[1]
    return asp[sc]
imgs = {sc: load(sc, VIEW) for sc in ("ab" if FIG == "fig1" else "")}   # Rys. 2 nie uzywa juz renderu Hopfa (scena c)
SEP = 3.0; TX = 2 * LINE + 0.8; C1 = 4.5
if FIG == "fig1":  # (a) pasek testu na cala szerokosc, pod nim (b)|(c) obok siebie
    WB = 0.5 * (W_MM - SEP)
    lay = [("a", 0.0, TAG_H, WB, "below"), ("b", WB + SEP, TAG_H, WB, "below")]
else:              # (a) wykres F(theta) dla kanalow unitarnych z lewej, (b) mapa certyfikacji z prawej (bez zmian polozenia)
    WH = 56.0; XH = 9.0                    # szerokosc/polozenie panelu Hopfa: wyznaczaja XE panelu (b)
    lay = []
    H_FIG2 = TAG_H + C1 + WH * 2012 / 1425 + CB_H + 2 * LINE + 0.8 + 0.5   # wysokosc Rys. 2 wg kadru sceny c (1425 x 2012 px) = 103.17 mm
def bottom(sc, x, y, w, mode):
    h = w * aspect(sc); return y + h + ((CB_H if sc == "c" else 0) + 2 * LINE + 0.8 if mode == "below" else (CB_H if sc == "c" else 0))
# ------- panel (a): schemat testu na cala szerokosc nad blokiem 3D; dane z kalk_panel_testu.npz -------
SH = 35.0 if FIG == "fig1" else 0.0; SG = 1.6 if FIG == "fig1" else 0.0      # wysokosc paska i odstep do bloku 3D [mm]
lay = [(sc, x, y + SH + SG, w, m) for sc, x, y, w, m in lay]
TAGS = {"a": "b", "b": "c", "c": "a"}     # scena a -> Rys.1(b), b -> Rys.1(c), c (Hopf) -> Rys.2(a)
H_MM = max(bottom(*l) for l in lay) + 0.5 if lay else H_FIG2
fig = plt.figure(figsize=(W_MM * MM, H_MM * MM))
axm = lambda x, y, w, h: fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
FC = lambda F: matplotlib.colormaps["turbo"](0.10 + 0.80 * (F - 1 / 3) / (2 / 3))
axes = {}
PT = np.load(os.path.join(HERE, "figures", "data", "kalk_panel_testu.npz"))
def strip():
    from matplotlib.patches import Circle, Ellipse, FancyBboxPatch, Rectangle
    ax = axm(0, 0, W_MM, SH); ax.set_xlim(0, W_MM); ax.set_ylim(SH, 0); ax.axis("off"); ax.set_aspect("equal")
    BLUE = (0.80, 0.88, 0.97); LW = 0.6
    arr = lambda p, q, c=INK, lw=LW, hs=3.2: ax.annotate("", q, xytext=p, arrowprops=dict(arrowstyle="-|>,head_length=%.2f,head_width=%.2f" % (0.12 * hs, 0.05 * hs), lw=lw, color=c, shrinkA=0, shrinkB=0), zorder=7)
    tx = lambda x, y, t, ha="center", va="center", c=INK, fs=FS_AN, **k: ax.text(x, y, t, ha=ha, va=va, color=c, fontsize=fs, **k)
    def ball(cx, cy, R, out=False):
        ax.add_patch(Circle((cx, cy), R, fc="#f3f3f5", ec=GREY, lw=0.45, zorder=3))
        ax.add_patch(Ellipse((cx, cy), 2 * R, 0.55 * R, fc="none", ec="#b0b0b4", lw=0.3, zorder=3))
        if out:
            e = PT["ell"]; c2 = PT["c2"]; ax.add_patch(Ellipse((cx + R * c2[0], cy - R * c2[1]), 2 * R * e[0], 2 * R * e[1], fc=BLUE, ec="none", alpha=0.9, zorder=3.5))
        ax.plot([cx], [cy], "o", ms=1.1, color=GREY, zorder=5)
    P = lambda cx, cy, R, v: (cx + R * v[0], cy - R * v[1])
    def vecto(cx, cy, R, v, c=INK, lw=0.7):
        q = P(cx, cy, R, v); ax.plot([cx, q[0]], [cy, q[1]], color=c, lw=lw, zorder=5, solid_capstyle="round"); ax.plot(*q, "o", ms=1.9, color=c, zorder=6)
    YM, YU, YL, YT = 17.6, 11.9, 23.3, 31.0           # srodek, tory x=Z / x=F, os czasu [mm od gory]
    RS, RL, RB = 3.6, 2.9, 7.4
    # sonda
    XP = 4.4; ball(XP, YM, RS); vecto(XP, YM, RS, PT["rA2"]); tx(XP, YM + RS + 0.5, r"$\rho_A$", va="top")
    # Alice
    def box(x0, x1, y0, y1, t, fc="white"):
        ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.9", fc=fc, ec=INK, lw=LW, zorder=4)); tx(0.5 * (x0 + x1), 0.5 * (y0 + y1), t, zorder=7)
    XA0, XA1 = 10.6, 19.4; box(XA0, XA1, YM - 3.6, YM + 3.6, "Alice")
    arr((XP + RS, YM), (XA0, YM))
    arr((XA0 + 2.2, YM - 9.0), (XA0 + 2.2, YM - 3.6)); tx(XA0 + 2.2, YM - 9.3, r"$x$", va="bottom")
    arr((XA1 - 2.2, YM - 3.6), (XA1 - 2.2, YM - 9.0)); tx(XA1 - 2.2, YM - 9.3, r"$a$", va="bottom")
    # dwie galezie: x=Z zostawia rho_A, x=F defazuje do 1/d
    XL, XC0, XC1, XO = 25.6, 44.2, 51.0, 54.0
    for yy, c in ((YU, INK), (YL, GREY)):
        ax.plot([XA1, XA1 + 2.5, XL], [YM, yy, yy], color=c, lw=LW, zorder=2, solid_joinstyle="round")
        ax.plot([XL, XO], [yy, yy], color=c, lw=LW, zorder=2)
    ball(XL, YU, RL); vecto(XL, YU, RL, PT["rA2"])
    ball(XL, YL, RL); ax.plot([XL], [YL], "o", ms=2.0, color=GREY, zorder=6)
    tx(XL + RL + 1.0, YU - 0.6, r"$x=Z$: $\rho_A$", ha="left", va="bottom")
    tx(XL + RL + 1.0, YL + 0.6, r"$x=F$: $\mathds{1}/d$", ha="left", va="top", c=GREY)
    # kanal
    ax.add_patch(Rectangle((XC0, YU - 3.2), XC1 - XC0, YL - YU + 6.4, fc=(0.86, 0.90, 0.91), ec=GREY, lw=0.45, zorder=4)); tx(0.5 * (XC0 + XC1), YM, r"$\mathcal{E}$", fs=FS_TAG, zorder=7)
    # wyjscia galezi
    ball(XO + RL, YU, RL, out=True); vecto(XO + RL, YU, RL, PT["Er2"])
    ball(XO + RL, YL, RL, out=True); vecto(XO + RL, YL, RL, PT["c2"], GREY)
    tx(XO + 2 * RL + 1.0, YU - 0.6, r"$\mathcal{E}(\rho_A)$", ha="left", va="bottom")
    tx(XO + 2 * RL + 1.0, YL + 0.6, r"$\mathcal{E}(\mathds{1}/d)$", ha="left", va="top", c=GREY)
    # roznica = Theta przy Bobie (od srodka kuli, jak w (b)); y_star wzdluz Theta
    XB = 80.4
    for yy, c in ((YU, INK), (YL, GREY)):
        ax.plot([XO + 2 * RL, XB - RB - 1.2], [yy, YM + (yy - YM) * 0.25], color=c, lw=LW, zorder=2)
    ball(XB, YM, RB, out=True)
    th = PT["th2"]; u = th / np.linalg.norm(th); L = RB * 1.18
    ax.plot([XB - L * u[0], XB + L * u[0]], [YM + L * u[1], YM - L * u[1]], color=RED, lw=0.5, zorder=5)
    q1, q2 = P(XB, YM, RB, PT["c2"]), P(XB, YM, RB, PT["Er2"])
    for q in (q1, q2): ax.plot([XB, q[0]], [YM, q[1]], color=GREY, lw=0.45, zorder=5); ax.plot(*q, "o", ms=1.6, color=GREY, zorder=6)
    ax.plot([q1[0], q2[0]], [q1[1], q2[1]], color=GREY, lw=0.4, ls=(0, (1.5, 1.0)), zorder=5)
    arr((XB, YM), P(XB, YM, RB, th), RED, 1.5, 2.6)
    tx(XB + L * u[0] + 0.4, YM - L * u[1], r"$y_\star$", ha="left", va="center", c=RED)
    tx(XB + 0.55 * RB, YM + 0.80 * RB, r"$\Theta_{\mathcal{E}}(\rho_A)$", ha="left", va="top", c=RED, zorder=8)
    # Bob
    XB0, XB1 = 90.0, 97.0; box(XB0, XB1, YM - 3.6, YM + 3.6, "Bob")
    arr((XB + RB, YM), (XB0, YM))
    arr((XB0 + 1.8, YM - 9.0), (XB0 + 1.8, YM - 3.6)); tx(XB0 + 1.8, YM - 9.3, r"$y$", va="bottom")
    arr((XB1 - 1.8, YM - 3.6), (XB1 - 1.8, YM - 9.0)); tx(XB1 - 1.8, YM - 9.3, r"$b$", va="bottom")
    # os czasu jak w panelach 3D
    ax.annotate("", (XB1 + 1.5, YT), xytext=(0.5, YT), arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.13", lw=0.5, color=GREY, shrinkA=0, shrinkB=0))
    for xx, t in ((0.5 * (XA0 + XA1), r"$t_A$"), (0.5 * (XB0 + XB1), r"$t_B$")):
        ax.plot([xx, xx], [YT - 0.8, YT + 0.8], color=GREY, lw=0.5); tx(xx, YT + 1.0, t, va="top", c=GREY)
    tx(XB1 + 1.5, YT - 0.6, r"$t$", ha="right", va="bottom", c=GREY)
    # co test zwraca
    XT = 100.6
    arr((XB1, YM), (XT - 0.6, YM))
    lines = [(r"$P(a,b|x,y)$: Bell test in time, one system", INK),
             (r"$\Theta_{\mathcal{E}}(\rho_A)=\mathcal{E}(\rho_A)-\mathcal{E}(\mathds{1}/d)$", RED),
             (r"signaling in time: $\mathcal{V}_{\rm NSIT}=\|\Theta_{\mathcal{E}}(\rho_A)\|_1$", INK),
             (r"$\mathrm{TNR}=\min\beta$ s.t.\ $\tfrac{P+\beta Q}{1+\beta}\in\mathrm{LHV}$", INK),
             (r"$\mathrm{TNR}_{\rm out}\geq\tfrac12\|\Theta_{\mathcal{E}}(\rho_A)\|_1$", INK)]     # notacja TNR_out
    DY = 3.95                  # odstep wierszy tak duzy, by ulamek 6.1 pt w wierszu TNR nie dotykal sasiednich wierszy
    y0 = YM - 2 * DY
    for i, (t, c) in enumerate(lines): tx(XT, y0 + i * DY, t, ha="left", va="center", c=c)
if FIG == "fig1": strip()
# ------- panel (e): mapa certyfikacji F_DI wzgledem T (d=2); dane z kalk_panel_e.npz -------
PE = np.load(os.path.join(HERE, "figures", "data", "kalk_panel_e.npz"))
def panel_e():
    from matplotlib.collections import LineCollection
    BLUE_ = col(0.12); X0e, X1e, Y0e, Y1e = XE + 9.0, W_MM - 0.6, YE0, YE1
    ax = axm(X0e, Y0e, X1e - X0e, Y1e - Y0e); TX_, FX = (0.0, 0.58), (0.27, 1.05)
    ax.set_xlim(*TX_); ax.set_ylim(*FX); d_ = int(PE["d"])
    tt = np.array(TX_); bl = 1 / d_ + (d_ - 1) / d_ * tt
    ax.fill_between(tt, bl, FX[1], color=BLUE_, alpha=0.10, lw=0, zorder=0); ax.fill_between(tt, FX[0], bl, color=RED, alpha=0.12, lw=0, zorder=0)
    ax.plot(tt, bl, color=INK, lw=0.8, zorder=3); ax.axhline(1 / d_, color=GREY, lw=0.6, ls=(0, (1.2, 1.2)), zorder=2)
    T0, F0, F1 = PE["seg"]; Fs = np.linspace(F0, F1, 120); sg = np.stack([np.full_like(Fs, T0), Fs], 1)
    ax.add_collection(LineCollection(np.stack([sg[:-1], sg[1:]], 1), colors=[FC(0.5 * (a + b)) for a, b in zip(Fs[:-1], Fs[1:])], lw=3.0, alpha=0.55, zorder=2, capstyle="butt"))
    MK = {"b": "o", "c": "D", "d": "s"}; LAB = {"ad": (r"amplitude damping, 1(b)", 0.015, 0.0, "left"), "pd_mixed": (r"phase damping, mixed probe", 0.0, 0.04, "center"),
          "pd_pure": (r"phase damping, $|0\rangle$, 1(c)", -0.03, -0.10, "right"), "U_id": (r"$U=\mathds{1}$, (a)", -0.015, 0.0, "right"), "U_pauli": (r"$U=iX,iY,iZ$, (a)", -0.015, 0.0, "right")}
    for k, pn, T_, F_, h_ in zip(PE["keys"], PE["panels"], PE["T"], PE["F"], PE["honest"]):
        c_ = BLUE_ if h_ else RED; ax.plot([T_], [F_], MK[str(pn)], ms=4.2 if str(pn) != "c" else 3.8, mfc=c_, mec="white", mew=0.5, zorder=5)
        t_, dx, dy, ha = LAB[str(k)]
        if str(k) == "pd_pure":   # romb lezy na teczowym odcinku SU(2) (oba przy T = 1/2): bialy otok + etykieta z linia prowadzaca
            ax.plot([T_], [F_], "D", ms=3.8 + 2.6, mfc="white", mec="white", zorder=4.9)
            ax.annotate(t_, (T_, F_), xytext=(T_ + dx, F_ + dy), textcoords="data", ha=ha, va="center", fontsize=FS_AN, color=c_, zorder=6,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=c_, shrinkA=1.5, shrinkB=3.5, relpos=(1.0, 0.5)))
        else:
            ax.text(T_ + dx, F_ + dy, t_, ha=ha, va="center", fontsize=FS_AN, color=c_, zorder=6)
    ax.text(0.015, FX[1] - 0.02, "certificate holds", ha="left", va="top", fontsize=FS_AN, color=BLUE_)
    ax.text(0.015, 0.40, "over-certified", ha="left", va="center", fontsize=FS_AN, color=RED)      # jak w (a)
    ax.text(0.015, 1 / d_ - 0.012, r"no resource, $1/d$", ha="left", va="top", fontsize=FS_AN, color=GREY)
    fig.canvas.draw(); (q0, q1) = ax.transData.transform([(0, bl[0]), (1, bl[0] + (d_ - 1) / d_)]); ang = np.degrees(np.arctan2(q1[1] - q0[1], q1[0] - q0[0]))
    ax.text(0.025, 1 / d_ + (d_ - 1) / d_ * 0.025 + 0.012, r"certified bound $\tfrac12+\tfrac12T$", ha="left", va="bottom", fontsize=FS_AN, color=INK,
            rotation=ang, rotation_mode="anchor")
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5]); ax.set_xticklabels([r"$0$", r"$0.1$", r"$0.2$", r"$0.3$", r"$0.4$", r"$0.5$"])
    ax.set_yticks([1 / 3, 0.5, 0.75, 1]); ax.set_yticklabels(YTL([1 / 3, 0.5, 0.75, 1]))     # ulamki ukosne 7 pt
    ax.tick_params(length=1.8, width=0.5, pad=1.2, labelsize=FS_AN)
    for sp in ax.spines.values(): sp.set_linewidth(0.5)
    ax.set_xlabel(r"$T=\mathrm{TNR}_{\rm fix}(\rho_A,\mathcal{E})$", fontsize=FS_AN, labelpad=0.8); ax.set_ylabel(r"$\bar{\mathcal{F}}$", fontsize=FS_AN, labelpad=0.8)
    fig.text(XE / W_MM, 1 - (TAG_H - 0.6) / H_MM, r"\textbf{(b)}", ha="left", va="bottom", fontsize=FS_TAG)
    return ax, X1e - X0e
YTL = lambda v: [{1 / 3: r"$1/3$", 0.5: r"$1/2$", 2 / 3: r"$2/3$", 0.75: r"$3/4$", 1: r"$1$"}[x] for x in v]
# ------- panel (a) Rys. 2: kanaly unitarne kubitu, F(theta) i staly certyfikat; dane z kalk_panel_unitarny.npz -------
PU = np.load(os.path.join(HERE, "figures", "data", "kalk_panel_unitarny.npz"))
def panel_u():
    from matplotlib.collections import LineCollection
    BLUE_ = col(0.12); X0u, X1u = 9.0, XE - 5.0
    ax = axm(X0u, YE0, X1u - X0u, YE1 - YE0); FX = (0.27, 1.05)          # ta sama skala pionowa i wysokosc co (b): poziomy 3/4, 1/2 na jednej linii
    th, F = PU["theta"] / np.pi, PU["F"]; Fc, Fmp, F0, thc = float(PU["F_cert"]), float(PU["F_mp"]), float(PU["F_floor"]), float(PU["theta_c"]) / np.pi
    assert np.allclose(PU["TNR_fix_z"], float(PU["T_cert"]), atol=1e-8) and abs(Fc - (0.5 + 0.5 * float(PU["T_cert"]))) < 1e-12   # T = TNR_fix, obroty wokol z
    ax.set_xlim(0, 1); ax.set_ylim(*FX)
    ax.fill_between(th, Fc, F, where=F >= Fc, interpolate=True, color=BLUE_, alpha=0.10, lw=0, zorder=0)
    ax.fill_between(th, F, Fc, where=F <= Fc, interpolate=True, color=RED, alpha=0.12, lw=0, zorder=0)
    ax.axhline(Fc, color=INK, lw=0.8, zorder=3)
    ax.axhline(Fmp, color=GREY, lw=0.6, ls=(0, (3.0, 1.5)), zorder=2); ax.axhline(F0, color=GREY, lw=0.6, ls=(0, (1.2, 1.2)), zorder=2)
    ax.plot([thc, thc], [FX[0], Fc], color=GREY, lw=0.5, ls=(0, (1.2, 1.2)), zorder=2)
    sg = np.stack([th, F], 1)       # wstega w kolorze F (jak odcinek SU(2) w (b)) + ciemna linia srodkowa dla druku w szarosci
    ax.add_collection(LineCollection(np.stack([sg[:-1], sg[1:]], 1), colors=[FC(0.5 * (a + b)) for a, b in zip(F[:-1], F[1:])], lw=3.0, alpha=0.55, zorder=4, capstyle="butt"))
    ax.plot(th, F, color=INK, lw=0.7, zorder=5)
    ax.plot([thc], [Fc], "o", ms=2.6, mfc="white", mec=INK, mew=0.6, zorder=6)
    ax.plot([0], [F[0]], "s", ms=4.2, mfc=BLUE_, mec="white", mew=0.5, zorder=7, clip_on=False)
    ax.plot([1], [F[-1]], "s", ms=4.2, mfc=RED, mec="white", mew=0.5, zorder=7, clip_on=False)
    T_ = lambda x, y, s, **k: ax.text(x, y, s, fontsize=FS_AN, zorder=8, **k)
    T_(0.035, F[0] + 0.012, r"$U=\mathds{1}$", ha="left", va="bottom", color=BLUE_)
    T_(0.97, F[-1] - 0.033, r"$U=iX,iY,iZ$", ha="right", va="center", color=RED)
    T_(0.98, 1.035, r"$U=e^{-i\theta\sigma_z/2}$", ha="right", va="top")
    T_(0.98, 0.975, r"$\bar{\mathcal{F}}=(|\mathrm{tr}\,U|^2+2)/6$", ha="right", va="top")
    T_(0.98, Fc + 0.012, r"certified ($T=\tfrac12$)", ha="right", va="bottom")
    T_(0.03, Fc + 0.014, "certificate\nholds", ha="left", va="bottom", color=BLUE_, linespacing=1.0)   # 2 wiersze, bo 1 wiersz wchodzi w krzywa
    T_(0.97, 0.575, "over-certified", ha="right", va="center", color=RED)
    T_(0.98, Fmp + 0.010, "measure-and-prepare", ha="right", va="bottom", color=GREY)  # nad linia 2/3 z prawej: z lewej przecinala ja linia theta_c
    T_(0.02, F0 - 0.012, r"no resource, $1/d$", ha="left", va="top", color=GREY)
    T_(thc + 0.02, FX[0] + 0.012, r"$\theta_c$", ha="left", va="bottom", color=INK)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels([r"$0$", r"$\pi/4$", r"$\pi/2$", r"$3\pi/4$", r"$\pi$"])
    ax.set_yticks([1 / 3, 0.5, 2 / 3, 0.75, 1]); ax.set_yticklabels(YTL([1 / 3, 0.5, 2 / 3, 0.75, 1]))
    ax.tick_params(length=1.8, width=0.5, pad=1.2, labelsize=FS_AN)
    for sp in ax.spines.values(): sp.set_linewidth(0.5)
    ax.set_xlabel(r"rotation angle $\theta$", fontsize=FS_AN, labelpad=0.8); ax.set_ylabel(r"$\bar{\mathcal{F}}$", fontsize=FS_AN, labelpad=0.8)   # jak w (b)
    fig.text(0.0, 1 - (TAG_H - 0.6) / H_MM, r"\textbf{(a)}", ha="left", va="bottom", fontsize=FS_TAG)
    return ax, X1u - X0u
if FIG == "fig2":
    XE = XH + WH + 3.0; YE0 = TAG_H + 2.0; YE1 = H_MM - 9.0
    PANELS = [panel_e(), panel_u()]
    # etykieta osi y w obu panelach na tej samej wysokosci (miedzy 1/2 a 2/3) i w tym samym odstepie od osi,
    # >= 1 mm na lewo od najszerszego napisu podzialki
    fig.canvas.draw(); rr_ = fig.canvas.get_renderer(); GAP_YL = 1.0
    off = max((ax.get_window_extent(rr_).x0 - min(t.get_window_extent(rr_).x0 for t in ax.get_yticklabels() if t.get_text())) / fig.dpi * 25.4
              for ax, _ in PANELS) + GAP_YL
    for ax, w_mm in PANELS: ax.yaxis.set_label_coords(-off / w_mm, (0.5 * (0.5 + 2 / 3) - 0.27) / (1.05 - 0.27))
for sc, x, y, w, mode in lay:
    im, pts = imgs[sc]; h = w * aspect(sc)
    ax = axm(x, y, w, h); ax.imshow(im, extent=[0, im.shape[1], im.shape[0], 0], interpolation="antialiased")
    ax.set_xlim(0, im.shape[1]); ax.set_ylim(im.shape[0], 0); ax.axis("off"); axes[sc] = ax
    for key, txt, dx, dy, ha, va, c in labels(sc, VIEW if sc != "c" else 0):
        if key in pts: ax.annotate(txt, pts[key], xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=FS_AN, color=c)
    if sc == "b":
        low = max(range(8), key=lambda i: pts["rin%d" % i][1])
        zb = pts["alice_Zm"]; W_ = im.shape[1]
        ax.annotate("unknown inputs", pts["rin%d" % low], xytext=(zb[0] + 0.02 * W_, zb[1] + 0.004 * W_), textcoords="data", ha="left", va="center", fontsize=FS_AN, color=GREY,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY, shrinkA=1, shrinkB=3))
    if sc == "c":
        idp = np.array(pts["id"]); rp = abs(pts["pauli_Z"][1] - idp[1]) / np.cos(np.radians(20))
        def lead(key, txt, dx, dy, ha, va, c=INK):
            ax.annotate(txt, pts[key], xytext=(idp[0] + dx * rp, idp[1] + dy * rp), textcoords="data", ha=ha, va=va, fontsize=FS_AN, color=c, linespacing=1.1,
                        arrowprops=dict(arrowstyle="-", lw=0.5, color=GREY, shrinkA=1.5, shrinkB=4))
        C3 = r"\textcircled{\scriptsize 3}\ "; C2 = r"\textcircled{\scriptsize 2}\ "; C1 = r"\textcircled{\scriptsize 1}\ "
        lead("id", C2 + r"fiber $S^3\cong\mathrm{SU}(2)$:" + "\n" + r"$\mathds{1}$ has $\bar{\mathcal{F}}=1$", -0.80, 1.12, "center", "top")
        ax.text(idp[0] - 0.30 * rp, idp[1] - 0.30 * rp, r"$\bar{\mathcal{F}}=\tfrac23$", ha="center", va="center", fontsize=FS_AN, bbox=dict(fc="white", ec="none", alpha=0.65, pad=0.4))
        lead("pauli_X", r"$iX,iY,iZ$:" + "\n" + r"$\bar{\mathcal{F}}=\tfrac13$", 0.62, 0.80, "left", "top")
        lead("bpt", C3 + r"test sees one point:" + "\n" + r"$\mathrm{TNR}=\tfrac12$ for all $U$", -0.30, 1.62, "right", "center")
        lead("prod", r"$|00\rangle$" + "\n" + "(product)", 0.95, 1.62, "center", "center", GREY)
        fig.text((x + 0.5) / W_MM, 1 - (y - 0.4) / H_MM, C1 + r"$\boxed{U}\to J(U)=(\mathds{1}\otimes U)|\Phi^+\rangle$, pure", ha="left", va="bottom", fontsize=FS_AN)
        cb = axm(x + 0.18 * w, y + h + 1.2, 0.64 * w, 1.8)
        F = np.linspace(1 / 3, 1, 256); cb.imshow(np.array([FC(f) for f in F])[None], aspect="auto", extent=[1 / 3, 1, 0, 1])
        cb.set_yticks([]); cb.set_xticks([1 / 3, 2 / 3, 1]); cb.set_xticklabels([r"$\tfrac13$", r"$\tfrac23$", r"$1$"]); cb.tick_params(length=1.8, width=0.5, pad=1.0, labelsize=FS_AN)
        cb.set_xlabel(r"$\bar{\mathcal{F}}$", fontsize=FS_AN, labelpad=0.5)
        for sp in cb.spines.values(): sp.set_linewidth(0.5)
        cb.xaxis.set_label_coords(-0.05, 0.5); cb.xaxis.label.set_ha("right"); cb.xaxis.label.set_va("center")
    yb = y + h + (CB_H if sc == "c" else 0)
    if mode == "below":
        footer(x + 1.0, yb, sc)       # dwa wiersze + werdykt honest / over-certified
    else:
        fig.text((x + w + 2.5) / W_MM, 1 - (y + 0.5 * h) / H_MM, "\n\n".join(relation(sc)[:2]), ha="left", va="center", fontsize=FS_AN, linespacing=1.15)
# ------- znaczniki paneli: lewa krawedz obrysu panelu, panele w jednym wierszu na jednej wysokosci -------
for sc, x, y, w, mode in lay:
    fig.text((0.0 if sc == "c" else x) / W_MM, 1 - ((y - 4.5 if (sc == "c" and VAR in ("A", "C")) else y) - 0.6) / H_MM, r"\textbf{(%s)}" % TAGS[sc], ha="left", va="bottom", fontsize=FS_TAG)
if FIG == "fig1": fig.text(0.0, 1 - (TAG_H - 0.6) / H_MM, r"\textbf{(a)}", ha="left", va="bottom", fontsize=FS_TAG)
# ------- pomiary czcionek i kolizji -------
fig.canvas.draw(); rr = fig.canvas.get_renderer()
texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
fs = [(t.get_text().replace("\n", " ")[:40], round(t.get_fontsize(), 2)) for t in texts]
bad = [(s, f) for s, f in fs if f < 6.0 or f > 8.0]; over = []
bbs = [(t, t.get_window_extent(rr)) for t in texts]
for (t1, b1), (t2, b2) in itertools.combinations(bbs, 2):
    w = min(b1.x1, b2.x1) - max(b1.x0, b2.x0); h = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
    if w > 1 and h > 1: over.append((t1.get_text()[:24], t2.get_text()[:24], round(w / fig.dpi * 25.4, 2), round(h / fig.dpi * 25.4, 2)))
Wp, Hp = fig.get_size_inches() * fig.dpi
out_fig = [t.get_text()[:24] for t, b in bbs if b.x0 < -1 or b.x1 > Wp + 1 or b.y0 < -1 or b.y1 > Hp + 1]
rep = {"wariant": VAR, "szerokosc_mm": W_MM, "wysokosc_mm": round(H_MM, 1), "min_pt": min(f for _, f in fs), "max_pt": max(f for _, f in fs), "liczba_tekstow": len(fs),
       "poza_6_8pt": bad, "kolizje_tekstow_mm": over, "poza_rysunkiem": out_fig}
rep["rysunek"] = FIG; json.dump(rep, open(os.path.join(HERE, f"pomiar_czcionek_{FIG}.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(rep, ensure_ascii=False))
for t_ in fig.findobj(matplotlib.text.Text): t_.set_color("black")     # all lettering in black
if not FINAL:
    fig.savefig(os.path.join(HERE, f"{FIG}_podglad.png"), facecolor="white")
else:
    out = os.path.join(HERE, "fig1_3d" if FIG == "fig1" else "fig2_certyfikat"); fig.savefig(out + ".pdf", dpi=600); fig.savefig(out + ".png", dpi=600, facecolor="white")
    im = Image.open(out + ".png").convert("RGB"); im.convert("L").save(out + "_szarosc.png")
    a = np.asarray(im).astype(float) / 255; lin = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]])   # deuteranopia (Machado 2009, jak w pracy I)
    c = np.clip(lin @ M.T, 0, 1); srgb = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    Image.fromarray((np.clip(srgb, 0, 1) * 255).astype(np.uint8)).save(out + "_daltonizm.png")
