"""Fig. 3: F_DI vs certyfikowane T=TNR, srednia po losowych sondach, 1x3.
compute: krzywe F_DI(t), srednia i sigma w log-koszach po t, krawedz zasobowo-optymalna -> npz.
W pracy rysunek wchodzi jako \\includegraphics[width=\\textwidth] przy szerokosci
strony 502.75 bp, czyli w skali ok. 0.863, i znaczniki (a)-(c) mialy 6.88 bp zamiast 7.97 bp jak na Rys. 1-3. Znaczniki maja
8 pt / skala (ok. 9.27 pt), a strona PDF ma kadr zamrozony (bbox liczony jak bbox_inches="tight" przy
znacznikach 8 pt), wiec skala w pracy i wszystkie pozostale elementy sa bez zmian. Tresc danych bez zmian."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dstyle
from dstyle import INK, GREY, BLUE, ORANGE, CHS, NAME, GREEN
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
NPZ = dstyle.data_path("fig_fdi_main")
SHADE_HONEST = "--honest" in sys.argv      # niebieskie tlo "honest" tylko opcjonalnie (moze zaglusac pasmo +-1 sigma)
d = 3


def compute():
    import lib
    Phi = np.zeros(d * d, complex); Phi[[j * d + j for j in range(d)]] = 1 / np.sqrt(d)
    def fdi_of_t(chan, t):
        R = lib.make_choi(chan, t, d=d); R = R / np.trace(R)
        Fe = float(np.real(Phi.conj() @ R @ Phi))
        return 1 / d + (d - 1) / d * (d * d * Fe - 1) / (d * d - 1)
    MC = np.load(os.path.join(dstyle.DATA_IN, "MC_d3_full_adapted.npz"), allow_pickle=True)
    MCs = np.load(os.path.join(dstyle.DATA_IN, "MC_d3_shortt.npz"), allow_pickle=True)
    # Krawedz zasobowo-optymalna: plik z numerics/data/edge_fdi.npz (make_edge_fdi.py, rodzina sond
    # rozszerzona o maksymalizacje Neldera-Meada po stanach czystych, konwencja kanoniczna).
    # Tylko ta krawedz jest maksimum po rodzinie sond.
    E_REPO = os.path.join(dstyle.DATA_IN, "edge_fdi.npz")
    EC = dstyle.data_path("edge_fdi_canonical")
    for cand, tag in ((E_REPO, "repository"),):
        if os.path.exists(cand):
            E = np.load(cand); EDGE_SRC = tag; break
    print("[edge] zrodlo:", EDGE_SRC, E_REPO)
    rnd = np.isin(MC["label"], ["pure", "mixed2", "mixed3"]); rnds = np.isin(MCs["label"], ["pure", "mixed2", "mixed3"])
    out = dict(Tl=np.linspace(0, 2 / 3, 100), n_probe=int(rnd.sum() + rnds.sum()), edge_src=EDGE_SRC)
    for c in CHS:
        chan = lib.CHANNELS[c]
        m = (MC["channel"] == c) & rnd; ms = (MCs["channel"] == c) & rnds
        tm = np.concatenate([MC["t"][m], MCs["t"][ms]]); Tm = np.concatenate([MC["TNR"][m], MCs["TNR"][ms]])
        edges = np.exp(np.linspace(np.log(tm.min()), np.log(tm.max()), 61)); ctr = 0.5 * (edges[:-1] + edges[1:])
        bi = np.digitize(tm, edges) - 1
        mean = np.array([Tm[bi == k].mean() if np.any(bi == k) else np.nan for k in range(len(ctr))])
        std = np.array([Tm[bi == k].std() if np.any(bi == k) else np.nan for k in range(len(ctr))])
        Fb = np.array([fdi_of_t(chan, t) for t in ctr]); ok = ~np.isnan(mean); od = np.argsort(Fb[ok])
        out[f"mF_{c}"], out[f"mm_{c}"], out[f"ms_{c}"] = Fb[ok][od], mean[ok][od], std[ok][od]
        oe = np.argsort(E["F_" + c]); out[f"eT_{c}"], out[f"eF_{c}"] = E["T_" + c][oe], E["F_" + c][oe]
        # bramka: chmura nie przebija krawedzi (test na tych samych danych, ktore rysujemy)
        e_cloud = np.interp(tm, E["ts"], E["T_" + c]); over = (Tm - e_cloud) > 1e-9
        out[f"cloud_over_{c}"] = float(over.mean()); out[f"cloud_over_n_{c}"] = int(over.sum())
        print(f"  chmura {c}: nad krawedzia {over.sum()} z {over.size} ({100*over.mean():.5f}%), "
              f"najwieksza nadwyzka {np.max(Tm - e_cloud):+.2e}")
        # bramka: srednia lezy na/nad ograniczeniem (teza podpisu) -- raportuj, nie zakladaj
        below = (out[f"mF_{c}"] < 1 / d + (d - 1) / d * out[f"mm_{c}"] - 1e-3).mean()
        out[f"frac_mean_below_{c}"] = float(below); print(c, "mean below bound frac", below)
    np.savez_compressed(NPZ, **out); return out


def plot(R):
    dstyle.apply()
    # jedyna matematyka 7 pt z indeksami to nowy wpis legendy rho_{r_*}; indeks 5 pt dalby w pracy 4.3 bp, 7 pt daje 6.02 bp
    plt.rcParams["text.latex.preamble"] += r"\DeclareMathSizes{7}{7}{7}{7}"
    # indeks "fix" w podpisie osi x (8 pt) w 7 pt -> w pracy 6.02 bp (6 pt dalby 5.16 bp); jedyna matematyka 8 pt z indeksem
    plt.rcParams["text.latex.preamble"] += r"\DeclareMathSizes{8}{8}{7}{7}"
    RS = load_rstar()
    fig, ax = plt.subplots(1, 3, figsize=(dstyle.COL2, 2.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.91, bottom=0.22, wspace=0.08)
    import matplotlib as mpl
    OVER = mpl.colormaps["turbo"](0.88)[:3]; HON = mpl.colormaps["turbo"](0.12)[:3]   # = paleta_turbo.py cat 0.88 / 0.12, jak Rys. 2(b)
    for j, c in enumerate(CHS):
        a = ax[j]
        # obszar nadmiernej certyfikacji (pod linia ograniczenia) jak "over-certified" na Rys. 2(b); tylko tlo, zorder 0
        Tx = np.array([0.0, 0.7]); a.fill_between(Tx, 0.2, 1 / d + (d - 1) / d * Tx, color=OVER, alpha=0.12, lw=0, zorder=0)
        if SHADE_HONEST:
            a.fill_between(Tx, 1 / d + (d - 1) / d * Tx, 1.03, color=HON, alpha=0.10, lw=0, zorder=0)
        a.plot(R["Tl"], 1 / d + (d - 1) / d * R["Tl"], color=INK, lw=1.0, zorder=4)
        a.fill_betweenx(R[f"mF_{c}"], R[f"mm_{c}"] - R[f"ms_{c}"], R[f"mm_{c}"] + R[f"ms_{c}"],
                        color=BLUE, alpha=0.18, lw=0, zorder=2)
        a.plot(R[f"mm_{c}"], R[f"mF_{c}"], color=BLUE, lw=1.4, zorder=5)
        a.plot(R[f"eT_{c}"], R[f"eF_{c}"], color=ORANGE, lw=1.2, ls=(0, (4, 2)), zorder=5.5)
        if c == "phase":    # kolko F = 7/9 (|0>, p = T = 2/3) dotyczy tylko defazowania -> tylko panel (b)
            a.plot([2 / 3], [7 / 9], ls="none", marker="o", ms=5, mfc="none", mec=INK, mew=0.9, zorder=6)
        # trajektoria uczciwego probnika (T(t), F(t)), kappa t od 0 do 12; kropka na koncu t -> 0
        a.plot(RS[f"T_{c}"], RS[f"F_{c}"], color=GREEN, lw=1.2, zorder=5.7, solid_capstyle="round")
        a.plot([RS[f"T_{c}"][0]], [RS[f"F_{c}"][0]], ls="none", marker="o", ms=3.2, mfc=GREEN, mec=GREEN, zorder=5.8)
        # certyfikat uczciwego probnika przy t -> 0: punkt (T0, 1/3 + 2T0/3) na linii ograniczenia, pusty romb,
        # kropkowana pionowa kreska do konca krzywej (T0, F = 1)
        T0_, F1_ = float(RS[f"T_{c}"][0]), float(RS[f"F_{c}"][0]); B0_ = 1 / d + (d - 1) / d * T0_
        a.plot([T0_, T0_], [B0_, F1_], color=GREEN, lw=0.6, ls=(0, (1.0, 1.5)), zorder=5.6)
        a.plot([T0_], [B0_], ls="none", marker="D", ms=3.4, mfc="white", mec=GREEN, mew=0.8, zorder=6.5)
        a.axhline(1 / d, color=GREY, lw=0.6, ls=":")
        a.set_title(NAME[c]); a.set_xlabel(r"measured $T=\mathrm{TNR}_{\rm fix}$"); dstyle.panel(a, "(%s)" % "abc"[j])
        a.set_xlim(0, 0.7)      # podpis osi x "measured" zamiast "certified" (dla nieuczciwych probnikow T nie jest certyfikatem)
    ax[0].set_ylabel(r"fidelity $\bar{\mathcal{F}}$"); ax[0].set_ylim(0.2, 1.03)
    dstyle.scheme_tag(ax[2], "fixed", loc=(0.97, 0.03))
    # etykiety obszarow w (a), kolory jak na Rys. 2; 8 pt w pliku = 6.88 bp w pracy (skala 0.8627)
    ax[0].text(0.04, 1.022, "certificate\nholds", ha="left", va="top", fontsize=8, color=HON, zorder=7, linespacing=1.0)   # 2 wiersze (1 wiersz wchodzi w zielona krzywa)   # odsuniete od podzialki "1"
    ax[0].text(0.685, 0.215, "over-certified", ha="right", va="bottom", fontsize=8, color=OVER, zorder=7)
    ax[0].set_yticks([0.25, 0.5, 0.75, 1.0]); ax[0].yaxis.set_major_formatter(dstyle.STRIP_FMT)
    # etykieta wartosci certyfikatu tylko w (a): nad linia ograniczenia, rownolegle do niej (jak "certified bound" na Rys. 2(b));
    # miejsce miedzy linia a pasmem +-1 sigma (pod linia przeszkadza krawedz zasobowo-optymalna)
    fig.canvas.draw()
    T0_ = float(RS["T_amp"][0]); B0_ = 1 / d + (d - 1) / d * T0_
    q0, q1 = ax[0].transData.transform([(0, 1 / d), (1, 1 / d + (d - 1) / d)]); ang = np.degrees(np.arctan2(q1[1] - q0[1], q1[0] - q0[0]))
    xl = T0_ + 0.022
    ax[0].text(xl, 1 / d + (d - 1) / d * xl + 0.014, "%.3f" % B0_, rotation=ang, rotation_mode="anchor", ha="left", va="bottom",
               fontsize=8, color=GREEN, zorder=7)
    fig.legend(handles=[Line2D([0], [0], color=INK, lw=1.0, label=r"bound $1/d+(d-1)T/d$"),
                          Line2D([0], [0], color=BLUE, lw=1.4, label=r"mean over probes $\pm1\sigma$"),
                          Line2D([0], [0], color=ORANGE, lw=1.2, ls=(0, (4, 2)), label="resource-optimal edge")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), frameon=False, handlelength=1.8)
    def legend4():      # ta sama legenda + wpis uczciwego probnika; wolane PO wyznaczeniu kadru (kadr bez zmian)
        old = fig.legends[0]; hs = list(old.legend_handles) if hasattr(old, "legend_handles") else list(old.legendHandles)
        labs = [t.get_text() for t in old.get_texts()]; old.remove()
        hs.append(Line2D([0], [0], color=GREEN, lw=1.2, marker="o", ms=3.2, markevery=[1], label=r"honest probe $\rho_{r_\star}$"))
        fig.legend(handles=[Line2D([0], [0], color=INK, lw=1.0, label=r"bound $1/d+(d-1)T/d$"),
                            Line2D([0], [0], color=BLUE, lw=1.4, label=r"mean over probes $\pm1\sigma$"),
                            Line2D([0], [0], color=ORANGE, lw=1.2, ls=(0, (4, 2)), label=r"largest-$T$ edge"), hs[-1]],   
                   loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06), frameon=False, handlelength=1.8)
    save_tags_as_fig123(fig, "fig_fdi_main.pdf", after_bbox=legend4)


def load_rstar():
    """Dane krzywej r* (kalk_rstar.py -> figures/data/fig_fdi_main_rstar.npz); licz-jesli-brak."""
    P = dstyle.data_path("fig_fdi_main_rstar")
    if not os.path.exists(P):
        import kalk_rstar; kalk_rstar.compute()
    RS = dict(np.load(P)); k = __import__("json").loads(str(RS["kontrola"]))
    assert k["max_abs_dev_T_all"] < 1e-5 and k["min_gap_all"] >= 0, "krzywa r* niezweryfikowana albo pod ograniczeniem"
    return RS


TEXTWIDTH_MM = 435.33 / 72.27 * 25.4     # \\textwidth (journal class, 12pt) = 153.0 mm; Rys. 1-3 maja te szerokosc w skali 1
TAG_PT_PAPER = 8.0                       # znaczniki Rys. 1-3: 8 pt TeX (7.97 bp) w pracy


def save_tags_as_fig123(fig, name, after_bbox=None):
    """Jak dstyle.save, ale: (1) kadr = bbox 'tight' dla znacznikow 8 pt, zamrozony; (2) potem znaczniki powiekszone
    do TAG_PT_PAPER / skala_w_pracy. Bez tego wieksze znaczniki moglyby zmienic kadr, a z nim skale calego rysunku w pracy."""
    import matplotlib as mpl
    dstyle.cap_ticks(fig); dstyle.black_text(fig)
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    bb = fig.get_tightbbox(r).padded(mpl.rcParams["savefig.pad_inches"])        # to samo co savefig(bbox_inches="tight")
    scale = TEXTWIDTH_MM / (bb.width * 25.4)
    if after_bbox is not None: after_bbox()      # zmiany, ktore nie moga ruszyc kadru (assert nizej)
    tags = [t for a in fig.axes for t in a.texts if t.get_text().startswith(r"\textbf{(")]
    assert len(tags) == 3 and all(abs(t.get_fontsize() - 8.0) < 1e-9 for t in tags)
    fs = TAG_PT_PAPER / scale
    for t in tags: t.set_fontsize(fs)
    fig.canvas.draw(); bb2 = fig.get_tightbbox(fig.canvas.get_renderer())
    assert bb2.x0 >= bb.x0 - 1e-9 and bb2.y0 >= bb.y0 - 1e-9 and bb2.x1 <= bb.x1 + 1e-9 and bb2.y1 <= bb.y1 + 1e-9, "znaczniki wychodza poza kadr"
    print("kadr [in]: %.5f x %.5f  (strona %.2f x %.2f bp), skala w pracy %.5f, znaczniki %.3f pt -> w pracy %.2f pt TeX = %.2f bp"
          % (bb.width, bb.height, bb.width * 72, bb.height * 72, scale, fs, fs * scale, fs * scale * 72 / 72.27))
    os.makedirs(dstyle.FIGS, exist_ok=True); path = os.path.join(dstyle.FIGS, name)
    fig.savefig(path, bbox_inches=bb, dpi=300); dstyle._gs_subset(path)
    fig.savefig(os.path.join(dstyle.D_DIR, "build", name[:-4] + ".png"), dpi=130, bbox_inches=bb)
    print("saved", path)
    return path


if __name__ == "__main__":
    R = dict(np.load(NPZ)) if os.path.exists(NPZ) else compute()
    plot(R)
