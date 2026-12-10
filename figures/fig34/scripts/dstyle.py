"""Cienka nakladka na wzorcowy figstyle (paleta Wong, szerokosci kolumn dwukolumnowego czasopisma).
Nie definiuje stylu od zera: wola figstyle.apply() i dopisuje tylko to, czego
figury tej pracy potrzebuja (\\openone, legenda >= 7 pt, mapa kolorow monotoniczna
w luminancji dla hexbinow)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import figstyle
import matplotlib.pyplot as plt
import matplotlib as mpl
from figstyle import INK, GREY, FAINT, ORANGE, BLUE, GREEN, PINK, YELLOW, SKY, COL1, COL2, panel, cap_ticks, STRIP_FMT

# katalogi warstwy D
D_DIR = os.path.abspath(os.path.join(HERE, ".."))
FIGS = os.path.join(D_DIR, "figs")
DATA_OUT = os.path.join(D_DIR, "figures", "data")
DATA_IN = os.path.abspath(os.path.join(D_DIR, "..", "..", "numerics", "data"))
C_DATA = DATA_IN

# kanaly: kolor Wong + styl linii (rozroznialne takze w szarosci)
CHS = ["amp", "phase", "depol"]
NAME = {"amp": "amplitude damping", "phase": "phase damping", "depol": "depolarizing"}
CH_COL = {"amp": ORANGE, "phase": BLUE, "depol": GREEN}
CH_LS = {"amp": "-", "phase": "--", "depol": ":"}
CH_MK = {"amp": "o", "phase": "s", "depol": "^"}
# mapa gestosci: szarosci (hexbin), mapa wartosci: cividis (monotoniczna w luminancji)
CM_DENS = "Greys"
CM_VAL = "cividis"

# --- kontrakt jednolamowy -------------------------------------
# Kolor koduje WIELKOSC, nigdy kanal. Kanaly rozroznia pozycja panelu i tytul.
# Kolejnosc policzona pod deuteranopie: ORANGE/GREEN/SKY, min dE 10.3 (OKLab x100).
# BLUE wykluczony: zlewa sie z PINK (dE 1.2). Styl linii dubluje kolor dla druku szarego.
Q_COL = {"tersep": ORANGE, "tsr": GREEN, "tnr": SKY}
Q_LS  = {"tersep": "-",    "tsr": (0, (4, 2)), "tnr": (0, (1.2, 1.2))}
Q_LAB = {"tersep": r"$\mathrm{TER}^{\mathrm{sep}}$", "tsr": r"$\mathrm{TSR}$",
         "tnr": r"$\mathrm{TNR}$"}


def legend_below(fig, handles, labels, ncol=3, y=0.005):
    """Legenda zawsze pod figura, poziomo, bez ramki."""
    return fig.legend(handles, labels, loc="lower center", ncol=ncol,
                      bbox_to_anchor=(0.5, y), frameon=False,
                      handlelength=1.6, columnspacing=1.4, borderaxespad=0.0)


def cbar_right(fig, mappable, axes, label, pad=0.015, width=0.022):
    """Pasek skali zawsze po prawej, na pelna wysokosc bloku paneli."""
    import numpy as _np
    boxes = [a.get_position() for a in _np.atleast_1d(axes).ravel()]
    x1 = max(b.x1 for b in boxes); y0 = min(b.y0 for b in boxes); y1 = max(b.y1 for b in boxes)
    cax = fig.add_axes([x1 + pad, y0, width, y1 - y0])
    cb = fig.colorbar(mappable, cax=cax)
    cb.set_label(label, labelpad=3)
    cb.outline.set_linewidth(0.5)
    cb.ax.tick_params(labelsize=8, width=0.6, length=2.4)
    return cb



def apply():
    figstyle.apply()
    plt.rcParams.update({
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}\usepackage{bm}"
                               r"\usepackage{dsfont}\providecommand{\openone}{\mathds{1}}",
        "legend.fontsize": 7,          # >= 7 pt po wstawieniu w skali 1
        "pdf.fonttype": 42,
        "figure.dpi": 120,
    })


def black_text(fig):
    """All lettering in black."""
    import matplotlib.text
    for t in fig.findobj(matplotlib.text.Text): t.set_color("black")


def save(fig, name, **kw):
    """PDF do katalogu figs (+PNG podglad do build/), zaokraglone znaczniki osi."""
    os.makedirs(FIGS, exist_ok=True)
    cap_ticks(fig); black_text(fig)
    path = os.path.join(FIGS, name)
    dpi = kw.pop("dpi", 300)
    fig.savefig(path, bbox_inches="tight", dpi=dpi, **kw)
    _gs_subset(path)
    fig.savefig(os.path.join(D_DIR, "build", name[:-4] + ".png"), dpi=130, bbox_inches="tight", **kw)
    print("saved", path)
    return path


SCHEME = {"fixed": "fixed scheme", "theta": "output-adapted scheme"}


def scheme_tag(ax, kind="fixed", loc=(0.97, 0.03), **kw):
    """Maly szary znacznik schematu pomiarowego w rogu panelu."""
    kw.setdefault("fontsize", 7); kw.setdefault("color", "0.35")
    ha = "right" if loc[0] > 0.5 else "left"; va = "bottom" if loc[1] < 0.5 else "top"
    return ax.text(loc[0], loc[1], SCHEME.get(kind, kind), transform=ax.transAxes,
                   ha=ha, va=va, **kw)


def data_path(script):
    os.makedirs(DATA_OUT, exist_ok=True)
    return os.path.join(DATA_OUT, script + ".npz")


def hexbin_density(ax, x, y, gridsize=60, extent=None, cmap=CM_DENS, vmax_q=None, **kw):
    """chmura jako hexbin gestosci w log-skali (szarosci)."""
    import matplotlib.colors as mc
    kw.setdefault("linewidths", 0.15); kw.setdefault("edgecolors", "face")
    kw.setdefault("rasterized", True); kw.setdefault("mincnt", 1)
    return ax.hexbin(x, y, gridsize=gridsize, extent=extent, cmap=cmap,
                     norm=mc.LogNorm(), **kw)


def hexbin_value(ax, x, y, c, gridsize=60, extent=None, cmap=CM_VAL, vmin=None, vmax=None, **kw):
    """chmura jako hexbin: kolor = srednia wartosci c w komorce."""
    import numpy as np
    kw.setdefault("linewidths", 0.15); kw.setdefault("edgecolors", "face")
    kw.setdefault("rasterized", True); kw.setdefault("mincnt", 1)
    return ax.hexbin(x, y, C=c, reduce_C_function=np.mean, gridsize=gridsize, extent=extent,
                     cmap=cmap, vmin=vmin, vmax=vmax, **kw)


def _gs_subset(path):
    """Ghostscript: podzbiory fontow (Type 1C), kompresja bez zmiany rozdzielczosci rastrow."""
    import subprocess, shutil, tempfile
    tmp = path + ".gs.pdf"
    try:
        subprocess.run(["gs", "-sDEVICE=pdfwrite", "-dCompatibilityLevel=1.5", "-dPDFSETTINGS=/prepress",
                        "-dSubsetFonts=true", "-dCompressFonts=true", "-dDownsampleColorImages=false",
                        "-dDownsampleGrayImages=false", "-dAutoFilterColorImages=false",
                        "-dColorImageFilter=/FlateEncode", "-dNOPAUSE", "-dQUIET", "-dBATCH",
                        "-sOutputFile=" + tmp, path], check=True)
        shutil.move(tmp, path)
    except Exception as e:
        print("gs post-processing skipped:", e)
        if os.path.exists(tmp): os.remove(tmp)
