"""Channel-class table: TNR under the fixed vs the output-adapted schemes.

rho = diag(0.5,0.3,0.2), d=3 throughout (d=4,5 spot checks at the end).
Checkpointed: results appended to table.json after every row.
"""
import json, os, sys
import numpy as np
import core
from nonunital_exact import E as E_nonunital

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "tabela_41_klas.json")
d = 3
RHO = np.diag([0.5, 0.3, 0.2]).astype(complex)


def row(name, chan, rho=RHO):
    r = core.all_schemes(rho, chan)
    dv = rho.shape[0]
    Erho = chan(rho)
    out_dev = float(np.abs(np.linalg.eigvalsh((Erho + Erho.conj().T) / 2 - np.eye(dv) / dv)).sum())
    return dict(name=name, d=dv, inj=r["inj"], unital=bool(r["unital"]),
                tnr_fixed=r["fixed"]["tnr"], tnr_i=r["adaptErho"]["tnr"],
                tnr_iii=r["adaptD"]["tnr"], bound=r["bound"],
                sig_iii=r["adaptD"]["sig"],
                Dnorm=2 * r["bound"], out_dev=out_dev,
                slack_iii=r["adaptD"]["tnr"] - r["bound"])


def main():
    rows = []
    done = set()
    if os.path.exists(OUT):
        rows = json.load(open(OUT))
        done = {r["name"] for r in rows}

    def add(name, chan, rho=RHO):
        if name in done:
            return
        rows.append(row(name, chan, rho))
        json.dump(rows, open(OUT, "w"), indent=1)          # checkpoint each row
        print("  done:", name, flush=True)

    rng = np.random.default_rng(7)
    U_adv = np.load(os.path.join(HERE, "U_adv.npy"))

    # --- unitary family
    add("identity", core.chan_identity(3))
    Ug, _ = np.linalg.qr(rng.standard_normal((3, 3)) + 1j * rng.standard_normal((3, 3)))
    add("unitary (generic)", core.chan_unitary(Ug))
    add("unitary (ADVERSARIAL)", core.chan_unitary(U_adv))

    # --- depolarizing
    for e in (0.9, 0.7, 0.5, 0.3, 0.1, 0.01, 0.0):
        add("depolarizing e=%.2f" % e, core.chan_depol(3, e))
    # adversarial unitary composed with depolarizing
    add("adv-U + depol e=0.5",
        lambda r, U=U_adv: core.chan_depol(3, 0.5)(U @ r @ U.conj().T))

    # --- phase damping (unital)
    for e in (0.9, 0.5, 0.1, 0.0):
        add("phase damping e=%.2f" % e, core.chan_phase(3, e))

    # --- amplitude damping (NON-unital)
    for g in (0.1, 0.3, 0.5, 0.8, 0.99, 1.0):
        add("amp damping g=%.2f" % g,
            core.kraus_channel(core.amp_damp_qutrit_kraus(g)))
    add("adv-U + amp damp g=0.3",
        lambda r, U=U_adv: core.kraus_channel(core.amp_damp_qutrit_kraus(0.3))(U @ r @ U.conj().T))

    # --- the exact non-unital witness with E(rho)=I/3
    add("NONUNITAL E(rho)=I/3", E_nonunital)
    add("adv-U + NONUNITAL E(rho)=I/3",
        lambda r, U=U_adv: E_nonunital(U @ r @ U.conj().T))

    # --- variant-(i)-defeating channel from the search, run under the canonical
    # basis convention (search_S2_canonical.py); the tabulated channel is
    # chan_S2_canonical_params.npy.
    if os.path.exists(os.path.join(HERE, "chan_S2_canonical_params.npy")):
        import search_nonunital as sn
        add("search: defeats variant (i)", sn.chan_of(np.load(os.path.join(HERE, "chan_S2_canonical_params.npy"))))

    # --- random injective CPTP
    for i in range(8):
        Ks = core.random_cptp(3, rng, n_kraus=3)
        add("random CPTP #%d" % i, core.kraus_channel(Ks))

    # --- higher d spot checks
    for dv in (4, 5):
        p = np.arange(1, dv + 1, dtype=float); p = p / p.sum()
        rho = np.diag(p).astype(complex)
        add("d=%d identity" % dv, core.chan_identity(dv), rho)
        add("d=%d depol e=0.5" % dv, core.chan_depol(dv, 0.5), rho)
        add("d=%d amp damp g=0.3" % dv,
            core.kraus_channel(core.amp_damp_generic(dv, 0.3)), rho)
        Kr = core.random_cptp(dv, rng, n_kraus=3)
        add("d=%d random CPTP" % dv, core.kraus_channel(Kr), rho)

    # ---- print
    hdr = ("%-30s %2s %8s %6s | %10s %10s %10s | %10s %9s" %
           ("channel", "d", "inj", "unital", "TNR fixed", "TNR (i)", "TNR (iii)",
            "bound", "||E(r)-I/d||"))
    print("\n" + hdr); print("-" * len(hdr))
    for r in rows:
        print("%-30s %2d %8.2e %6s | %10.6f %10.6f %10.6f | %10.6f %9.4f" %
              (r["name"], r["d"], r["inj"], "yes" if r["unital"] else "NO",
               r["tnr_fixed"], r["tnr_i"], r["tnr_iii"], r["bound"], r["out_dev"]))

    # ---- check of the theorem
    print("\nAUDIT")
    bad = [r for r in rows if r["inj"] > 1e-9 and r["tnr_iii"] <= 1e-9]
    print("  injective channels with TNR(iii) = 0 :", len(bad), [b["name"] for b in bad])
    viol = [r for r in rows if r["tnr_iii"] < r["bound"] - 1e-6]
    print("  rows violating TNR(iii) >= bound     :", len(viol), [v["name"] for v in viol])
    tight = [r for r in rows if abs(r["tnr_iii"] - r["bound"]) < 1e-6]
    print("  rows where bound is SATURATED        : %d / %d" % (len(tight), len(rows)))
    nonzero_inj = [r for r in rows if r["inj"] <= 1e-9]
    print("  non-injective rows                   :",
          [(n["name"], round(n["tnr_iii"], 8)) for n in nonzero_inj])
    fixfail = [r for r in rows if r["tnr_fixed"] <= 1e-9 < r["tnr_iii"]]
    print("  fixed FAILS but adapted (iii) works  :", [f["name"] for f in fixfail])
    ifail = [r for r in rows if r["tnr_i"] < r["tnr_iii"] - 1e-6]
    print("  variant (i) strictly worse than (iii):", [f["name"] for f in ifail])


if __name__ == "__main__":
    main()
