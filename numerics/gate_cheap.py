"""Cheap gate before the expensive runs.

On the first 50 realizations of the sweep (same seed, same `realise`) for
d = 3 (and d = 2, 4) we check, through the SAME worker code that the sweep
uses (`fast_sweep._init` / `_work` in-process), that
  G1  TNR_theta >= 1/2 ||Theta||_1 - 1e-9                       (thm:multitime)
  G2  |1/2 ||Theta||_1 - 1/2 V_NSIT(lib.nsit_violation, rho-adapted pair)| < 1e-10
  G3  |half_V_NSIT (worker) - half_theta_norm (worker)| < 1e-10
  G4  |TNR (HiGHS LP) - TNR (cvxpy/MOSEK LP, lib.tnr)| < 1e-6, both schemes
  G5  ranges: 0-1e-9 <= TNR <= (d-1)/d + 1e-9, same for half norms
  G6  d = 3: closed-form lib.chan_amp == lib_dgen.chan_amp_d (expm) to 1e-10
      AFTER the level relabelling k -> 2-k (lib.py: |2> is the ground state,
      lib_dgen: |0> is; the two are the same physics with reversed labels)
If any check fails: exit code 1 and the report says STOP.
"""
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fast_sweep as FS       # noqa: E402
import bases as B             # noqa: E402
import lib as L3              # noqa: E402
import lib_dgen as LD         # noqa: E402

SEED, N, NCHECK = 20260916, 100000, 50


def run(d):
    FS._init(d, "central", SEED, N, 0, 0.02, 6.0, "canonical")
    F = B.fourier(d)
    stats = dict(d=d, n=NCHECK, g1_min_slack=np.inf, g2_max=0.0, g3_max=0.0, g4_max=0.0,
                 g5_ok=True, g6_max=0.0)
    for i in range(NCHECK):
        r = FS._work(i)
        rho, ch, t, lab = FS.realise(SEED, d, N, 0, 0.02, 6.0, i)
        assert np.allclose(rho, r["rho"]) and ch == r["channel"] and t == r["t"]
        sA = B.adapted_settings(rho, d, F)
        # G1
        stats["g1_min_slack"] = min(stats["g1_min_slack"], r["TNR_theta"] - r["half_theta_norm"])
        # G2: independent V_NSIT implementation from lib / lib_dgen
        if d == 3:
            v = L3.nsit_violation(rho, L3.CHANNELS[ch], t, sA)
        else:
            v = LD.nsit_violation_d(rho, LD.CHANNELS_D[ch], t, sA, d)
        stats["g2_max"] = max(stats["g2_max"], abs(0.5 * v - r["half_theta_norm"]))
        # G3
        stats["g3_max"] = max(stats["g3_max"], abs(r["half_V_NSIT"] - r["half_theta_norm"]))
        # G4: recompute behaviours and solve with the cvxpy/MOSEK LP of lib.py
        ap = FS._G["apply"]
        asm = [[ap(ch, P @ rho @ P, t) for P in sA[x]] for x in range(2)]
        Theta = ap(ch, rho - np.eye(d) / d, t)
        sB = B.theta_settings(Theta, d, F)
        for settB, key in ((sA, "TNR_fixed"), (sB, "TNR_theta")):
            P = FS.behaviour_from_asm(asm, settB, d)
            tn_cvx = L3.tnr(P)
            stats["g4_max"] = max(stats["g4_max"], abs(tn_cvx - r[key]))
        # G5
        hi = (d - 1) / d + 1e-9
        for key in ("TNR_fixed", "TNR_theta", "half_V_NSIT", "half_theta_norm", "half_backaction_before"):
            if not (-1e-9 <= r[key] <= hi):
                stats["g5_ok"] = False; stats.setdefault("g5_fail", []).append((i, key, r[key]))
        # G6
        if d == 3:
            X = rho - np.eye(3) / 3
            Pr = np.eye(3)[::-1].astype(complex)          # k -> 2-k
            stats["g6_max"] = max(stats["g6_max"], float(np.abs(
                L3.chan_amp(X, t, 1.0) - Pr @ LD.chan_amp_d(Pr @ X @ Pr, t, 1.0, 3) @ Pr).max()))
    stats["pass"] = bool(stats["g1_min_slack"] >= -1e-9 and stats["g2_max"] < 1e-10 and
                         stats["g3_max"] < 1e-10 and stats["g4_max"] < 1e-6 and
                         stats["g5_ok"] and stats["g6_max"] < 1e-10)
    return stats


if __name__ == "__main__":
    res = [run(d) for d in (3, 2, 4)]
    for r in res:
        r["g1_min_slack"] = float(r["g1_min_slack"])
    print(json.dumps(res, indent=1, default=float))
    json.dump(res, open(os.path.join(HERE, "gate_cheap_result.json"), "w"), indent=1, default=float)
    ok = all(r["pass"] for r in res)
    print("GATE", "PASS" if ok else "FAIL -> STOP")
    sys.exit(0 if ok else 1)
