"""Result gate and summary statistics for the central sweeps.

For every data/central_*.npz:
  * ranges  0 <= TNR_* <= (d-1)/d,  0 <= half_* <= (d-1)/d        (tolerance 1e-9)
  * min slack  TNR_theta - half_V_NSIT  >= -1e-9,  fraction of violations
  * fraction with TNR_fixed < half_V_NSIT  (the apparent counterexample to the bound)
  * distribution of both differences (quantiles), per channel class
  * |half_V_NSIT - half_theta_norm| and |half_V_NSIT - half_V_monitor| maxima
  * hier files: hierarchy TNR_theta <= TSR <= TER_ppt (tolerance 1e-6)
Writes data/gate_result.json and data/gate_result.md; exit 1 if any gate fails.
"""
import os, sys, json, glob, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(os.path.dirname(HERE), "data")
TOL = 1e-9
Q = (0, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1)


def qdict(x):
    return {f"q{int(q*100):02d}": float(v) for q, v in zip(Q, np.quantile(x, Q))}


def analyse(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    d = meta["d"]; hi = (d - 1) / d
    tn_t, tn_f = z["TNR_theta"], z["TNR_fixed"]
    hv, ht, hm, hb = z["half_V_NSIT"], z["half_theta_norm"], z["half_V_monitor"], z["half_backaction_before"]
    ch, lab = z["channel"], z["label"]
    fin = np.isfinite(tn_t) & np.isfinite(tn_f)
    r = dict(file=os.path.basename(path), mtime=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(os.path.getmtime(path))),
             d=d, N=meta["N"], rows=int(len(tn_t)), n_finite=int(fin.sum()), n_nan=int((~fin).sum()),
             code_hash=meta["code_hash"], seed=meta["seed"])
    rng_ok = True
    for k, v in (("TNR_theta", tn_t), ("TNR_fixed", tn_f), ("half_V_NSIT", hv), ("half_theta_norm", ht),
                 ("half_backaction_before", hb)):
        vv = v[np.isfinite(v)]
        r[f"range_{k}"] = [float(vv.min()), float(vv.max())]
        rng_ok &= bool(vv.min() >= -TOL and vv.max() <= hi + TOL)
    r["range_ok"] = rng_ok
    s_t = (tn_t - hv)[fin]; s_f = (tn_f - hv)[fin]
    r["min_slack_theta"] = float(s_t.min()); r["max_slack_theta"] = float(s_t.max())
    r["frac_violation_theta"] = float(np.mean(s_t < -TOL)); r["n_violation_theta"] = int(np.sum(s_t < -TOL))
    r["frac_saturated_theta_1e-9"] = float(np.mean(np.abs(s_t) < 1e-9))
    r["frac_saturated_theta_1e-6"] = float(np.mean(np.abs(s_t) < 1e-6))
    r["quantiles_slack_theta"] = qdict(s_t)
    r["frac_fixed_below_halfV"] = float(np.mean(s_f < -TOL)); r["n_fixed_below_halfV"] = int(np.sum(s_f < -TOL))
    r["min_slack_fixed"] = float(s_f.min()); r["max_slack_fixed"] = float(s_f.max())
    r["quantiles_slack_fixed"] = qdict(s_f)
    r["max_abs_halfV_minus_halfTheta"] = float(np.abs(hv - ht).max())
    r["max_abs_halfV_minus_halfMonitor"] = float(np.abs(hv - hm).max())
    r["frac_halfV_below_halfBackactionBefore"] = float(np.mean(hv <= hb + 1e-12))
    r["max_halfV_minus_halfBackactionBefore"] = float((hv - hb).max())
    r["per_channel"] = {}
    for c in np.unique(ch):
        m = fin & (ch == c)
        r["per_channel"][str(c)] = dict(n=int(m.sum()), min_slack_theta=float((tn_t - hv)[m].min()),
                                        frac_fixed_below_halfV=float(np.mean((tn_f - hv)[m] < -TOL)),
                                        median_slack_fixed=float(np.median((tn_f - hv)[m])))
    r["per_label"] = {}
    for c in np.unique(lab):
        m = fin & (lab == c)
        r["per_label"][str(c)] = dict(n=int(m.sum()), min_slack_theta=float((tn_t - hv)[m].min()),
                                      frac_fixed_below_halfV=float(np.mean((tn_f - hv)[m] < -TOL)),
                                      max_TNR_theta=float(tn_t[m].max()))
    ok = rng_ok and r["min_slack_theta"] >= -TOL and r["max_abs_halfV_minus_halfTheta"] < 1e-10
    if "TSR" in z.files:
        ts, te = z["TSR"], z["TER_ppt"]
        f2 = fin & np.isfinite(ts) & np.isfinite(te)
        r["hier_n"] = int(f2.sum()); r["hier_n_nan"] = int((~f2).sum())
        r["min_TSR_minus_TNR_theta"] = float((ts - tn_t)[f2].min())
        r["min_TSR_minus_TNR_fixed"] = float((ts - tn_f)[f2].min())
        r["min_TER_minus_TSR"] = float((te - ts)[f2].min())
        r["n_TSR_lt_TNR_theta_1e-6"] = int(np.sum((ts - tn_t)[f2] < -1e-6))
        r["n_TER_lt_TSR_1e-6"] = int(np.sum((te - ts)[f2] < -1e-6))
        r["frac_TER_lt_TSR"] = float(np.mean((te - ts)[f2] < -1e-6))
        r["frac_TSR_eq_TNR_theta_1e-6"] = float(np.mean(np.abs(ts - tn_t)[f2] < 1e-6))
        r["max_abs_TSR_minus_halfV"] = float(np.abs(ts - hv)[f2].max())
        r["frac_TSR_gt_halfV_1e-6"] = float(np.mean((ts - hv)[f2] > 1e-6))
        ok = ok and r["n_TSR_lt_TNR_theta_1e-6"] == 0
    r["gate_pass"] = bool(ok)
    return r


def main():
    files = sorted(glob.glob(os.path.join(DATA, "central_*.npz")))
    res = [analyse(f) for f in files]
    json.dump(res, open(os.path.join(DATA, "gate_result.json"), "w"), indent=1)
    lines = ["| plik | d | n | min(TNR_θ − ½V) | naruszenia | nasycenie |TNR_θ−½V|<1e-6 | TNR_fixed < ½V | min(TNR_fixed − ½V) | max|½V−½‖Θ‖₁| | zakres OK | bramka |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        lines.append(f"| {r['file']} | {r['d']} | {r['n_finite']} | {r['min_slack_theta']:.2e} | {r['n_violation_theta']} ({100*r['frac_violation_theta']:.3f}%) | "
                     f"{100*r['frac_saturated_theta_1e-6']:.2f}% | {100*r['frac_fixed_below_halfV']:.2f}% | {r['min_slack_fixed']:.3f} | "
                     f"{r['max_abs_halfV_minus_halfTheta']:.1e} | {r['range_ok']} | {'PASS' if r['gate_pass'] else 'FAIL'} |")
    md = "\n".join(lines)
    open(os.path.join(DATA, "gate_result.md"), "w").write(md + "\n")
    print(md)
    print(json.dumps(res, indent=1))
    ok = all(r["gate_pass"] for r in res)
    print("RESULT GATE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
