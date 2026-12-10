"""Extremal-probe equality as a theorem.
M(E) := max over pure states psi of (1/2)||E(psi - I/d)||_1  (= max over
orthonormal bases of the lem:cap quantity).  Claim:  for psi* attaining M(E),
Alice = canonical pair adapted to psi*, Bob = Theta-adapted,
      M(E) <= TNR <= TSR <= M(E),   hence all equal.
Verified against an independent maximisation over pure states."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from scipy.optimize import minimize
from tnr_lib import *

here = os.path.dirname(__file__)
log = log_setup(os.path.join(here, "s8_extremal.log"))
out = {"rows": []}
worst = {"TNR_vs_M": 0, "TSR_vs_M": 0, "M_global_minus_M_comp": 0}
for d in (2, 3, 4):
    t2 = TNR(2, 2, d, d)
    Fd = fourier(d)
    rng = np.random.default_rng([20260916, 8, d])
    chans = [("id", identity_channel(d)), ("depol0.6", depol(d, 0.6)), ("phase0.4", phase_damp(d, 0.4)),
             ("ampc0.5", amp_cascade(d, 0.5)), ("ampc0.2", amp_cascade(d, 0.2))]
    for r in (1, 2, d * d):
        chans.append((f"rand{r}", rand_channel(d, rng, r)))
    chans.append(("mixU", rand_unital(d, rng, 3)))
    for cname, E in chans:
        def neg(th):
            v = unitary_from_params(th, d)[:, 0:1]
            return -half_trace_norm(E(v @ v.conj().T - np.eye(d) / d))
        bestv, bestth = 0, None
        for s in range(10):
            r = minimize(neg, rng.normal(size=d * d), method="Nelder-Mead",
                         options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-13})
            if -r.fun > bestv:
                bestv, bestth = -r.fun, r.x
        M = bestv
        v = unitary_from_params(bestth, d)[:, 0:1]
        psi = v @ v.conj().T
        Alice = canonical_alice(psi)
        W, _ = eig_basis(theta_op(psi, E))
        tnr = t2(behavior(psi, E, Alice, [W, W @ Fd]))
        tsr = tsr_sdp(assemblage(psi, E, Alice))
        Mcomp = max(half_trace_norm(E(np.diag([1.0 if i == k else 0 for i in range(d)]).astype(complex) - np.eye(d) / d)) for k in range(d))
        rec = {"d": d, "channel": cname, "M_global": M, "M_comp": Mcomp, "TNR": tnr, "TSR": tsr,
               "cap": (d - 1) / d, "dTNR": tnr - M, "dTSR": tsr - M}
        out["rows"].append(rec)
        worst["TNR_vs_M"] = max(worst["TNR_vs_M"], abs(tnr - M))
        worst["TSR_vs_M"] = max(worst["TSR_vs_M"], abs(tsr - M))
        worst["M_global_minus_M_comp"] = max(worst["M_global_minus_M_comp"], M - Mcomp)
        log.info("d=%d %-9s M=%.6f (comp-basis %.6f) TNR=%.6f (%+.1e) TSR=%.6f (%+.1e) cap=%.3f",
                 d, cname, M, Mcomp, tnr, tnr - M, tsr, tsr - M, (d - 1) / d)
out["worst"] = worst
log.info("worst: |TNR-M| %.2e  |TSR-M| %.2e  max(M_global - M_comp) %.4f", worst["TNR_vs_M"], worst["TSR_vs_M"], worst["M_global_minus_M_comp"])
save_json(os.path.join(here, "s8_extremal.json"), out)
