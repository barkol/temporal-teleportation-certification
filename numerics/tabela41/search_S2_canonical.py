"""Search S2: channel on which variant (i) (Bob = eigenbasis of E(rho)
+ canonical Fourier companion) has zero signalling, under the canonical
basis convention of bases.py."""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import core, search_nonunital as sn
t0 = time.time()
p, v = sn.search_S2(seed=2, tries=12)
np.save(os.path.join(HERE, "chan_S2_canonical_params.npy"), p)
ch = sn.chan_of(p); res = core.all_schemes(sn.RHO, ch)
out = dict(cost=float(v), inj=res["inj"], unital=bool(res["unital"]), bound=res["bound"],
           tnr_fixed=res["fixed"]["tnr"], tnr_i=res["adaptErho"]["tnr"], tnr_iii=res["adaptD"]["tnr"],
           sig_i=res["adaptErho"]["sig"], seconds=round(time.time() - t0))
json.dump(out, open(os.path.join(HERE, "search_S2_canonical_result.json"), "w"), indent=1)
print(json.dumps(out), flush=True)
