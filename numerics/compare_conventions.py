"""TNR of the fixed-scheme d = 3 sweep under the two rules for the measurement bases.

Input: two outputs of fast_sweep_published.py for the same seed and N,
  --convention raw        eigenvectors as returned by numpy.linalg.eigh
  --convention canonical  rule of bases.py
Output: data/conventions_d3.json with the fraction of configurations whose TNR
changes, the largest change and a comparison of the zero sets.

Usage: python compare_conventions.py RAW.npz CANONICAL.npz [OUT.json]
"""
import sys, os, json
import numpy as np

def main(raw, canon, out):
    r = np.load(raw, allow_pickle=True); c = np.load(canon, allow_pickle=True)
    assert np.allclose(r["t"], c["t"]) and (r["channel"] == c["channel"]).all(), "different configurations"
    d = np.abs(c["TNR"] - r["TNR"])
    zero = lambda X: set(np.where(X["TNR"] < 1e-9)[0].tolist())
    res = {"n": int(len(d)),
           "fraction_changed_gt_1e-9": float((d > 1e-9).mean()),
           "fraction_changed_gt_1e-6": float((d > 1e-6).mean()),
           "fraction_changed_gt_1e-3": float((d > 1e-3).mean()),
           "max_abs_change": float(d.max()),
           "zero_set_equal": zero(r) == zero(c),
           "per_channel": {str(ch): {"fraction_changed_gt_1e-6": float((d[r["channel"] == ch] > 1e-6).mean()),
                                     "max_abs_change": float(d[r["channel"] == ch].max())}
                           for ch in np.unique(r["channel"])}}
    json.dump(res, open(out, "w"), indent=1); print(json.dumps(res, indent=1))

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "data", "conventions_d3.json"))
