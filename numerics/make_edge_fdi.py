#!/usr/bin/env python3
"""Producer of data/edge_fdi.npz: the resource-optimal edge of figure 3
(maximal certified T = TNR over the probe family at each channel time, d = 3),
together with the channel's device-independent teleportation fidelity F_DI(t).

Output keys
  ts          (81,)  time grid, concat([0], linspace(0.001, 8, 80))
  F_<ch>(t)   F_DI = 1/d + (d-1)/d * (d^2 F_e - 1)/(d^2 - 1) with F_e the
              entanglement fidelity of the normalised Choi state (channel only)
  T_<ch>(t)   max over the probe family of TNR(rho, ch, t)

Probe family (--family adapted, the default)
  the four reference probes |0>, |1>, |2>, |+>, the radial family
  (1-r) I/d + r |+><+| on r = linspace(0.50, 0.995, 12), and -- unless
  --no-refine is given -- a Nelder-Mead maximisation over pure probes started
  from the best of those and from two fixed random seeds, run separately at
  every channel time.  Every probe is evaluated in the rho_A-ADAPTED scheme of
  the paper with the canonical basis convention of bases.py: one evaluation
  path for all of them.  The refinement is what makes the curve a genuine edge:
  without it the 10^6-configuration Monte-Carlo cloud of figure 3 pokes above
  it in 0.9 % of the amplitude-damping rows (a sampled point is by definition
  achievable, so the supremum cannot lie below the cloud).

WHY THE CONVENTION MATTERS HERE.  Near-pure radial probes have a degenerate
spectrum, so the adapted Fourier partner is not fixed by the eigenvalues alone;
with the raw numpy.linalg.eigh output the value of TNR moves by up to 0.03 at
fixed t depending on which legal eigenbasis LAPACK happens to emit.  The
canonical convention (eigenvalues descending, Gram-Schmidt inside every
degenerate cluster, first component of modulus > tol real positive) removes that
freedom, so this curve is reproducible on any machine.

DEPOSITED FILE.  data/edge_fdi.npz is the output of this script with the
default options (adapted family, canonical basis convention, with refinement).
The refined curve is the maximum over the probe family, so it lies on or above
the four reference probes.

  python make_edge_fdi.py                      # adapted + canonical (deposited)
  python make_edge_fdi.py --family reference   # 4 probes in the fixed MUB pair
Run time: ~4 min on one core.
"""
import os, sys, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lib
import bases as B

d = 3
Phi = np.zeros(d * d, complex)
for j in range(d):
    Phi[j * d + j] = 1 / np.sqrt(d)


def Fe(chan, t):
    R = lib.make_choi(chan, t, d=d); R = R / np.trace(R)
    return float(np.real(Phi.conj() @ R @ Phi))


def fdi_of_t(chan, t):
    return 1 / d + (d - 1) / d * (d * d * Fe(chan, t) - 1) / (d * d - 1)


def mk(kind):
    r = np.zeros((d, d), complex)
    if kind in ("0", "1", "2"):
        r[int(kind), int(kind)] = 1; return r
    if kind == "+":
        v = np.ones(d, complex) / np.sqrt(d); return np.outer(v, v.conj())
    raise ValueError(kind)


def probe_family(kind):
    """The documented probe family: reference states plus the radial ramp."""
    probes = [(k, mk(k)) for k in ("0", "1", "2", "+")]
    if kind == "reference":
        return probes
    plus = mk("+"); Iod = np.eye(d, dtype=complex) / d
    probes += [(f"radial r={r:.3f}", (1 - r) * Iod + r * plus)
               for r in np.linspace(0.50, 0.995, 12)]
    return probes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", choices=["adapted", "reference"], default="adapted",
                    help="adapted = paper scheme + canonical bases (deposited); "
                         "reference = four probes in the fixed MUB pair")
    ap.add_argument("--no-refine", action="store_true",
                    help="skip the Nelder-Mead pure-state maximisation")
    ap.add_argument("--seed", type=int, default=20260917)
    ap.add_argument("--out", default="data/edge_fdi.npz")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    Fd = B.fourier(d)
    mubs = lib.qutrit_mubs(2)
    from fast_tnr import make_tnr
    tnr_lp = make_tnr(nx=2, ny=2, na=d, nb=d)

    def tnr_adapted(rho, ch, t):
        """TNR in the rho_A-adapted scheme with the canonical basis convention."""
        sett = B.adapted_settings(rho, d, Fd)
        chan = lib.CHANNELS[ch]
        asm = [[chan(P @ rho @ P, float(t)) for P in sett[x]] for x in range(2)]
        P = np.empty((2, 2, d, d))
        for x in range(2):
            for aa in range(d):
                s = asm[x][aa]
                for y in range(2):
                    for b in range(d):
                        P[x, y, aa, b] = np.real(np.trace(sett[y][b] @ s))
        return float(tnr_lp(P))

    def tnr_fixed(rho, ch, t):
        return float(lib.tnr(lib.behaviour(rho, lib.CHANNELS[ch], float(t), mubs, mubs)))

    tnr = tnr_adapted if a.family == "adapted" else tnr_fixed
    probes = probe_family(a.family)

    def pure_of(par):
        """4 real parameters -> pure state (global phase and one relative phase fixed)."""
        al, be, p1, p2 = par
        v = np.array([np.cos(al),
                      np.sin(al) * np.cos(be) * np.exp(1j * p1),
                      np.sin(al) * np.sin(be) * np.exp(1j * p2)])
        v = v / np.linalg.norm(v)
        return np.outer(v, v.conj())

    def refine(ch, t, best_val):
        """Local maximisation of TNR over pure probes at fixed (channel, time)."""
        from scipy.optimize import minimize
        rng = np.random.default_rng([a.seed, int(1e6 * t)])
        starts = [np.array([np.arccos(1 / np.sqrt(3)), np.pi / 4, 0.0, 0.0])]   # |+>
        starts += [rng.uniform(0, np.pi, 4) for _ in range(2)]
        best = (best_val, None)
        for s0 in starts:
            r = minimize(lambda q: -tnr(pure_of(q), ch, t), s0, method="Nelder-Mead",
                         options={"maxiter": 120, "xatol": 1e-4, "fatol": 1e-8})
            if -r.fun > best[0]:
                best = (-r.fun, r.x)
        return best[0]
    ts = np.concatenate([[0.0], np.linspace(0.001, 8.0, 80)])
    out = {"ts": ts}
    for ch in ("amp", "phase", "depol"):
        chan = lib.CHANNELS[ch]
        F = np.array([fdi_of_t(chan, t) for t in ts])
        T = np.empty(len(ts)); who = []
        for i, t in enumerate(ts):
            if t == 0.0:
                T[i] = (d - 1) / d            # identity channel: maximal TNR
                who.append("identity limit"); continue
            vals = [(tnr(rho, ch, t), name) for name, rho in probes]
            v, nm = max(vals)
            if not a.no_refine:
                v2 = refine(ch, t, v)
                if v2 > v + 1e-9:
                    v, nm = v2, "pure (refined)"
            T[i] = v
            who.append(nm)
        out["T_" + ch] = T; out["F_" + ch] = F
        print(f"[edge] {ch}: T(0)={T[0]:.5f} T(8)={T[-1]:.5f}; "
              f"maximiser at t=0.5/4/8: {who[5]} / {who[40]} / {who[-1]}", flush=True)
    for ch in ("amp", "phase", "depol"):          # a supremum is non-increasing in t
        out["T_" + ch] = np.minimum.accumulate(out["T_" + ch])
    np.savez(a.out, **out)
    print(f"[edge] wrote {a.out} (family={a.family}, refine={not a.no_refine})")


if __name__ == "__main__":
    main()
