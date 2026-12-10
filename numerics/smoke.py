"""Quick sanity check that the SDPs and the channel models give finite,
hierarchy-consistent values on a few canonical points."""

import numpy as np
import time
from lib import (K, CHANNELS, qutrit_mubs, make_pdo, assemblage, behaviour,
                 nsit_violation, ter, tsr, tnr, coherence_l1, coherence_relent,
                 random_pure, random_mixed)

settings = qutrit_mubs(2)

cases = [
    ("|0><0|", np.diag([1.0, 0, 0]).astype(complex)),
    ("|+>", (lambda: (np.ones((3, 3), complex) / 3))()),
    ("I/3", np.eye(3, dtype=complex) / 3),
]

for name, rho in cases:
    rho = (rho + rho.conj().T) / 2
    print(f"\n=== rho = {name} ===")
    print(f"  C_l1   = {coherence_l1(rho):.4f}")
    print(f"  C_rel  = {coherence_relent(rho):.4f}")
    for chan_name in ("amp", "phase", "depol"):
        chan = CHANNELS[chan_name]
        for t in (0.5,):
            t0 = time.time()
            R = make_pdo(rho, chan, t)
            asm = assemblage(rho, chan, t, settings)
            P = behaviour(rho, chan, t, settings, settings)
            v = nsit_violation(rho, chan, t, settings)
            tte = ter(R)
            tts = tsr(asm, settings)
            ttn = tnr(P)
            dt = time.time() - t0
            print(f"  {chan_name:5s} t={t:.2f}: TER={tte:.4f}  TSR={tts:.4f}  TNR={ttn:.4f}  V_NSIT={v:.4f}  ({dt:.2f}s)")
