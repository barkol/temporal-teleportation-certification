"""Check 3: closed forms T = 2er/3 (depolarizing, phase damping, e = exp(-t)) and eq:T_amp (AD)
against the TNR linear program, on the grid r in {0.2, r*, 0.8, 1.0} x 200 times t in [0.01, 20], for all three families.
This is the check quoted in the paragraph after eq:rstar."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from asym import tnr_tight, rho
from ter_check import behavior, depol, phase, amp, Zb, Fb
s2 = np.sqrt(2); rstar = 9*(s2-1)/8
dev = {"depol": 0.0, "phase": 0.0, "amp": 0.0}; n = 0
for r in (0.2, rstar, 0.8, 1.0):
    for t in np.linspace(0.01, 20, 200):
        e = np.exp(-t); eta = np.exp(-t/2)
        for name, ch, Tc in (("depol", depol(e), 2*e*r/3), ("phase", phase(e), 2*e*r/3),
                             ("amp", amp(t), 2*r/9*((1+s2)*eta + eta**2 + (1-s2)*eta**3))):
            T = tnr_tight(behavior(rho(r), ch, [Zb, Fb], [Zb, Fb]))
            dev[name] = max(dev[name], abs(T - Tc)); n += 1
print("points:", n, " max deviation per family:", dev)
