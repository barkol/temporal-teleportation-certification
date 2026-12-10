"""Check 2: phase damping commutes with the AD cascade; p of their composition; depolarizing step scales p by e."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from ter_check import depol, phase, amp, p_of, d
rng = np.random.default_rng(7)
X = rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3)); X = X + X.conj().T
for t, e in ((0.3, 0.2), (1.1, 0.7), (4.0, 0.5)):
    A, Ph = amp(t), phase(e); eta = np.exp(-t/2)
    comm = np.abs(Ph(A(X)) - A(Ph(X))).max()
    p_ad = eta*(2+3*eta+2*eta**2+eta**3)/8
    p_formula = e*p_ad + (1-e)*eta**2*(1+eta**2)/8
    p_num = p_of(lambda s: Ph(A(s)))
    D = depol(e)
    print(f"t={t} e={e}: |[Ph,AD]|={comm:.1e}  p(Ph.AD) num={p_num:.6f} formula={p_formula:.6f}  "
          f"p(D.AD)/p(AD)={p_of(lambda s: D(A(s)))/p_of(A):.6f}  p(AD.D)/p(AD)={p_of(lambda s: A(D(s)))/p_of(A):.6f}")
