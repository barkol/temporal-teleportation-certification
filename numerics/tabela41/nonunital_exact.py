"""EXACT analytic witness for the non-unitality question.

Channel   E(s) = (2/3) s + (1/3) tr[s] * tau ,  tau = 1 - 2 rho = diag(0,0.4,0.6)
with rho = diag(0.5,0.3,0.2), d=3.

  * CPTP: convex mixture of the identity and the replacer s -> tr[s] tau.
  * NON-unital: E(I/3) = diag(2/9+0, 2/9+2/15, 2/9+1/5) != I/3.
  * INJECTIVE: on traceless X, E(X) = (2/3) X; on the trace part it is 1-1 too.
  * E(rho) = (2/3)rho + (1/3)(1 - 2rho) = I/3   EXACTLY.

So the "output deviation from the maximally mixed state" E(rho) - I/d is ZERO,
while D = E(rho - I/d) = (2/3)(rho - I/3) != 0.  Whatever TNR does here decides
which of the two quantities drives it.
"""
import numpy as np
import core

d = 3
RHO = np.diag([0.5, 0.3, 0.2]).astype(complex)
TAU = np.eye(3) - 2 * RHO


def E(s):
    return (2 / 3) * s + (1 / 3) * np.trace(s) * TAU


if __name__ == "__main__":
    np.set_printoptions(precision=8, suppress=True, linewidth=140)
    print("tau =", np.real(np.diag(TAU)), " (state:", np.all(np.linalg.eigvalsh(TAU) > -1e-12),
          ", trace", np.real(np.trace(TAU)), ")")
    print("E(rho)          =", np.real(np.diag(E(RHO))))
    print("|| E(rho) - I/3 ||_1 = %.3e   <-- OUTPUT deviation from I/d vanishes" %
          np.abs(np.linalg.eigvalsh(E(RHO) - np.eye(3) / 3)).sum())
    print("E(I/3)          =", np.real(np.diag(E(np.eye(3) / 3))), " unital:", core.is_unital(E, 3))
    print("injectivity     = %.6f" % core.injectivity(E, 3))
    D = core.D_backaction(RHO, E)
    print("D = E(rho-I/3)  =", np.real(np.diag(D)), "  ||D||_1 = %.8f (exact 2/9 = %.8f)"
          % (np.abs(np.linalg.eigvalsh(D)).sum(), 2 / 9))

    res = core.all_schemes(RHO, E)
    print()
    print("lower bound ||D||_1 / 2 = %.8f   (exact 1/9 = %.8f)" % (res["bound"], 1 / 9))
    for k, lab in [("fixed", "fixed        "), ("adaptErho", "adapt (i)    "),
                   ("adaptD", "adapt (iii)  ")]:
        print("  %s TNR = %.8f   signalling = %.8f" % (lab, res[k]["tnr"], res[k]["sig"]))

    # same channel preceded by the adversarial unitary -> defeats the fixed scheme
    U = np.load("U_adv.npy")
    Eadv = lambda s: E(U @ s @ U.conj().T)
    print()
    print("--- adversarial unitary THEN the non-unital channel ---")
    r2 = core.all_schemes(RHO, Eadv)
    print("injectivity = %.6f  unital = %s  bound = %.8f" % (r2["inj"], r2["unital"], r2["bound"]))
    for k, lab in [("fixed", "fixed        "), ("adaptErho", "adapt (i)    "),
                   ("adaptD", "adapt (iii)  ")]:
        print("  %s TNR = %.8f   signalling = %.8f" % (lab, r2[k]["tnr"], r2[k]["sig"]))
