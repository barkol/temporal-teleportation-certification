"""Reconstruct the adversarial unitary of the manuscript (d=3).

Requirement: M = U (rho - I/d) U^dag must have vanishing diagonal in BOTH
adapted bases, Z (eigenbasis of rho) and F (its Fourier MUB).

Analytic reduction for d=3.  <+_k|M|+_k> = (1/3) sum_{j,l} M_{jl} w^{k(l-j)}.
If diag(M)=0 this is (2/3) Re(S1 w^k) with S1 = M_{01}+M_{12}+M_{20}.
Vanishing for k=0,1,2  <=>  S1 = 0.
So the adversarial condition is exactly

        M_jj = 0  (j=0,1,2)   and   M_01 + M_12 + M_20 = 0 .
"""
import numpy as np
from scipy.optimize import minimize
import core

GELL = None

def su3_from_params(p):
    """U = expm(i H), H Hermitian traceless from 8 real params."""
    from scipy.linalg import expm
    H = np.zeros((3, 3), complex)
    idx = [(0, 1), (0, 2), (1, 2)]
    for n, (i, j) in enumerate(idx):
        H[i, j] += p[2 * n] + 1j * p[2 * n + 1]
        H[j, i] += p[2 * n] - 1j * p[2 * n + 1]
    H[0, 0] = p[6]; H[1, 1] = p[7]; H[2, 2] = -p[6] - p[7]
    return expm(1j * H)


def cost(p, D0, F):
    U = su3_from_params(p)
    M = U @ D0 @ U.conj().T
    c1 = np.abs(np.diag(M)) ** 2
    c2 = np.abs(np.diag(F.conj().T @ M @ F)) ** 2
    return float(c1.sum() + c2.sum())


def find_adversarial(rho, seed=0):
    d = rho.shape[0]
    D0 = rho - np.eye(d) / d
    F = core.fourier_basis(d)
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(200):
        p0 = rng.standard_normal(8)
        r = minimize(cost, p0, args=(D0, F), method="BFGS",
                     options=dict(maxiter=4000, gtol=1e-14))
        if best is None or r.fun < best.fun:
            best = r
        if best.fun < 1e-24:
            break
    return su3_from_params(best.x), best.fun


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True, linewidth=140)
    rho = np.diag([0.5, 0.3, 0.2]).astype(complex)
    U, resid = find_adversarial(rho)
    D0 = rho - np.eye(3) / 3
    M = U @ D0 @ U.conj().T
    F = core.fourier_basis(3)
    print("residual of adversarial condition:", resid)
    print("U =\n", U)
    print("diag(M) in Z  :", np.real(np.diag(M)))
    print("diag(M) in F  :", np.real(np.diag(F.conj().T @ M @ F)))
    print("S1 = M01+M12+M20 :", M[0, 1] + M[1, 2] + M[2, 0])
    print("spec(M) :", np.linalg.eigvalsh(M), " spec(rho-I/3):", np.linalg.eigvalsh(D0))
    np.save("U_adv.npy", U)

    ch = core.chan_unitary(U)
    res = core.all_schemes(rho, ch)
    print()
    print("channel: adversarial unitary,  injectivity =", res["inj"],
          " unital =", res["unital"])
    print("  ||E(rho-I/d)||_1/2  (lower bound)        = %.10f" % res["bound"])
    for k, lab in [("fixed", "fixed  (rho-eigenbasis + MUB, both times)"),
                   ("adaptErho", "adapt (i)  eigenbasis of E(rho)"),
                   ("adaptD", "adapt (iii) eigenbasis of E(rho-I/d)")]:
        print("  %-42s TNR = %.10f   signalling = %.10f"
              % (lab, res[k]["tnr"], res[k]["sig"]))
