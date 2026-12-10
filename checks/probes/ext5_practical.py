"""Extension check 5: (a) closed form for the d=4 even-harmonic probe; (b) rounds needed for T_low > 1/(d+1);
(c) honesty on a two-qubit memory: AD(gamma1)xAD(gamma2) with extra pure dephasing (commutes with Delta in the product basis)."""
import numpy as np, sympy as sp
from scipy.linalg import expm
# (a) closed form T(eta) = eta^2/4 [1+sqrt3 + (1-sqrt3) eta^2], p = s(2+s)/15, s = eta+eta^2+eta^3
eta = sp.symbols('eta', positive=True); s3 = sp.sqrt(3)
T = eta**2/4*(1 + s3 + (1 - s3)*eta**2); s = eta + eta**2 + eta**3; p = s*(2 + s)/15
R = sp.simplify(T/p); f = sp.lambdify(eta, R); xs = np.linspace(1e-6, 1, 200001); v = f(xs)
print("(a) T/p =", R, "\n    max on (0,1] =", v.max(), "at eta =", xs[v.argmax()], " (kappa t =", -2*np.log(xs[v.argmax()]), ")")
# check closed form against Lindblad at a few times
d = 4; w = 1j; Fm = np.array([[w**(a*j) for a in range(d)] for j in range(d)])/2
L = sum(np.sqrt(k)*np.outer(np.eye(d)[k-1], np.eye(d)[k]) for k in range(1, d)); I = np.eye(d)
Ls = np.kron(L, L.conj()) - 0.5*np.kron(L.conj().T@L, I) - 0.5*np.kron(I, (L.conj().T@L).T)
X = 0.5*(np.outer(Fm[:, 0], Fm[:, 0].conj()) + np.outer(Fm[:, 2], Fm[:, 2].conj())) - I/4
Tf = sp.lambdify(eta, T); dev = 0
for t in (0.1, 0.7, 1.66, 4.0):
    Th = (expm(Ls*t)@X.reshape(-1)).reshape(d, d); Tn = 0.5*sum(abs(np.real(Fm[:, b].conj()@Th@Fm[:, b])) for b in range(d))
    dev = max(dev, abs(Tn - Tf(np.exp(-t/2))))
print("    closed form vs Lindblad: max dev", dev)
# windows T > 1/5
xs2 = np.linspace(1e-6, 1, 200001); Tv = Tf(xs2); print("    AD window T>1/5: kappa t <", -2*np.log(xs2[Tv > 0.2].min()))
# (b) rounds: n_min = 2 ln(4(2^d-2)/delta) / (T - 1/(d+1))^2
delta = 0.01
for d_, Tval, lab in ((3, 0.3107, "d=3 rho_r*, t->0"), (3, 0.2811, "d=3 rho_r*, t=0.1"), (4, 0.5, "d=4 even, t->0"), (4, float(Tf(np.exp(-0.15))), "d=4 even, AD t=0.3"), (4, 0.5*np.exp(-0.3), "d=4 even, depol t=0.3")):
    n = 2*np.log(4*(2**d_ - 2)/delta)/(Tval - 1/(d_ + 1))**2
    print(f"(b) {lab}: T={Tval:.3f}, rounds per pair for T_low>1/(d+1): {n:.0f}")
# (c) two-qubit memory: qubit AD gamma, then qubit dephasing lam, independently on each qubit; ordering |q1 q2> -> index 2*q1+q2
def qubit_chan(g, lam):
    K = [np.array([[1, 0], [0, np.sqrt(1-g)]]), np.array([[0, np.sqrt(g)], [0, 0]])]
    return lambda r: sum(k@r@k.conj().T for k in K)*1.0, lam
def two_qubit(g1, g2, l1, l2):
    def single(g, lam):
        K = [np.array([[1, 0], [0, np.sqrt(1-g)]]), np.array([[0, np.sqrt(g)], [0, 0]])]
        D = [np.sqrt(1-lam/2)*np.eye(2), np.sqrt(lam/2)*np.diag([1, -1])]
        return [dk@k for k in K for dk in D]
    Ks = [np.kron(a, b) for a in single(g1, l1) for b in single(g2, l2)]
    return (lambda r: sum(k@r@k.conj().T for k in Ks)), Ks
def p_from_kraus(Ks): return (sum(abs(np.trace(k))**2 for k in Ks) - 1)/15
worst = 0; arg = None; rng = np.random.default_rng(3)
for _ in range(4000):
    t1, t2 = rng.exponential(2, 2); g1, g2 = 1-np.exp(-t1), 1-np.exp(-t2); l1, l2 = rng.uniform(0, 1, 2)*rng.integers(0, 2, 2)
    E, Ks = two_qubit(g1, g2, l1, l2)
    Th = E(X + I/4) - E(I/4); Tn = 0.5*sum(abs(np.real(Fm[:, b].conj()@Th@Fm[:, b])) for b in range(4)); pn = p_from_kraus(Ks)
    if Tn/pn > worst: worst, arg = Tn/pn, (round(g1, 3), round(g2, 3), round(l1, 3), round(l2, 3), round(Tn, 4), round(pn, 4))
print("(c) two-qubit memory (AD+dephasing per qubit), 4000 random settings: max T/p =", round(worst, 4), "at (g1,g2,l1,l2,T,p) =", arg)
