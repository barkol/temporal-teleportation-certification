"""Check 1: does honesty of rho_r (r = r*) extend beyond the three families?
(a) compositions of depolarizing, phase damping and AD in random order and strengths;
(b) convex mixtures of members of the three families (incl. compositions), e.g. a decay rate drawn per round;
(c) a phase-covariant unitary outside the class (expected to over-certify);
(d) lemma eq:tnr_fourier on compositions (they commute with Delta)."""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import numpy as np
from ter_check import tnr_fixed, depol, phase, amp, p_of, Fb, I, d
rng = np.random.default_rng(20261124)
rstar = 9*(np.sqrt(2)-1)/8
plus0 = np.outer(Fb[:, 0], Fb[:, 0].conj())
rho = (1-rstar)*I/3 + rstar*plus0

def lemma(chan):
    Th = chan(rho) - chan(I/3)
    return 0.5*sum(abs(np.real(Fb[:, b].conj() @ Th @ Fb[:, b])) for b in range(d))

def rand_member():
    k = rng.integers(3)
    if k == 0: return depol(rng.uniform(0, 1))
    if k == 1: return phase(rng.uniform(0, 1))
    return amp(rng.exponential(1.5))

def compose(chs):
    def f(s):
        for c in chs: s = c(s)
        return s
    return f

worst = {"comp": -1, "mix": -1}; dev = 0
for trial in range(300):
    comp = compose([rand_member() for _ in range(rng.integers(2, 5))])
    T, p = tnr_fixed(rho, comp), p_of(comp)
    worst["comp"] = max(worst["comp"], T - p); dev = max(dev, abs(T - lemma(comp)))
for trial in range(300):
    m = rng.integers(2, 5); q = rng.dirichlet(np.ones(m))
    parts = [compose([rand_member() for _ in range(rng.integers(1, 3))]) for _ in range(m)]
    mix = lambda s, parts=parts, q=q: sum(qi*c(s) for qi, c in zip(q, parts))
    T, p = tnr_fixed(rho, mix), p_of(mix)
    worst["mix"] = max(worst["mix"], T - p)
print("max(T-p) over 300 random compositions:", worst["comp"])
print("max(T-p) over 300 random mixtures    :", worst["mix"])
print("max |T_LP - lemma| on compositions   :", dev)
# AD drawn per round: decay time exponential, mean 2 (a fluctuating storage time)
ts = rng.exponential(2.0, 400)
mixAD = lambda s: sum(amp(t)(s) for t in ts)/len(ts)
print("AD with random storage time: T =", tnr_fixed(rho, mixAD), " p =", p_of(mixAD))
# (c) phase-covariant unitary diag(1, w, w^2): commutes with Delta but is outside the class
w = np.exp(2j*np.pi/3); U = np.diag([1, w, w**2])
uni = lambda s: U @ s @ U.conj().T
print("phase-covariant unitary diag(1,w,w^2): T =", tnr_fixed(rho, uni), " p =", p_of(uni))
# one-family fit on a mixture: AD fitted from the (Z,Z) block of q*id + (1-q)*AD(inf)
# (e) one-family fit on a channel outside the family: fit AD(eta) to the full behavior by least squares
from ter_check import behavior, Zb
from scipy.optimize import minimize_scalar
def fit_AD(P):
    f = lambda t: np.sum((behavior(rho, amp(t), [Zb, Fb], [Zb, Fb]) - P)**2)
    res = minimize_scalar(f, bounds=(0, 30), method="bounded"); return res.x
def show(name, chan):
    P = behavior(rho, chan, [Zb, Fb], [Zb, Fb]); t = fit_AD(P)
    print(f"{name}: p_true={p_of(chan):.4f}  p_fitAD={p_of(amp(t)):.4f} (t_fit={t:.3f})  T={tnr_fixed(rho, chan):.4f}")
show("AD, random storage time (exp, mean 2)", mixAD)
for q in (0.2, 0.4, 0.6):
    show(f"q={q}: q*id+(1-q)*AD(t=8)", lambda s, q=q: q*s + (1-q)*amp(8)(s))
show("AD(0.5) then phase damping e=0.3", compose([amp(0.5), phase(0.3)]))
