"""Extension check 3: verify the even-harmonic probe rho = (|+0><+0| + |+2><+2|)/2 at d=4 with the full TNR LP (general d),
dense time grid, and even-support probes at d=6, 8."""
import itertools, numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog
def setup(d):
    w = np.exp(2j*np.pi/d); F = np.array([[w**(a*j) for a in range(d)] for j in range(d)])/np.sqrt(d)
    L = sum(np.sqrt(k)*np.outer(np.eye(d)[k-1], np.eye(d)[k]) for k in range(1, d)); I = np.eye(d)
    Ls = np.kron(L, L.conj()) - 0.5*np.kron(L.conj().T@L, I) - 0.5*np.kron(I, (L.conj().T@L).T)
    return F, I, Ls
def tnr_lp(P, d):
    strats = list(itertools.product(range(d), repeat=2))
    D = np.zeros((len(strats)**2, 2, 2, d, d))
    for i, (sa, sb) in enumerate(itertools.product(strats, strats)):
        for x in range(2):
            for y in range(2): D[i, x, y, sa[x], sb[y]] = 1
    Dm = D.reshape(len(D), -1).T; n = Dm.shape[1]
    r = linprog(np.ones(n), A_ub=-Dm, b_ub=-P.ravel(), bounds=[(0, None)]*n, method="highs",
                options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10})
    return r.fun - 1
def behavior(rho, chan, d, F):
    B = [np.eye(d), F]; P = np.zeros((2, 2, d, d))
    for x in range(2):
        for a in range(d):
            Pa = np.outer(B[x][:, a], B[x][:, a].conj()); out = chan(Pa@rho@Pa)
            for y in range(2):
                for b in range(d):
                    Mb = np.outer(B[y][:, b], B[y][:, b].conj()); P[x, y, a, b] = np.real(np.trace(Mb@out))
    return P
def lemma(rho, chan, d, F, I):
    Th = chan(rho) - chan(I/d); return 0.5*sum(abs(np.real(F[:, b].conj()@Th@F[:, b])) for b in range(d))
def p_amp(t, d): eta = np.exp(-t/2); return ((sum(eta**k for k in range(d)))**2 - 1)/(d*d - 1)
d = 4; F, I, Ls = setup(d)
rho = 0.5*(np.outer(F[:, 0], F[:, 0].conj()) + np.outer(F[:, 2], F[:, 2].conj()))
amp = lambda t: (lambda s: (expm(Ls*t)@s.reshape(-1)).reshape(d, d))
dep = lambda e: (lambda s: e*s + (1-e)*np.trace(s)*I/d)
ph = lambda e: (lambda s: e*s + (1-e)*np.diag(np.diag(s)))
dev = 0
for t in (0.01, 0.3, 0.8, 1.5, 3.0, 6.0):
    for name, ch in (("amp", amp(t)), ("dep", dep(np.exp(-t))), ("ph", ph(np.exp(-t)))):
        T_lp = tnr_lp(behavior(rho, ch, d, F), d); T_le = lemma(rho, ch, d, F, I); dev = max(dev, abs(T_lp - T_le))
print(f"d=4 even-harmonic probe: max |T_LP - lemma| over 18 cases = {dev:.2e}")
ts = np.concatenate([np.linspace(1e-4, 5, 4000), np.linspace(5, 80, 1500)])
R = []
for t in ts:
    T = lemma(rho, amp(t), d, F, I); R.append(T/p_amp(t, d))
R = np.array(R); k = R.argmax()
print(f"   AD: max T/p = {R.max():.5f} at t = {ts[k]:.3f};  T/p at t=80: {R[-1]:.2e};  T(t->0) = {lemma(rho, lambda s: s, d, F, I):.4f}")
print(f"   guarantee F = 1/4 + 3/4*0.5 = {0.25+0.75*0.5:.4f};  entangled-Choi threshold T > 1/(d+1) = {1/(d+1):.3f}")
# window where T_amp > 1/(d+1)
Tw = np.array([lemma(rho, amp(t), d, F, I) for t in ts]); win = ts[Tw > 1/(d+1)]
print(f"   AD window T>1/5: t < {win.max():.3f};  depol/phase window: e*0.5 > 0.2 -> t < {np.log(2.5):.3f}")
for d in (6, 8):
    F, I, Ls = setup(d); idx = range(0, d, 2)
    rho = sum(np.outer(F[:, b], F[:, b].conj()) for b in idx)/len(idx)
    amp = lambda t: (lambda s: (expm(Ls*t)@s.reshape(-1)).reshape(d, d))
    ts2 = np.concatenate([np.linspace(1e-3, 5, 800), np.linspace(5, 60, 300)])
    R = [lemma(rho, amp(t), d, F, I)/p_amp(t, d) for t in ts2]
    T0 = lemma(rho, lambda s: s, d, F, I)
    print(f"d={d} even-support probe: T0={T0:.4f}  max AD T/p={max(R):.4f}  -> F={1/d+(d-1)*T0/d:.4f} vs classical {2/(d+1):.4f}")
