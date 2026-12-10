"""Check 6: thermal AD in detail. Where does rho_{r*} lose honesty (nbar threshold), is it genuine (p > 0, T from LP),
and how does rho_e (d=4) behave up to nbar = 2."""
import sys, itertools, numpy as np
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from check5_optimal_thermal import ops, lind, TS
from scipy.linalg import expm
from scipy.optimize import linprog
def curve(d, q, nbar):
    F, a, I = ops(d); G = lind([np.sqrt(nbar+1)*a, np.sqrt(nbar)*a.conj().T], d)
    X = (sum(q[b]*np.outer(F[:, b], F[:, b].conj()) for b in range(d)) - I/d).reshape(-1)
    M = np.array([np.outer(F[:, b].conj(), F[:, b]).reshape(-1) for b in range(d)])
    out = []
    for t in TS:
        S = expm(G*t); Fe = sum(S[i*d+j, i*d+j] for i in range(d) for j in range(d)).real/d**2
        p = (d*d*Fe - 1)/(d*d - 1); T = 0.5*np.abs((M@(S@X)).real).sum(); out.append((t, T, p))
    return np.array(out), G, F, I
r3 = 9*(np.sqrt(2)-1)/8; q3 = np.array([r3+(1-r3)/3, (1-r3)/3, (1-r3)/3]); qe = np.array([.5, 0, .5, 0])
for nbar in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
    c, *_ = curve(3, q3, nbar); k = np.argmax(c[:, 1]/c[:, 2])
    print(f"rho_r*, nbar={nbar}: max T/p={c[k,1]/c[k,2]:.3f} at t={c[k,0]:.2f} (T={c[k,1]:.2e}, p={c[k,2]:.2e}); min p={c[:,2].min():.2e}")
for nbar in (1.0, 1.5, 2.0):
    c, *_ = curve(4, qe, nbar); k = np.argmax(c[:, 1]/c[:, 2])
    print(f"rho_e,  nbar={nbar}: max T/p={c[k,1]/c[k,2]:.3f} at t={c[k,0]:.2f}; min p={c[:,2].min():.2e}")
# LP cross-check for rho_r* at nbar=1 at the worst time (d=3)
c, G, F, I = curve(3, q3, 1.0); k = np.argmax(c[:, 1]/c[:, 2]); t = c[k, 0]
d = 3; S = expm(G*t); chan = lambda s: (S@s.reshape(-1)).reshape(d, d)
rho = sum(q3[b]*np.outer(F[:, b], F[:, b].conj()) for b in range(d))
B = [np.eye(d), F]; Pb = np.zeros((2, 2, d, d))
for x in range(2):
    for a_ in range(d):
        Pa = np.outer(B[x][:, a_], B[x][:, a_].conj()); o = chan(Pa@rho@Pa)
        for y in range(2):
            for b in range(d):
                Mb = np.outer(B[y][:, b], B[y][:, b].conj()); Pb[x, y, a_, b] = np.real(np.trace(Mb@o))
st = list(itertools.product(range(d), repeat=2)); D = np.zeros((len(st)**2, 2, 2, d, d))
for i, (sa, sb) in enumerate(itertools.product(st, st)):
    for x in range(2):
        for y in range(2): D[i, x, y, sa[x], sb[y]] = 1
Dm = D.reshape(len(D), -1).T; r = linprog(np.ones(Dm.shape[1]), A_ub=-Dm, b_ub=-Pb.ravel(), bounds=[(0, None)]*Dm.shape[1], method="highs")
print(f"LP check rho_r*, nbar=1, t={t:.2f}: T_LP={r.fun-1:.4e}, lemma T={c[k,1]:.4e}, p={c[k,2]:.4e}")
