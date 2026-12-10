"""Extension check 2: optimal Fourier-diagonal probe rho_q = sum_b q_b |+_b><+_b| (lemma eq:tnr_fourier).
Maximize T0 = T(t->0) = 1/2 sum_b |q_b - 1/d| subject to T/p <= 1 for all t on depolarizing, phase damping, AD cascade."""
import numpy as np
from scipy.linalg import expm
rng = np.random.default_rng(1)
def setup(d):
    w = np.exp(2j*np.pi/d); F = np.array([[w**(a*j) for a in range(d)] for j in range(d)])/np.sqrt(d)
    L = sum(np.sqrt(k)*np.outer(np.eye(d)[k-1], np.eye(d)[k]) for k in range(1, d)); I = np.eye(d)
    Ls = np.kron(L, L.conj()) - 0.5*np.kron(L.conj().T@L, I) - 0.5*np.kron(I, (L.conj().T@L).T)
    ts = np.concatenate([np.linspace(1e-3, 3, 240), np.linspace(3, 40, 120)])
    Ss = [expm(Ls*t) for t in ts]
    return F, I, ts, Ss
def worst_ratio(q, d, F, I, ts, Ss):
    X = sum(q[b]*np.outer(F[:, b], F[:, b].conj()) for b in range(d)) - I/d
    T0 = 0.5*np.abs(q - 1/d).sum(); worst = 0
    for t, S in zip(ts, Ss):
        e = np.exp(-t); eta = np.exp(-t/2)
        Th = (S@X.reshape(-1)).reshape(d, d)
        Ta = 0.5*sum(abs(np.real(F[:, b].conj()@Th@F[:, b])) for b in range(d))
        pa = ((sum(eta**k for k in range(d)))**2 - 1)/(d*d - 1)
        worst = max(worst, Ta/pa, e*T0/e, e*T0/((1 + d*e)/(d + 1)))
    return T0, worst
for d in (3, 4, 5):
    F, I, ts, Ss = setup(d)
    best = (0, None, None)
    for _ in range(3000 if d < 5 else 1500):
        q = rng.dirichlet(np.ones(d)*rng.choice([0.2, 1, 5]))
        T0, wr = worst_ratio(q, d, F, I, ts, Ss)
        s = min(1.0, 1/wr) if wr > 0 else 1.0                      # shrink towards 1/d until honest
        q2 = s*q + (1 - s)/d; T0s = s*T0
        if T0s > best[0]: best = (T0s, q2, wr)
    T0, q, _ = best; _, wr = worst_ratio(q, d, F, I, ts, Ss)
    Fg = 1/d + (d - 1)*T0/d
    print(f"d={d}: best T0={T0:.4f}  F_guarantee={Fg:.4f}  (classical 2/(d+1)={2/(d+1):.4f}, margin {Fg-2/(d+1):+.4f})  "
          f"worst T/p={wr:.4f}  q={np.round(q, 4)}")
    if d == 4:
        for qq in (np.array([.5, 0, .5, 0]), np.array([.5, .5, 0, 0])):
            T0, wr = worst_ratio(qq, d, F, I, ts, Ss); print(f"   d=4 test q={qq}: T0={T0:.4f}, worst T/p={wr:.4f}")
