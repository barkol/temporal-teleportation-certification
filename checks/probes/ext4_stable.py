"""Extension check 4: stable p_amp = s(2+s)/(d^2-1), s = sum_{k>=1} eta^k; t <= 30 (T ~ eta^2 resolvable).
Even-support probes rho_E = mean_{b even} |+_b><+_b| at d = 4, 6, 8; honest mixing weight r_E = 1/max(T/p) if > 1."""
import numpy as np
from scipy.linalg import expm
def setup(d):
    w = np.exp(2j*np.pi/d); F = np.array([[w**(a*j) for a in range(d)] for j in range(d)])/np.sqrt(d)
    L = sum(np.sqrt(k)*np.outer(np.eye(d)[k-1], np.eye(d)[k]) for k in range(1, d)); I = np.eye(d)
    Ls = np.kron(L, L.conj()) - 0.5*np.kron(L.conj().T@L, I) - 0.5*np.kron(I, (L.conj().T@L).T)
    return F, I, Ls
def p_amp(t, d):
    eta = np.exp(-t/2); s = sum(eta**k for k in range(1, d)); return s*(2 + s)/(d*d - 1)
for d in (4, 6, 8):
    F, I, Ls = setup(d)
    X = sum(np.outer(F[:, b], F[:, b].conj()) for b in range(0, d, 2))/(d//2) - I/d
    ts = np.concatenate([np.linspace(1e-4, 4, 3000), np.linspace(4, 30, 1500)])
    R = []; Ts = []
    for t in ts:
        Th = (expm(Ls*t)@X.reshape(-1)).reshape(d, d)
        T = 0.5*sum(abs(np.real(F[:, b].conj()@Th@F[:, b])) for b in range(d)); Ts.append(T); R.append(T/p_amp(t, d))
    R = np.array(R); k = R.argmax(); T0 = Ts[0]; rE = min(1, 1/R.max())
    # also depolarizing / phase damping: T = e T0 r, p = e or (1+de)/(d+1): max ratio = T0 (at e=1)
    rE = min(rE, 1/T0)
    Tmax = rE*T0; Fg = 1/d + (d-1)*Tmax/d
    print(f"d={d}: T0={T0:.4f}  max AD T/p={R.max():.4f} at t={ts[k]:.3f} (T/p at t=30: {R[-1]:.2e})  honest weight r_E={rE:.4f}  "
          f"F_guarantee={Fg:.4f} vs classical {2/(d+1):.4f}  [d=3 analogue: 0.5404 vs 0.5]")
