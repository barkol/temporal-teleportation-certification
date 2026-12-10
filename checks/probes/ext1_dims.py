"""Extension check 1: honest Fourier probe rho_r at d=3..7 via lemma eq:tnr_fourier (T = 1/2 sum_b |<+_b|Theta|+_b>|),
three families (depolarizing, phase damping e=exp(-t), AD cascade). r*(d) = inf_t p/T(r=1) over the three families."""
import numpy as np
from scipy.linalg import expm
def setup(d):
    w = np.exp(2j*np.pi/d); F = np.array([[w**(a*j) for a in range(d)] for j in range(d)])/np.sqrt(d)
    L = sum(np.sqrt(k)*np.outer(np.eye(d)[k-1], np.eye(d)[k]) for k in range(1, d)); I = np.eye(d)
    Ls = np.kron(L, L.conj()) - 0.5*np.kron(L.conj().T@L, I) - 0.5*np.kron(I, (L.conj().T@L).T)
    return F, Ls, I
def T_of(Th, F): return 0.5*sum(abs(np.real(F[:, b].conj()@Th@F[:, b])) for b in range(F.shape[0]))
for d in range(3, 8):
    F, Ls, I = setup(d); X = np.outer(F[:, 0], F[:, 0].conj()) - I/d        # rho_r - 1/d = r X
    worst = 0; targ = None
    for t in np.concatenate([np.linspace(1e-3, 3, 300), np.linspace(3, 40, 200)]):
        e = np.exp(-t); eta = np.exp(-t/2)
        S = expm(Ls*t); Th = (S@X.reshape(-1)).reshape(d, d)
        T_amp = T_of(Th, F); p_amp = ((sum(eta**k for k in range(d)))**2 - 1)/(d*d - 1)
        T_dp = e*(d-1)/d; p_dep = e; p_ph = (1 + d*e)/(d + 1)
        for name, Tr, p in (("amp", T_amp, p_amp), ("dep", T_dp, p_dep), ("ph", T_dp, p_ph)):
            if Tr/p > worst: worst, targ = Tr/p, (name, round(t, 2))
    rstar = 1/worst; Tmax = rstar*(d-1)/d; Fsup = 1/d + (d-1)*Tmax/d
    # threshold for entangled Choi: T > ? : Fbar > 2/(d+1) <=> 1/d+(d-1)T/d > 2/(d+1) <=> T > 1/(d+1)
    print(f"d={d}: r*={rstar:.4f} (binding {targ})  T_max={Tmax:.4f}  F_sup={Fsup:.4f}  MP floor 2/(d+1)={2/(d+1):.4f}  "
          f"margin={Fsup-2/(d+1):+.4f}  Choi-threshold T>{1/(d+1):.4f}")
