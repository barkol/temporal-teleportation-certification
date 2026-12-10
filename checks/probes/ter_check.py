"""Additional checks of the TER certificate, d=3.
TNR LP: min sum(w)-1 s.t. sum_l w_l D_l(a,b|x,y) >= P(a,b|x,y), w>=0."""
import itertools, sys
import numpy as np
from scipy.linalg import expm
from scipy.optimize import linprog, brentq

d = 3
w = np.exp(2j*np.pi/d)
Zb = np.eye(d)
Fb = np.array([[w**(a*j) for a in range(d)] for j in range(d)])/np.sqrt(d)  # columns = |+_a>

def projs(B):
    return [np.outer(B[:, k], B[:, k].conj()) for k in range(d)]

# deterministic strategies: Alice (oa0,oa1), Bob (ob0,ob1)
strats = list(itertools.product(range(d), repeat=2))
D = np.zeros((len(strats)**2, 2, 2, d, d))
for i, (sa, sb) in enumerate(itertools.product(strats, strats)):
    for x in range(2):
        for y in range(2):
            D[i, x, y, sa[x], sb[y]] = 1
Dm = D.reshape(len(D), -1).T

def tnr(P):
    n = Dm.shape[1]
    r = linprog(np.ones(n), A_ub=-Dm, b_ub=-P.ravel(), bounds=[(0, None)]*n, method="highs")
    return r.fun - 1

def behavior(rho, chan, A, B):
    """A, B: lists of 2 bases (columns). chan: function on matrices."""
    P = np.zeros((2, 2, d, d))
    for x in range(2):
        for a, Pa in enumerate(projs(A[x])):
            out = chan(Pa @ rho @ Pa)
            for y in range(2):
                for b, Mb in enumerate(projs(B[y])):
                    P[x, y, a, b] = np.real(np.trace(Mb @ out))
    return P

# channels
def depol(e):
    return lambda s: e*s + (1-e)*np.trace(s)*np.eye(d)/d
def phase(e):
    return lambda s: e*s + (1-e)*np.diag(np.diag(s))
L = sum(np.sqrt(k)*np.outer(np.eye(d)[k-1], np.eye(d)[k]) for k in range(1, d))
I = np.eye(d)
# vec convention: row-major vec(X) ; vec(AXB) = (A kron B^T) vec(X)
Lsup = np.kron(L, L.conj()) - 0.5*np.kron(L.conj().T @ L, I) - 0.5*np.kron(I, (L.conj().T @ L).T)
def amp(t):
    S = expm(Lsup*t)
    return lambda s: (S @ s.reshape(-1)).reshape(d, d)

def p_of(chan):
    phi = np.zeros(d*d, complex)
    for k in range(d):
        phi[k*d+k] = 1/np.sqrt(d)
    Phi = np.outer(phi, phi.conj())
    # (id x E)(Phi)
    J = np.zeros((d*d, d*d), complex)
    for i in range(d):
        for j in range(d):
            Eij = np.zeros((d, d)); Eij[i, j] = 1
            J += np.kron(Eij, chan(Eij))/d
    Fe = np.real(phi.conj() @ J @ phi)
    return (d*d*Fe - 1)/(d*d - 1)

def tnr_fixed(rho, chan):
    # pair {computational, Fourier} for both parties (eigenbasis of rho must be one of them)
    return tnr(behavior(rho, chan, [Zb, Fb], [Zb, Fb]))

plus = np.outer(Fb[:, 0], Fb[:, 0].conj())

if __name__ == "__main__":
    # sanity: closed form p_amp
    for t in (0.3, 1.0):
        eta = np.exp(-t/2)
        print("p_amp check", p_of(amp(t)), ((1+eta+eta**2)**2-1)/8)
    print("p_phase check", p_of(phase(0.4)), (1+3*0.4)/4)
    # |+> under phase damping e=0.5
    Th = phase(0.5)(plus - I/d)
    print("pt3: half||Theta|| =", 0.5*np.abs(np.linalg.eigvalsh(Th)).sum(), " TNR fixed =", tnr_fixed(plus, phase(0.5)))
    # onset |+> + AD, fixed scheme
    f = lambda t: tnr_fixed(plus, amp(t)) - p_of(amp(t))
    ts = np.linspace(0.05, 3, 60)
    vals = [f(t) for t in ts]
    for i in range(len(ts)-1):
        if vals[i] < 0 <= vals[i+1] or vals[i] > 0 >= vals[i+1]:
            print("onset fixed:", brentq(f, ts[i], ts[i+1], xtol=1e-6))
    g = lambda t: 0.5*np.abs(np.linalg.eigvalsh(amp(t)(plus - I/d))).sum() - p_of(amp(t))
    vals = [g(t) for t in ts]
    for i in range(len(ts)-1):
        if np.sign(vals[i]) != np.sign(vals[i+1]):
            print("onset output-adapted:", brentq(g, ts[i], ts[i+1], xtol=1e-6))
