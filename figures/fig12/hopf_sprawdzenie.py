import numpy as np
rng=np.random.default_rng(1)
def hopf(psi):  # psi = (a00,a01,a10,a11); q1=a00+a01 j, q2=a10+a11 j ; map -> (2 q1 conj(q2), |q1|^2-|q2|^2) in R^5
    a,b,c,d=psi
    # quaternion as complex pair (z,w) = z + w j ; product (z1,w1)(z2,w2) = (z1 z2 - w1 conj(w2), z1 w2 + w1 conj(z2))
    def mul(p,q): z1,w1=p; z2,w2=q; return (z1*z2-w1*np.conj(w2), z1*w2+w1*np.conj(z2))
    def conj(p): z,w=p; return (np.conj(z),-w)
    z,w=mul((a,b),conj((c,d)))
    return np.real(np.array([2*z.real,2*z.imag,2*w.real,2*w.imag,abs(a)**2+abs(b)**2-abs(c)**2-abs(d)**2]))
phi=np.array([1,0,0,1])/np.sqrt(2)
def haar():
    X=rng.normal(size=(2,2))+1j*rng.normal(size=(2,2)); Q,R=np.linalg.qr(X); return Q@np.diag(np.diag(R)/abs(np.diag(R)))
base=hopf(phi)
dev_out=max(np.linalg.norm(hopf(np.kron(np.eye(2),haar())@phi)-base) for _ in range(2000))
dev_in =max(np.linalg.norm(hopf(np.kron(haar(),np.eye(2))@phi)-base) for _ in range(2000))
print('base point',np.round(base,6))
print('max odchylenie: unitarne na 2. kubicie (wyjscie kanalu):',dev_out,' na 1. kubicie:',dev_in)
# TNR-signal and teleportation fidelity for identity vs X (Weyl shift, d=2)
X=np.array([[0,1],[1,0]]); I=np.eye(2)
for nm,U in [('id',I),('X',X),('losowa',haar())]:
    Favg=(abs(np.trace(U))**2+2)/(2*3)   # average fidelity of unitary channel vs identity, d=2
    print(nm,'avgF=%.4f'%Favg,'punkt bazy',np.round(hopf(np.kron(I,U)@phi),6))
# non-maximally-entangled / noisy-like pure Choi (amplitude-damping isometry not pure Choi) -> separable product state goes elsewhere
print('stan produktowy |00> ->',np.round(hopf(np.array([1,0,0,0])),3))
print('--- z reprezentantem w SU(2) (faza globalna kanalu nieistotna: U ~ U/sqrt(det U)) ---')
def su2(U): return U/np.sqrt(complex(np.linalg.det(U)))
dev_out=max(np.linalg.norm(hopf(np.kron(np.eye(2),su2(haar()))@phi)-base) for _ in range(5000))
dev_in =max(np.linalg.norm(hopf(np.kron(su2(haar()),np.eye(2))@phi)-base) for _ in range(5000))
print('SU(2) na 2. kubicie (wyjscie):',dev_out,'  na 1. kubicie (wejscie):',dev_in)
for nm,U in [('id',I),('X (Weyl)',X),('Y',np.array([[0,-1j],[1j,0]])),('Z',np.diag([1,-1])),('losowa',haar())]:
    V=su2(U); Favg=(abs(np.trace(U))**2+2)/6
    print('%-9s avgF=%.4f  baza=%s'%(nm,Favg,np.round(hopf(np.kron(I,V)@phi),9)))
# czy F jest funkcja polozenia na wloknie? polozenie na wloknie = sama V; F=(|trV|^2+2)/6
