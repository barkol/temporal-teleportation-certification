"""Wypukłość krzywej phi: (T_amp(eta), p_amp(eta)), eta=exp(-t/2) w (0,1]. d=3 próbnik rho_r (T liniowe w r), d=2 |+>."""
import sympy as sp
e = sp.symbols('eta', positive=True); s2 = sp.sqrt(2)
przypadki = {
 "d3": ((1+s2)*e + e**2 + (1-s2)*e**3, e*(2+3*e+2*e**2+e**3)/8),   # T/(2r/9), p_amp (praca: (36),(37))
}
# d=2: |+>, AD: T = eta/2 ?, p = ? -- wyznaczymy numerycznie niżej i dopasujemy
for k, (T, p) in przypadki.items():
    Tp, pp = sp.diff(T, e), sp.diff(p, e)
    num = sp.expand(sp.diff(pp, e)*Tp - pp*sp.diff(Tp, e))   # znak d2p/dT2 = num / Tp^3
    print(k, "T' =", sp.factor(Tp))
    print(k, "licznik d2p/dT2 =", sp.factor(num))
    poly = sp.Poly(sp.nsimplify(num), e)
    # pierwiastki w (0,1]
    rts = [r for r in sp.Poly(sp.expand(num*1), e).nroots() if abs(sp.im(r)) < 1e-12 and 0 < sp.re(r) <= 1]
    print(k, "pierwiastki licznika w (0,1]:", rts, " wartość w 0.5:", sp.N(num.subs(e, sp.Rational(1, 2))))
    print(k, "pierwiastki T' w (0,1]:", [r for r in sp.Poly(sp.expand(Tp), e).nroots() if abs(sp.im(r)) < 1e-12 and 0 < sp.re(r) <= 1])
    # Sturm na [0,1] dla licznika z sqrt2: iloczyn z koniugatem -> wymierne współczynniki
    conj = num.subs(s2, -s2)
    prod = sp.Poly(sp.expand(num*conj), e)
    print(k, "Sturm: liczba pierwiastków iloczynu z koniugatem w (0,1]:", prod.count_roots(0, 1))
