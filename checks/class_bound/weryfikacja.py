import json, numpy as np
from klasa import Q, krzywa, phi_from, otoczka
np.random.seed(20261209)
s2 = np.sqrt(2); rs = 9*(s2-1)/8
out = {}
ts = np.concatenate([np.linspace(1e-4, 0.05, 200), np.linspace(0.05, 30, 1500)])
for d, probes in ((2, {"plus": None}), (3, {"rstar": rs, "pure": 1.0}), (4, {"ev": "ev", "pure": 1.0})):
    q = Q(d)
    for name, r in probes.items():
        if r is None or (isinstance(r, float) and r == 1.0): rho = q.plus(0)
        elif r == "ev": rho = 0.5*(q.plus(0) + q.plus(2))
        else: rho = (1-r)*q.I/d + r*q.plus(0)
        cur = krzywa(q, rho, ts)
        # wypukłość krzywej: druga różnica p po T
        c = cur[np.argsort(cur[:, 0])]
        sl = np.diff(c[:, 1])/np.diff(c[:, 0]); nonconv = int(np.sum(np.diff(sl) < -1e-9))
        phi = phi_from(cur); env = otoczka(cur)
        # losowe złożenia (2-4 kanały w losowej kolejności) i mieszaniny
        worst = (1e9, None); worst_env = 1e9
        for k in range(300):
            def rnd():
                n = np.random.randint(2, 5); S = np.eye(d*d)
                for _ in range(n):
                    typ = np.random.randint(3)
                    C = q.dep(np.random.rand()) if typ == 0 else q.pd(np.random.rand()) if typ == 1 else q.ad(np.random.uniform(0, 3))
                    S = C @ S
                return S
            S = rnd() if k < 150 else sum(wt*rnd() for wt in np.random.dirichlet(np.ones(3)))
            T = q.T_of(rho, S); p = q.p_of(S)
            worst = min(worst, (p - phi(T), (T, p)), key=lambda z: z[0]); worst_env = min(worst_env, p - env(T))
        # szum termiczny
        term = {}
        for nb in (0.01, 0.05, 0.1, 0.5):
            v = min(q.p_of(q.ad(t, nb)) - env(q.T_of(rho, q.ad(t, nb))) for t in np.linspace(0.02, 6, 120))
            rat = max(q.T_of(rho, q.ad(t, nb))/q.p_of(q.ad(t, nb)) for t in np.linspace(0.02, 6, 120))
            term[nb] = (float(v), float(rat))
        # przykład: depol t=0.1 i PD t=0.1 (e = exp(-t))
        ex = {}
        for nm, S in (("depol", q.dep(np.exp(-0.1))), ("pd", q.pd(np.exp(-0.1)))):
            T = q.T_of(rho, S); p = q.p_of(S)
            ex[nm] = dict(T=T, p=p, F_exact=1/d+(d-1)*p/d, F_lin=1/d+(d-1)*T/d, F_klasa=1/d+(d-1)*float(env(T))/d)
        out[f"d{d}_{name}"] = dict(niewypukle_punkty=nonconv, min_p_minus_phi=float(worst[0]), przy=worst[1],
                                  min_p_minus_otoczka=float(worst_env), termiczny=term, przyklad_t01=ex,
                                  Tmax=float(cur[:, 0].max()))
        print(d, name, json.dumps(out[f"d{d}_{name}"], default=float)[:900]); print()
json.dump(out, open("weryfikacja.json", "w"), indent=1, default=float)
