"""Attack 4: where does the closure remove entropy, and does S fall below its physical minimum? usage: review2_entropy.py tube|where N[,N..] 123|123mild|sod|toro1"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import review2_lib as L, scheme as S, core_np as P, numpy as np, jax, jax.numpy as jnp
C = {'sod': ((1., 0., 1.), (.125, 0., .1), 1.4, .2), '123': ((1., -2., .4), (1., 2., .4), 1.4, .15), '123mild': ((1., -1., .4), (1., 1., .4), 1.4, .15), 'toro1': ((1., .75, 1.), (.125, 0., .1), 1.4, .2)}
if sys.argv[1] == 'tube':
    l, r, g, T = C[sys.argv[3]]; w = P.waves(l, r, g); us = w[1]
    for N in map(int, sys.argv[2].split(',')):
        x = (np.arange(N)+.5)/N; W = np.where(x < .5, np.array(l)[:, None], np.array(r)[:, None]); S0 = (W[2]/W[0]**g).min(); tot = {}
        for m in ('cons', 'new'):
            A = L.from_prim(W, g); lo, when, where = 9e9, 0, 0; t = 0.
            for q in np.linspace(0, 1, 11)[1:]:
                A, st, ex, _ = L.solve(A, 1/N, g, T*q-t, .5, L.outflow, m); t = T*q; p = L.pressure(A, g, m, L.outflow); s = p/np.asarray(A[0])**g/S0
                if s.min() < lo: lo, when, where = s.min(), t, x[s.argmin()]
            B = np.asarray(A); ex = P.sample(l, r, g, (x-.5)/T); bad = s < .99; pt = 1.4*0+(g-1)*(B[2]-.5*B[1]**2/B[0]); print(f'{sys.argv[3]} N={N:4d} {m:5s} lowest S/S0,min over 10 output times {lo:.3f} (t={when:.3f}, x={where:.4f}); at the end: min {s.min():.3f} at x={x[s.argmin()]:.4f}, cells below .99: {bad.sum()} holding mass {B[0][bad].sum()/N:.2e}; there rho {B[0][bad].mean() if bad.any() else 0:.3e}, p used {p[bad].mean() if bad.any() else 0:.2e}, (gamma-1)(E - m^2/2rho) {pt[bad].mean() if bad.any() else 0:.2e}, exact p {ex[2][bad].mean() if bad.any() else 0:.2e}', flush=True)
if sys.argv[1] == 'where':   # entropy added and removed by the closure, sorted by the wave it happens at (within 8 cells), over the whole run
    l, r, g, T = C[sys.argv[3]]; w = P.waves(l, r, g); us = w[1]; ls, rs = w[2]['L'], w[2]['R']
    for N in map(int, sys.argv[2].split(',')):
        dx = 1/N; x = (np.arange(N)+.5)/N; A = L.from_prim(np.where(x < .5, np.array(l)[:, None], np.array(r)[:, None]), g); F = jax.jit(lambda A: S.rhs(L.outflow(A, 0.), dx, g)); G = jax.jit(lambda A: S.closure(L.outflow(A, 0.), g)[0][L.NG:-L.NG])
        t = 0.; f = .1; names = ('shock', 'contact', 'fan', 'fan edges', 'elsewhere'); add = dict.fromkeys(names, 0.); rem = dict.fromkeys(names, 0.); net = np.zeros(N)
        def fix(B, t):
            R = G(B); d = np.asarray(R-B[3]); k = 8*dx; at = lambda v: abs(x-.5-v*t) < k; sh = at(rs[1]) if rs[0] == 'S' else np.zeros(N, bool); ct = at(us) & ~sh; ed = (at(ls[1]) | at(ls[2])) & ~sh & ~ct; fan = (x-.5 > ls[1]*t) & (x-.5 < ls[2]*t) & ~ed & ~ct & ~sh
            for n, z in zip(names, (sh, ct, fan, ed, ~(sh | ct | ed | fan))): add[n] += np.maximum(d[z], 0).sum()*dx; rem[n] += np.maximum(-d[z], 0).sum()*dx
            return B.at[3].set(R)
        while t < T*(1-1e-12):
            rr, m, E, R = A; dt = min(f*.5*dx/float(jnp.max(abs(m/rr)+jnp.sqrt(g*(R/rr)**(g+1)*rr**(g-1)))), T-t); f = min(1., f*1.05); h = dt/6; q = A; c = t
            for i in range(5): c += h; q = fix(q+h*F(q), c)
            y = (A+9*q)/25; c = t+dt/3; q = fix(15*y-5*q, c)
            for i in range(4): c += h; q = fix(q+h*F(q), c)
            t += dt; A = fix(y+.6*q+.1*dt*F(q), t)
        print(f'{sys.argv[3]} N={N}: added', {k: '%.1e' % v for k, v in add.items()}, 'removed', {k: '%.1e' % v for k, v in rem.items()}, flush=True)
