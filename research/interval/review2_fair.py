"""Attack 5: all schemes of review2_lib.py on the same tests, density and pressure errors as well as entropy.
usage: review2_fair.py smooth V p0 Ns modes | cold V p0 Ns modes | <tube> Ns modes | noh Ns modes | osher Ns modes | warm V Ns modes"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import review2_lib as L, core_np as P, numpy as np, jax.numpy as jnp
w = sys.argv[1]; modes = sys.argv[-1].split('+'); Ns = [int(v) for v in sys.argv[-2].split(',')]; ints = lambda f, N, k: f.reshape(N, -1).mean(1)
def sine_exact(N, V, T, p0, g, k=64):
    """Fine-grid exact cell means of rho, u, p for the cold sine before the caustic (pressureless trajectories, valid for tiny p0)."""
    a = (np.arange(N*k)+.5)/(N*k); a = a-T*np.sin(2*np.pi*a); x = (np.arange(N*k)+.5)/(N*k); y = (x-V*T) % 1
    for _ in range(100): a = a-(a+T*np.sin(2*np.pi*a)-y)/(1+2*np.pi*T*np.cos(2*np.pi*a))
    r = 1/(1+2*np.pi*T*np.cos(2*np.pi*a)); return ints(r, N, k), ints(p0*r**g, N, k)
if w in ('smooth', 'cold'):
    V, p0 = float(sys.argv[2]), float(sys.argv[3]); g = 5/3; T = .6/(2*np.pi) if w == 'smooth' else .5
    if w == 'cold': import lagref
    for N in Ns:
        if w == 'smooth': r, p = sine_exact(N, V, T, p0, g)
        else: sh = V*T % 1; assert abs(sh*N-round(sh*N)) < 1e-9; r, p, _ = lagref.cell_means(4000, p0, N); r, p = np.roll(r, round(sh*N)), np.roll(p, round(sh*N))
        y = ((np.arange(N)+.5)/N-V*T) % 1; core = abs(y-.5) < .03; pre = (y < .2) | (y > .8) if w == 'cold' else y > -1
        for m in modes:
            A = L.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, g), N); B, st, ex, _ = L.solve(A, 1/N, g, T, .5, L.periodic, m); B = np.asarray(B); q = L.pressure(B, g, m); s = q/B[0]**g/p0
            print(f'{w} V={V:g} p0={p0:.0e} N={N:4d} {m:5s} L1(rho) {np.mean(abs(B[0]-r)):.2e}'+(f' outside core {np.sum(abs(B[0]-r)[~core])/N:.2e}' if w == 'cold' else '')+f' L1(p)/mean p {np.mean(abs(q-p))/p.mean():.2e} | S/S0 {"ahead" if w == "cold" else "all"} max {s[pre].max():.4g} mean {s[pre].mean():.4g}', flush=True)
elif w == 'warm':   # smooth sound-and-flow problem before steepening; reference: `cons` on a grid 8 times finer than the finest
    V = float(sys.argv[2]); g = 1.4; f = lambda x: (1+.2*np.sin(2*np.pi*x), V+.3*np.sin(2*np.pi*x+1), 1+.2*np.cos(2*np.pi*x), g); T = .15; run = lambda N, m, cfl=.5: L.solve(L.averages(f, N), 1/N, g, T, cfl, L.periodic, m)
    F = np.asarray(run(1600, 'cons')[0]); pF = L.pressure(F, g, 'cons'); old = {}
    for N in Ns:
        for m in modes:
            B, st, ex, _ = run(N, m); B = np.asarray(B); e = np.array([np.mean(abs(B[i]-ints(F[i], N, 1))) for i in range(3)]); o = np.log2(old[m]/e) if m in old else np.full(3, np.nan); old[m] = e; print(f'warm smooth V={V:g} N={N:4d} {m:5s} L1 errors of averages of rho, m, E: {e[0]:.2e} {e[1]:.2e} {e[2]:.2e}  orders {o[0]:.2f} {o[1]:.2f} {o[2]:.2f}', flush=True)
elif w == 'osher':
    g = 1.4; T = 1.8; dom = (-5., 5.); f = lambda x: (np.where(x < -4, 3.857143, 1+.2*np.sin(5*x)), np.where(x < -4, 2.629369, 0.), np.where(x < -4, 31/3, 1.), g)
    run = lambda N, m: L.solve(L.averages(f, N, dom), 10/N, g, T, .5, L.outflow, m, True, .1); F = np.asarray(run(3200, 'cons')[0]); F2 = np.asarray(run(3200, 'new')[0]); print('two references (cons, new at N=3200) differ in rho by', np.mean(abs(F[0]-F2[0])))
    for N in Ns:
        x = -5+(np.arange(N)+.5)*10/N; tr = (x > .5) & (x < 2.3)
        for m in modes: B, st, ex, _ = run(N, m); r = np.asarray(B[0]); R = .5*(ints(F[0], N, 1)+ints(F2[0], N, 1)); print(f'Shu-Osher N={N:4d} {m:5s} L1(rho) {np.mean(abs(r-R)):.3e} in the wave train {np.mean(abs(r-R)[tr]):.3e} peak-to-trough there {np.ptp(r[tr]):.3f} (reference {np.ptp(R[tr]):.3f}) steps {int(st)}', flush=True)
else:
    C = {'sod': ((1., 0., 1.), (.125, 0., .1), 1.4, .2, .5), 'lax': ((.445, .698, 3.528), (.5, 0., .571), 1.4, .14, .5), 'strong': ((1., 0., 1000.), (1., 0., .01), 1.4, .012, .5), 'collision': ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 1.4, .035, .4), '123': ((1., -2., .4), (1., 2., .4), 1.4, .15, .5), '1e4': ((1., 0., 1.), (1e-4, 0., 1e-4), 1.4, None, .5)}
    for N in Ns:
        x = (np.arange(N)+.5)/N
        if w == 'noh': g, T, gh = 5/3, .6, L.wall; W = np.stack([np.ones(N), -np.ones(N), np.full(N, 1e-6)]); s = x < T/3; ex = np.stack([np.where(s, 4., 1.), np.where(s, 0., -1.), np.where(s, 4/3, 1e-6)])
        else: l, r, g, T, x0 = C[w]; T = T or .25/P.waves(l, r, g)[2]['R'][1]; gh = L.outflow; W = np.where(x < x0, np.array(l)[:, None], np.array(r)[:, None]); ex = P.sample(l, r, g, (x-x0)/T)
        for m in modes:
            B, st, e, t = L.solve(L.from_prim(W, g), 1/N, g, T, .5, gh, m, True, .1); B = np.asarray(B); q = L.pressure(B, g, m, gh); S0 = (W[2]/W[0]**g).min(); s = q/B[0]**g; print(f'{w} N={N:4d} {m:5s} L1(rho) {np.mean(abs(B[0]-ex[0])):.3e} L1(p) {np.mean(abs(q-ex[2])):.3e} L1(S)/mean S {np.mean(abs(s-ex[2]/ex[0]**g))/np.mean(ex[2]/ex[0]**g):.2e} min S/min S0 {s.min()/S0:.4f} max S/exact max {s.max()/(ex[2]/ex[0]**g).max():.3f} min top {(B[2]-.5*B[1]**2/B[0]).min():.1e} TV(rho) {np.abs(np.diff(B[0])).sum()/np.abs(np.diff(ex[0])).sum():.3f} steps {int(st)}', flush=True)
