"""Equal-work comparison, M = 6 Riemann problem and the density-gradient problem, all with the scheme of telescope.py (HLLC, CFL 0.9).
Work = cell updates (moving part of the mesh only), the same count for every method. usage: review_work.py riemann | static | gradient | waves | density"""
import sys, time, numpy as np, telescope as T, review_scheme as R, problems as Q, lagrange as Lg, core_np as P
g = 1.4; c0 = g**.5; mode = sys.argv[1]; X = lambda xf: .5*(xf[1:]+xf[:-1])
if mode in ('gradient', 'waves'):
    lf, rf, _, Te = Q.make(mode, 6); jl, jr, _, _ = Q.jump(mode, 6); s = [float(np.load(f'results/ref_{mode}_M6_{k}.npz')['shock']) for k in (2, 3)]; ref = 2*s[1]-s[0]
    def init(xf): j = np.searchsorted(xf, .5-1e-12); return np.concatenate([Lg.averages(lf, xf[:j+1], 0)(g), Lg.averages(rf, xf[j:], 0)(g)], 1)
    err = lambda U, xf: 100*(Lg.p_front(X(xf), R.prim(U, g)[2], 5e-6)-ref)/(ref-.5)
else:
    jl, jr = (1., 0., 1.), (1e-6, 0., 1e-6); S, rs, _, _ = R.front(jl, jr, g); Te = .25/S; init = R.riemann_data(jl, jr, .5, g)
    lf, rf = (lambda s: (lambda x: tuple(np.full_like(x, v) for v in s)))(jl), (lambda s: (lambda x: tuple(np.full_like(x, v) for v in s)))(jr)
    err = lambda U, xf: 100*((R.locate(U[0], X(xf), (rs*jr[0])**.5)-.5)/.25-1)
def tele(N, L, n0, static=False):
    a = time.perf_counter()
    if static: xf, _ = T.mesh(0., 1., N, .5, L, n0); U = init(xf); t, fac, k, w, pm, net = T.advance(U, xf, g, 0, 0., Te, .9, .1, 0, False, 10**9)
    else: U, xf, I = T.run(init, (0., 1.), N, .5, Te, g, L=L, n0=n0, amax=c0); k, w = I['steps'], I['updates']
    return err(U, xf), w, k, len(T.mesh(0., 1., N, .5, L, n0)[1]), time.perf_counter()-a
def warm(N, n0, sol=0, fix=False):
    """Uniform mesh all the way: start at t0 = n0 dx / c0 from the exact Riemann solution of the two states at the jump, placed on top of the
    initial data. Same inputs as the telescoping start (place of the jump, one Riemann solve)."""
    a = time.perf_counter(); t0 = n0/(N*c0); xf = np.linspace(0, 1, N+1); m = 200; x = (xf[:-1, None]+(np.arange(m)+.5)/m/N).ravel(); p, u, w = P.waves(jl, jr, g); lo, hi = .5+w['L'][1]*t0, .5+w['R'][1]*t0
    W = np.where(x < .5, np.array(lf(x)), np.array(rf(x))); i = (x > lo) & (x < hi); W[:, i] = P.sample(jl, jr, g, (x[i]-.5)/t0); U = P.cons(W, g).reshape(3, N, m).mean(2); I0 = init(xf)
    out = (xf[1:] < lo) | (xf[:-1] > hi); U[:, out] = I0[:, out]
    if fix:             # restore total mass and energy exactly: scale mass and momentum, then energy, of the expanding dense gas
        k = ~out & (xf[1:] <= .5+1e-12); U[:2, k] *= 1-(U[0]-I0[0]).sum()/U[0, k].sum(); U[2, k] *= 1-(U[2]-I0[2]).sum()/U[2, k].sum()
    d = (U-I0).sum(1)/I0.sum(1)[[0, 0, 2]]
    t, fac, k, up, pm, net = T.advance(U, xf, g, 0, t0, Te, .9, .1, sol, False, 10**9); return err(U, xf), up, k, N, time.perf_counter()-a, d
show = lambda name, r: print(f'{name:44s} error {r[0]:+8.3f}%  updates {r[1]:.2e}  steps {r[2]:7d}  start cells {r[3]:5d}  {r[4]:6.2f}s'+(f'  defect mass {r[5][0]:+.1e} energy {r[5][2]:+.1e}' if len(r) > 5 else ''), flush=True)
tele(200, 1, 8); tele(200, 0, 8)
if mode == 'density':          # mean relative density error, the second quantity in the gate (Riemann problem)
    err = lambda U, xf: 100*np.mean(abs(U[0]/P.sample(jl, jr, g, (X(xf)-.5)/Te)[0]-1))
    for N in (400, 800, 1600, 3200, 6400): print(f'N={N}: mean relative density error, uniform {tele(N, 0, 16)[0]:.1f}%  telescope {tele(N, 12, 16)[0]:.1f}%  start from Riemann solution n0=8 {warm(N, 8)[0]:.1f}%'+(f' n0=16 {warm(N, 16)[0]:.1f}%' if N > 400 else ''))
elif mode != 'static':
    for N in (400, 800, 1600, 3200, 6400):
        r = tele(N, 12, 16); u0 = tele(N, 0, 16); n = int(round(N*(r[1]/u0[1])**.5)); n += n % 2; u = tele(n, 0, 16)
        show(f'telescope N={N}', r); show(f'  uniform, same base N={N}  (work 1/{r[1]/u0[1]:.1f})', u0); show(f'  uniform, same work, N={n}', u)
        for n0 in (8, 16):
            if n0*6 < .25*N*.8:
                show(f'  uniform N={N}, start from Riemann solution, n0={n0}', warm(N, n0))
                if mode != 'riemann': show(f'  same, mass and energy restored, n0={n0}', warm(N, n0, fix=True))
if mode == 'static':
    show('telescope N=1600', tele(1600, 12, 16)); show('telescope N=1600 n0=8', tele(1600, 12, 8))
    for N, L, n0 in ((1600, 1, 16), (1600, 2, 16), (1600, 4, 16), (1600, 6, 16), (400, 2, 16), (400, 4, 16), (400, 6, 16), (400, 8, 16), (400, 6, 8), (400, 8, 8), (400, 9, 8), (400, 8, 4), (400, 10, 4)): show(f'static refinement N={N} L={L} n0={n0}', tele(N, L, n0, True))
