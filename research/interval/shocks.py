"""Shock tests of high.py. usage: shocks.py noh|names N[,N..]"""
import sys, high as H, jax.numpy as jnp, numpy as np
P = H.P
C = {'sod': ((1., 0., 1.), (.125, 0., .1), 1.4, .2, .5, (0, 1)), 'lax': ((.445, .698, 3.528), (.5, 0., .571), 1.4, .14, .5, (0, 1)), 'collision': ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 1.4, .035, .4, (0, 1)),
     'strong': ((1., 0., 1000.), (1., 0., .01), 1.4, .012, .5, (0, 1)), 'leblanc': ((1., 0., 2/30), (1e-3, 0., 2/3e10), 5/3, 6., 3., (0, 9))}
for m in (4, 6): L, R = (1., 0., 1.), (10.**-m, 0., 10.**-m); C[f'1e{m}'] = (L, R, 1.4, .25/P.waves(L, R, 1.4)[2]['R'][1], .5, (0, 1))
V = (('standard', 'stage'), ('interval', 'stage'), ('interval', 'step')); lab = lambda m, w: 'std' if m == 'standard' else w
def tube(n, N, mode, when, cfl=.6, c=1.):
    L, R, g, T, x0, dom = C[n]; xf = np.linspace(*dom, N+1); x = .5*(xf[1:]+xf[:-1]); dx = xf[1]-xf[0]; W = np.where(x < x0, np.array(L)[:, None], np.array(R)[:, None])
    A = jnp.asarray(np.concatenate([P.cons(W, g), (W[0]*(W[2]/W[0]**g)**(1/(g+1)))[None]])); B, W, k, h, up, dn = H.march(A, dx, g, T, cfl, c, mode, H.outflow, False, True, when); r = np.asarray(B[0]); W = np.asarray(W)
    if not np.isfinite(r).all(): return None
    ex = P.sample(L, R, g, (x-x0)/T); w = P.waves(L, R, g)[2]['R']; mid = np.sqrt(w[3]*R[0]); i = np.where(r > mid)[0][-1]; f = np.log(r[i]/mid)/np.log(r[i]/r[i+1])
    st = P.star(L, R, g)[0]; tv = lambda q: np.abs(np.diff(q)).sum(); return np.sum(abs(r-ex[0]))/ex[0].sum(), np.mean(abs(r-ex[0])/ex[0]), (x[i]+f*dx-x0-w[1]*T)/(w[1]*T), np.mean(abs(W[2]-ex[2]))/np.mean(ex[2]), tv(r)/tv(ex[0]), float(up), float(dn)
def noh(N, mode, when, p0=1e-6, g=5/3, T=.6, c=1.):
    A = jnp.asarray(np.stack([np.ones(N), -np.ones(N), np.full(N, p0/(g-1)+.5), np.full(N, p0**(1/(g+1)))])); B, W, k, h, up, dn = H.march(A, 1/N, g, T, .6, c, mode, H.wall, False, True, when); W = np.asarray(W); x = (np.arange(N)+.5)/N; ex = np.where(x < T/3, 4., 1.); m = (x > .06) & (x < .16)
    return np.mean(abs(W[0]-ex)), W[0][0], W[0][m].mean(), W[2][m].mean(), float(up), float(dn)
if __name__ == '__main__':
    for n in sys.argv[1].split(','):
        for N in map(int, sys.argv[2].split(',')):
            for m, c in V:
                if n == 'noh': o = noh(N, m, c); print(f'noh N={N} {lab(m, c):6s} L1 {o[0]:.2e} wall rho {o[1]:.3f} plateau {o[2]:.4f} p {o[3]:.4f} entropy added {o[4]:.1e} removed {o[5]:.1e}', flush=True)
                else: o = tube(n, N, m, c); print(f'{n:9s} N={N} {lab(m, c):6s}', 'FAILED' if o is None else f'E1 {o[0]:.3e} E_GR {o[1]:.3e} p {o[3]:.3e} x_shock {o[2]:+.2e} TV {o[4]:.3f} entropy added {o[5]:.1e} removed {o[6]:.1e}', flush=True)
