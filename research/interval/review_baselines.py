"""Referee baselines: point-value finite-difference WENO5 and PLM (probes/core_jax.py, periodic) on the smooth and contact tests,
to see whether the 'standard' mode of high.py is a fair stand-in for a conventional scheme. usage: review_baselines.py wave|contact|sine|pulse N[,N..]"""
import sys, high as H, jax.numpy as jnp, numpy as np
J = H.J; J.pad = lambda U, n: jnp.pad(U, ((0, 0), (n, n)), mode='wrap')
def fd(f, N, g, T, kind='weno', cfl=.5):
    """Point values for WENO, averages for PLM. dt is cut with N so that the third-order time error does not dominate."""
    x = (np.arange(N)+.5)/N
    if kind == 'weno': r, u, p, s, _ = f(x); U = jnp.asarray(np.stack([r*np.ones(N), r*u*np.ones(N), p/(g-1)+.5*r*u*u*np.ones(N)])); cfl = cfl*(25/N)**(2/3)
    else: U = H.averages(f, N)[:3]
    V, k, t = J.march(U, 1/N, g, T, cfl, (2., 1.), kind); return np.asarray(U), np.asarray(V), np.asarray(J.prim(V, g))
def show(name, N, kind, f, g, T, S0=None, exact=None):
    U, V, W = fd(f, N, g, T, kind); o = 'FAILED' if not np.isfinite(V).all() else ''
    if not o and S0 is not None: s = W[2]/W[0]**g/S0; o += f'max|S/S0-1| {abs(s-1).max():.2e} '
    if not o or exact: o += (f'mean|rho error| {abs(V[0]-U[0]).mean():.2e} ' if T == 1. else '')+f'max|p-1| {abs(W[2]-1).max():.2e} max|u-1| {abs(W[1]-1).max():.2e}' if exact else ''
    print(f'{name} N={N:4d} {kind:5s} {o}', flush=True)
if __name__ == '__main__':
    for N in map(int, sys.argv[2].split(',')):
        w = sys.argv[1]
        if w == 'wave': g = 1.4; [show('entropy wave', N, k, lambda x: ((r := 1+.5*np.sin(2*np.pi*x)), 1., 1.+0*x, 0*x, g), g, 1., exact=True) for k in ('weno', 'plm')]
        if w == 'contact':
            g = 1.4; f = lambda x: (np.where(abs(x-.5) < .25, 1., 1e-3), 1., 1.+0*x, 0*x, g); [show('contact 1:0.001', N, k, f, g, 1. if k == 'x' else .5, exact=True) for k in ('weno', 'plm')]
        if w == 'sine':
            for V, p0 in ((0., 1e-2), (10., 1e-2), (0., 1e-4)): g = 5/3; show(f'sine V={V:g} p0={p0:.0e}', N, 'weno', lambda x: (1.+0*x, V+np.sin(2*np.pi*x), p0+0*x, 0*x, g), g, .6/(2*np.pi), S0=p0)
        if w == 'pulse':
            for M in (1, 10, 100): g = 1.4; c = np.sqrt(g); show(f'pulse Mach {M}', N, 'weno', lambda x: ((r := 1+.2*np.exp(-((x-.5)/.08)**2)), M*c, r**g, 0*x, g), g, 1/(M*c+3), S0=1.)
