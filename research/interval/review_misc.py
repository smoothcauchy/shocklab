"""Smaller referee checks. usage: review_misc.py obstruction|constant|stage|density"""
import sys, dual, high as H, jax.numpy as jnp, numpy as np
g = 5/3; w = sys.argv[1]; f = lambda V, p0: (lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g)); T = .6/(2*np.pi)
if w == 'obstruction':   # two smooth isentropic states with identical averages of (rho, m, E) in EVERY cell, whatever the stencil
    X, G = np.polynomial.legendre.leggauss(20); s = 1.
    for k in (2, 4, 6):
        for N in (20, 40, 80):
            h = 1/N; x = (np.arange(N)[:, None]+.5+.5*X)*h; a = (2*np.pi)**-k; av = lambda q: (q*G).sum(1)/2; uA = s*x; uB = s*x-a*h**k*np.sin(2*np.pi*x/h); d = .5*(av(uB**2)-av(uA**2)); thB = 1e-12; thA = thB+d.mean()
            print(f'C^{k} class N={N}: max|diff m| {abs(av(uA)-av(uB)).max():.1e} max|diff E| {abs(thA+.5*av(uA**2)-thB-.5*av(uB**2)).max():.1e} thermal energies {thA:.3e} and {thB:.0e}; predicted gap {s*a*h**(k+1)/(2*np.pi)+a*a*h**(2*k)/4:.3e}')
if w == 'constant':
    for V in (0., 10.):
        for C in (.5, 1., 2., 10., 100.):
            o = []
            for N in (100, 200): B, W, k, n, *_ = H.march(H.averages(f(V, 1e-6), N), 1/N, g, T, .5, C, 'interval', H.periodic); W = np.asarray(W); o.append((W[2]/W[0]**g/1e-6).max())
            print(f'sine V={V:g} p0=1e-6 C={C:g}: max S/S0 at N=100, 200: {o[0]:.4g} {o[1]:.4g}', flush=True)
if w == 'stage':
    for p0 in (1e-2, 1e-6, 1e-10):
        for N in (50, 100, 200): o = [H.sine(N, p0, 'interval', when=c) for c in ('step', 'stage')]; print(f'sine at rest p0={p0:.0e} N={N}: closure per step S max {o[0][0]:.4g} min {o[0][1]:.4g} clip {o[0][4]:.1e} | per stage S max {o[1][0]:.4g} min {o[1][1]:.4g} clip {o[1][4]:.1e}', flush=True)
if w == 'density':
    p0 = 1e-2; run = lambda N, m: H.march(H.averages(f(0., p0), N), 1/N, g, T, .5, 1., m, H.periodic)[:2]; ref = {m: np.asarray(run(1600, m)[0]) for m in ('interval', 'standard')}
    print('two references differ by', abs(ref['interval'][0]-ref['standard'][0]).mean())
    for N in (50, 100, 200, 400):
        for m in ('standard', 'dual1e-3', 'deaverage', 'interval'):
            B, W = map(np.asarray, run(N, m)); r = ref['interval'][0].reshape(N, -1).mean(1); print(f'warm sine p0=1e-2 N={N} {m:9s} mean|rho error| {abs(B[0]-r).mean():.2e} max {abs(B[0]-r).max():.2e} max|S/S0-1| {abs(W[2]/W[0]**g/p0-1).max():.1e}', flush=True)
