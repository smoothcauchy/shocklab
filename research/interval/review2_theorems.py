"""Attack 3: Theorems 3, 5 and 6 against the code. usage: review2_theorems.py hyp V frac Ns | subcell | limit Ns
hyp     : hypothesis of Theorem 5. Closure switched off (C2 huge); max |(X-K) - exact| for the cold sine, its order in h, and its ratio to the width with C2 = 1.
subcell : size of X - K for exact averages when the entropy varies (Theorem 5 assumes it does not), and with the full second-order heat term in K.
limit   : Theorem 6. L1 distance between the pressure in the fluxes, the adiabatic pressure and (gamma-1) top in a flow with shocks; most negative top and bank."""
import sys, review2_lib as L, scheme as S, numpy as np, jax, jax.numpy as jnp
w = sys.argv[1]
if w == 'hyp':
    V, frac, Ns = float(sys.argv[2]), float(sys.argv[3]), [int(v) for v in sys.argv[4].split(',')]; g = 5/3; T = frac/(2*np.pi)
    def exact(N, p0):
        x = (np.arange(N)[:, None]+.5+.5*L.GX)/N; y = (x-V*T) % 1; a = y-T*np.sin(2*np.pi*y)
        for _ in range(500): a = a-(a+T*np.sin(2*np.pi*a)-y)/(1+2*np.pi*T*np.cos(2*np.pi*a))
        r = 1/(1+2*np.pi*T*np.cos(2*np.pi*a)); u = V+np.sin(2*np.pi*a); m = lambda q: (q*L.GW).sum(1)/2; p = p0*r**g; return jnp.asarray(np.stack([m(r), m(r*u), m(p/(g-1)+.5*r*u*u), m(r)*p0**(1/(g+1))]))
    xk = lambda A: (lambda b: (np.asarray(b[2]-b[4]-b[5]-b[6])[L.NG:-L.NG], np.asarray(b[7])[L.NG:-L.NG]))(S.budget(L.periodic(A, 0.), g))
    for p0 in (1e-2, 1e-6, 1e-14):
        old = None
        for N in Ns:
            S.C2 = 1e30; jax.clear_caches(); B = L.solve(L.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, g), N), 1/N, g, T, .5, L.periodic, 'new')[0]; S.C2 = 1.; n, wd = xk(B); e, _ = xk(exact(N, p0)) if p0 < 1e-5 else (n*np.nan, 0); d = abs(n-e).max(); o = '' if old is None else f' order {np.log2(old/d):.2f}'; old = d
            print(f'V={V:g} t={frac:g} caustic p0={p0:.0e} N={N:4d}: max|X-K-exact| {d:.2e}{o} | max|X-K|/width {np.max(abs(n)/wd):.3f} (exact averages {np.max(abs(e)/wd):.3f}) | min top {np.asarray(B[2]-.5*B[1]**2/B[0]).min():.1e}', flush=True)
if w == 'subcell':
    g = 1.4
    for name, pf in (('uniform entropy', lambda x, r: r**g), ('varying entropy', lambda x, r: 1+.2*np.cos(2*np.pi*x))):
        for N in (50, 100, 200, 400):
            A = L.averages(lambda x: ((r := 1+.2*np.sin(2*np.pi*x)), .3*np.sin(2*np.pi*x+1), pf(x, r), g), N); r, v, top, pa, ea, k, ac, wd = S.budget(A, g); R = A[3]; dR, dr = (.5*(S.right(q)-S.left(q)) for q in (R, r))
            heat = (g*(g+1)*R**(g-1)/r*dR**2-2*(g+1)*R**g/r**2*dR*dr+2*R**(g+1)/r**3*dr**2)/(24*(g-1)); print(f'{name} N={N:4d}: max|X-K| {float(abs(top-ea-k-ac).max()):.2e} with the full heat term {float(abs(top-ea-k-heat).max()):.2e} | width {float(wd.min()):.1e}', flush=True)
if w == 'limit':
    g = 5/3
    for V, p0 in ((0., 1e-10), (10., 1e-6)):
        for N in map(int, sys.argv[2].split(',')):
            A = L.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, g), N); B, st, ex, _ = L.solve(A, 1/N, g, .3, .5, L.periodic, 'new'); r, v, top, pa, ea, k, ac, wd = S.budget(B, g); pb = (g-1)*jnp.clip(top-k, ea, ea+2*S.near_max(ac)); pt = (g-1)*top; l1 = lambda q: float(jnp.mean(abs(q)))
            print(f'V={V:g} p0={p0:.0e} N={N:4d} t=.3: L1(pbar - p_total) {l1(pb-pt):.2e} L1(pa - p_total) {l1(pa-pt):.2e} L1(K+width) {l1(k+ac+wd):.2e} | over the run, in units of rho (max u - min u)^2: min top {float(ex[0]):.1e}, bank between {float(ex[1]):.1e} and {float(ex[2]):.1e}', flush=True)
