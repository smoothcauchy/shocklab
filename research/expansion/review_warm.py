"""Uniform mesh started from the exact Riemann solution of the two states at the jump at t0 = n0 dx / c0, in the independent scheme (M = 6).
Mass and energy of the expanding dense gas are scaled so that the totals of the initial data are kept to round-off. Reference for the
gradient problem: the author's Lagrangian value, confirmed by review_reference.py. usage: review_warm.py riemann|gradient"""
import sys, numpy as np, problems as Q, review_scheme as R
g = 1.4; c0 = g**.5; name = sys.argv[1]; con = lambda W: np.array([W[0], W[0]*W[1], W[2]/(g-1)+.5*W[0]*W[1]**2])
if name == 'gradient': l, r, _, Te = Q.make(name, 6); s = [float(np.load(f'results/ref_{name}_M6_{k}.npz')['shock']) for k in (2, 3)]; ref = 2*s[1]-s[0]
else: l, r = (lambda x: np.array([1+0*x, 0*x, 1+0*x])), (lambda x: np.array([1e-6+0*x, 0*x, 1e-6+0*x])); ref = .75; Te = .25/R.front((1., 0., 1.), (1e-6, 0., 1e-6), g)[0]
h = np.array([.5]); A, B = (tuple(float(v[0]) for v in f(h)) for f in (l, r)); S, rs, ps, us = R.front(A, B, g); ca = np.sqrt(g*A[2]/A[0]); level = 5e-6 if name == 'gradient' else None
def exact(x, t):
    """Left rarefaction, contact, right shock, laid over the initial data."""
    z = (x-.5)/t; W = np.where(x < .5, l(x), r(x)); c = 2/(g+1)*ca-(g-1)/(g+1)*z; tail = us-ca*(ps/A[2])**((g-1)/(2*g)); f = (z > -ca) & (z <= tail); W[:, f] = A[0]*(c[f]/ca)**(2/(g-1)), (z+c)[f], A[2]*(c[f]/ca)**(2*g/(g-1))
    a = (z > tail) & (z < us); b = (z >= us) & (z < S); W[:, a] = np.array([A[0]*(ps/A[2])**(1/g), us, ps])[:, None]; W[:, b] = np.array([rs, us, ps])[:, None]; return W
for n0 in (4, 8, 16):
    e = []
    for N in (400, 800, 1600, 3200, 6400):
        if n0*6 > .2*N: e.append('   --  '); continue
        t0 = n0/(N*ca); xf = np.linspace(0, 1, N+1); m = 200; x = (xf[:-1, None]+(np.arange(m)+.5)/m/N).ravel(); av = lambda W: con(W).reshape(3, N, m).mean(2); I0 = av(np.where(x < .5, l(x), r(x))); U = av(exact(x, t0))
        k = (xf[1:] <= .5+1e-12) & (xf[:-1] >= .5-ca*t0); U[:2, k] *= 1-(U[0]-I0[0]).sum()/U[0, k].sum(); U[2, k] *= 1-(U[2]-I0[2]).sum()/U[2, k].sum(); start = U.copy()
        V, xg, I = R.solve(lambda _: start, N, .5, Te, g, ca, t0=t0); y = .5*(xf[1:]+xf[:-1]); p = R.locate(R.prim(V, g)[2], y, 5e-6) if name == 'gradient' else R.locate(V[0], y, (rs*B[0])**.5); e.append(f'{100*(p-ref)/(ref-.5):+.3f}%')
    print(f'{name}: independent scheme, uniform mesh, start from Riemann solution n0={n0:2d}, N=400..6400: '+' '.join(e), flush=True)
