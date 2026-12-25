"""What the telescoping start must be told, and what happens when it is told slightly wrong. M = 6, telescope.py, n0 = 16, L = 12.
usage: review_sens.py place | layer | frame | mirror | two | smear w_cells        Errors in percent of the exact shock distance."""
import sys, numpy as np, telescope as T, review_scheme as R
g = 1.4; M = 6; A, B = (1., 0., 1.), (1e-6, 0., 1e-6); S, rs, _, us = R.front(A, B, g); Te = .25/S; c0 = g**.5; mid = (rs*B[0])**.5
X = lambda xf: .5*(xf[1:]+xf[:-1])
def run(init, N, xj, L, n0=16, t=Te): return T.run(init, (0., 1.), N, xj, t, g, L=L, n0=n0, amax=c0)
def base(f, N):
    """Initial data known only as averages over the base cells: refined cells inherit them."""
    c = f(np.linspace(0, 1, N+1)); return lambda xf: c[:, np.clip((X(xf)*N).astype(int), 0, N-1)]
if sys.argv[1] == 'place':
    for N in (400, 1600):
        for o in (0., .002, .005, .01, .02, .05, .2, .5):
            f = R.riemann_data(A, B, .5+o/N, g); e = []
            for data in (f, base(f, N)): U, xf, I = run(data, N, .5, 12); e.append(100*((R.locate(U[0], X(xf), mid)-.5-o/N)/.25-1))
            U, xf, I = run(f, N, .5, 0); u = 100*((R.locate(U[0], X(xf), mid)-.5-o/N)/.25-1)
            print(f'N={N} true jump {o:5.3f} base cells right of the stated one: error {e[0]:+7.2f}% (fine initial data)  {e[1]:+7.2f}% (base-cell averages only)  uniform {u:+7.2f}%', flush=True)
if sys.argv[1] == 'frame':
    for v in (-5., -3., -1., 0., 1., 3., 5.):
        a, b = (1., v, 1.), (1e-6, v, 1e-6); xj = .5-.02*v; e = []; xj = round(xj*400)/400
        for L in (0, 12):
            for N in (400, 1600, 6400): U, xf, I = run(R.riemann_data(a, b, xj, g), N, xj, L); e.append(100*(R.locate(U[0], X(xf), mid)-xj-(S+v)*Te)/.25 if np.isfinite(U).all() else np.nan)
        print(f'both gases moving at {v:+.0f}: uniform '+' '.join(f'{q:+7.2f}' for q in e[:3])+'   telescope '+' '.join(f'{q:+7.3f}' for q in e[3:])+'   (N = 400, 1600, 6400)', flush=True)
if sys.argv[1] == 'layer':      # is the large error of 'place' with base-cell data a fault of the method, or the true answer for those data?
    f = base(R.riemann_data(A, B, .5+.002/1600, g), 1600)
    for N, n0, L in ((1600, 16, 12), (3200, 16, 12), (6400, 16, 12), (6400, 32, 12), (12800, 16, 11)): U, xf, I = run(f, N, .5, L, n0); print(f'N={N} n0={n0}: shock {100*((R.locate(U[0], X(xf), mid)-.5)/.25-1):+.2f}% from the sharp-jump solution', flush=True)
if sys.argv[1] == 'mirror':     # the same problem with the thin gas on the left: the refined zone reaches 13 n0 cells to the right, 2.6 n0 to the left
    for N in (400, 1600, 6400):
        e = [100*((.5+R.locate(run(R.riemann_data(B, A, .5, g), N, .5, L)[0][0, ::-1], -X(np.linspace(0, 1, N+1))[::-1], mid))/.25-1) for L in (0, 12)]
        print(f'N={N} thin gas on the left: uniform {e[0]:+.2f}%  telescope {e[1]:+.2f}%', flush=True)
if sys.argv[1] == 'two':
    def f(xf): r = R.riemann_data(A, B, .5, g)(xf); l = R.riemann_data(B, A, .35, g)(xf); return np.where(X(xf) < .42, l, r)
    for N in (400, 1600, 6400):
        U, xf, I = run(f, N, .5, 12); x = X(xf); print(f'N={N} dense slab, jumps at 0.35 and 0.5, second one refined: right shock {100*((R.locate(U[0], x, mid)-.5)/.25-1):+.2f}%, left shock {100*((.35-(-R.locate(U[0, ::-1], -x[::-1], mid)))/.25-1):+.2f}%', flush=True)
if sys.argv[1] == 'smear':      # reference: the independent scheme on base meshes N = 3200 and 6400 (n0 = 32, L = 10), which resolve the ramp
    from lagrange import averages
    w = float(sys.argv[2])/1600; q = lambda x: 10**(-6*np.clip((x-.5)/w+.5, 0, 1)); prof = lambda x: (q(x), 0*x, q(x)); m = 64
    def init(xf): x = xf[:-1, None]+(np.arange(m)+.5)/m*np.diff(xf)[:, None]; r = q(x).mean(1); return np.array([r, 0*r, r/(g-1)])
    where = lambda U, xf: R.locate(R.prim(U, g)[2], X(xf), 5e-6); s = []
    for N in (1600, 3200): U, xf, I = R.solve(init, N, .5, Te, g, c0, L=10, n0=24); s.append(where(U, xf))
    ref = s[1]; print(f'jump spread over {w*1600:g} cells of N=1600 (log-linear): reference front {s[0]:.5f} {s[1]:.5f}', flush=True)
    for L in (0, 12): print(f'  L={L:2d} errors at N=400, 1600, 6400: '+' '.join(f'{100*(where(*run(init, N, .5, L)[:2])-ref)/.25:+.2f}%' for N in (400, 1600, 6400)), flush=True)
