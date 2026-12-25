"""What one merge does. The run loop of telescope.run is repeated here so that every merge can be inspected: change of total mass, momentum and
energy; kinetic energy turned into heat; rise of the dense gas's excess volume function sum(p^(1/g) - rho), in initial cells of the base mesh.
Control: the same merges with the lost kinetic energy taken out again (not conservative), to see what the heating does to the shock."""
import numpy as np, telescope as T, review_scheme as R
g = 1.4
def go(M, N, L, n0, cool=False, show=False):
    A, B = (1., 0., 1.), (10.**-M, 0., 10.**-M); S, rs, ps, us = R.front(A, B, g); Te = .25/S; c0 = g**.5; init = R.riemann_data(A, B, .5, g)
    xf, lev = T.mesh(0., 1., N, .5, L, n0); U = init(xf); t = 0.; fac = .1; s0 = (U*np.diff(xf)).sum(1); worst = np.zeros(3); heat = 0.; exc = 0.
    for k, te in enumerate([2*n0/(N*2**l*c0) for l in range(L, 0, -1)]+[Te]):
        t, fac, *_ = T.advance(U, xf, g, 0, t, te, .9, fac, 0, False, 10**9)
        if k == L: break
        h = np.diff(xf); W = R.prim(U, g); a = (U*h).sum(1); V, xn, ln = T.merge(U, xf, lev, L-k, 0); hn = np.diff(xn); X = R.prim(V, g); b = (V*hn).sum(1); worst = np.maximum(worst, abs(b-a)/s0[[0, 0, 2]]); dq = ((X[2]*hn).sum()-(W[2]*h).sum())/(g-1)
        dense = lambda P_, x, hh: ((P_[2]**(1/g)-P_[0])*hh)[(.5*(x[1:]+x[:-1])-.5 < us*t)].sum(); de = (dense(X, xn, hn)-dense(W, xf, h))*N; tot = dense(W, xf, h)*N
        if show: print(f'   merge {k+1:2d} of level {L-k:2d}: kinetic energy lost / internal energy of the moving gas {dq/((W[2]*h)[abs(W[1]) > 1e-12].sum()/(g-1)):.2e}   excess volume function before {tot:.3e} added {de:+.3e} base cells')
        exc += de; heat += dq
        if cool: V[2] -= mix(U, h, V, hn, xf, xn)
        U, xf, lev = V, xn, ln
    x = .5*(xf[1:]+xf[:-1]); return 100*((R.locate(U[0], x, (rs*B[0])**.5)-.5)/.25-1), worst, heat/s0[2], exc
def mix(U, h, V, hn, xf, xn):
    """Kinetic energy density lost in each merged cell."""
    j = np.searchsorted(xn, .5*(xf[1:]+xf[:-1]))-1; return np.bincount(j, .5*U[1]**2/U[0]*h)/hn-.5*V[1]**2/V[0]
if __name__ == '__main__':
    go(6, 1600, 12, 16, show=True)
    for M, L in ((6, 12), (4, 8)):
        for n0 in (8, 16):
            for N in (400, 1600, 6400):
                e, w, q, ex = go(M, N, L, n0); ec = go(M, N, L, n0, cool=True)[0]
                print(f'M={M} n0={n0:2d} N={N:5d}: worst change in one merge, mass {w[0]:.0e} momentum {w[1]:.0e} energy {w[2]:.0e} | heat/total energy {q:.1e} | excess volume function added by merging {ex:+.1e} cells | shock error {e:+.4f}%, with the merge heat removed {ec:+.4f}%', flush=True)
