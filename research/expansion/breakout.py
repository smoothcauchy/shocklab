"""Shock breakout: the extreme jump is created during the run. A strong shock crosses dense gas (rho 1, p 1e-M) from x = 0.3 and
reaches thin gas (rho 1e-M, p 1e-M) at x = 0.5. From then on the exact solution is the Riemann problem (shocked gas | thin gas).

The telescope is used in both directions. Level l+1 is added around the material jump when the shock enters level l (the gas there
is still undisturbed, so splitting cells is exact); levels are removed on the usual clock, started when the shock arrives.
The jump position is known from the initial data; the arrival time and the sound speed behind the shock are read from the solution."""
import numpy as np
from common import P
import telescope as T

def split(U, xf, lev, l, lo, hi):
    """Split the level l-1 cells inside [lo, hi] in two, keeping their (uniform) state."""
    c = .5*(xf[1:]+xf[:-1]); s = (c > lo) & (c < hi) & (lev == l-1); rep = np.where(s, 2, 1); nU = np.repeat(U, rep, axis=1); nl = np.repeat(np.where(s, l, lev), rep)
    return nU, np.sort(np.concatenate([xf, c[s]])), nl

def setup(M, g=1.4):
    e = 10.**-M; p2 = 1.; r2 = ((g+1)*p2+(g-1)*e)/((g-1)*p2+(g+1)*e); D = np.sqrt(((g+1)*p2+(g-1)*e)/2); u2 = D*(1-1/r2)      # shock into rho 1, p e at rest
    A, B, C = (r2, u2, p2), (1., 0., e), (e, 0., e); w = P.waves(A, C, g); S = w[2]['R'][1]; return A, B, C, .2/D, .2/D+.25/S, w, S

def run(M, N, L, n0, solver=0, left=1.3, right=18., g=1.4, cfl=.9):
    A, B, C, t1, Te, w, S = setup(M, g); xf = np.linspace(0, 1, N+1); x = .5*(xf[1:]+xf[:-1]); lev = np.zeros(N, int); dx = 1/N
    U = P.cons(np.array([np.where(x < .3, a, np.where(x < .5, b, c)) for a, b, c in zip(A, B, C)]), g); vol = np.diff; before = (U*vol(xf)).sum(1); net = np.zeros(3)
    ext = lambda l: (.5-np.ceil(left*n0)*2*dx/2**l, min(1., .5+np.ceil(right*n0/2)*2*dx/2**l)); t = 0.; fac = .1; steps = upd = 0; cur = 0; arrived = None; amax = 0
    while t < Te*(1-1e-13):
        x = .5*(xf[1:]+xf[:-1]); u = U[1]/U[0]; moving = np.abs(u) > 1e-3*np.abs(u).max(); front = x[np.where(moving)[0][-1]]
        if arrived is None and front > .5: arrived = t; c = np.sqrt(g*(g-1)*(U[2]-.5*U[1]*u)/U[0]); amax = c[(x < .5) & (x > ext(max(cur, 1))[0])].max(); cur_drop = cur
        if arrived is None:
            while cur < L and front > (ext(cur)[0] if cur else .5-4*np.ceil(left*n0)*dx/2): cur += 1; U, xf, lev = split(U, xf, lev, cur, *ext(cur))
            stop, chunk = Te, 1
        else:
            while cur and t >= arrived+2*n0*dx/2**cur/amax*(1-1e-12): U, xf, lev = T.merge(U, xf, lev, cur, 0); cur -= 1
            stop, chunk = (min(Te, arrived+2*n0*dx/2**cur/amax) if cur else Te), 10**9
        if L == 0: stop, chunk = Te, 10**9
        t, fac, k, w_, pm, nt = T.advance(U, xf, g, 0, t, stop, cfl, fac, solver, False, chunk); steps += k; upd += w_; net += nt
        if not pm > 0: raise SystemExit('negative pressure')
    after = (U*vol(xf)).sum(1); return U, xf, dict(steps=steps, updates=upd, balance=(after-before-net)/before[[0, 0, 2]], arrived=arrived, t1=t1, Te=Te, S=S, w=w, amax=amax)
