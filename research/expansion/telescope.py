"""Telescoping start: a conservative remedy for extreme expansions (Numba, float64).

Around a jump in the initial data the mesh is graded, h = dx/2^l, so that the first cells of the fan carry very little mass.
Level l is removed, by merging its cells in pairs, once sound has crossed 2*n0 of its cells: the fan then still covers n0 cells
of the next level. After L merges the mesh is the uniform mesh dx and the scheme is the ordinary one.
There is one flux per face and merging adds conserved quantities, so mass, momentum and energy are conserved to round-off.
What the method is told: where the initial data jump, and the largest sound speed there. It never sees the exact solution.

Geometry: d = 0 plane, 1 cylindrical, 2 spherical (face area x^d; the pressure gradient is not in divergence form for d > 0,
so there only mass and energy are conserved quantities).
"""
import numpy as np
from numba import njit
from solver import riemann, exact_star

def mesh(a, b, N, xj, L, n0, left=1.3, right=13.):
    """Faces of the graded mesh. Level l covers [xj - left*2*n0*h_l, xj + right*n0*h_l] rounded outwards to cells of level l-1.
    `right` bounds how far the front can run while level l lives, in units of n0 h_l: twice the ratio of shock to sound speed, which
    is at most (g+1)/(g-1) for gas starting at rest, i.e. 12 for gamma = 1.4."""
    dx = (b-a)/N; j = (xj-a)/dx; j = float(round(j)) if abs(j-round(j)) < 1e-9 else j      # j need not be an integer
    f = np.arange(N+1)*1.; lev = np.zeros(N, int)
    for l in range(1, L+1):
        h = 2.**-l; lo = max(0., np.floor((j-left*2*n0*h)/(2*h))*2*h); hi = min(float(N), np.ceil((j+right*n0*h)/(2*h))*2*h)
        old = f; keep = (old[:-1] < lo) | (old[1:] > hi); nf = [old[0]]; nl = []
        for k in range(len(old)-1):
            if keep[k]: nf.append(old[k+1]); nl.append(lev[k])
            else: nf += [.5*(old[k]+old[k+1]), old[k+1]]; nl += [l, l]
        f, lev = np.array(nf), np.array(nl)
    return a+f*dx, lev

def merge(U, xf, lev, l, d):
    """Merge the cells of level l in pairs. U holds densities; volumes are x^(d+1)/(d+1) differences."""
    vol = np.diff(xf**(d+1))/(d+1); Q = U*vol; i = 0; nQ, nx, nl = [], [xf[0]], []; n = len(lev)
    first = np.flatnonzero(lev == l)
    if len(first) == 0: return U, xf, lev
    s, e = first[0], first[-1]+1; assert (e-s) % 2 == 0 and (lev[s:e] == l).all()
    Qm = Q[:, s:e:2]+Q[:, s+1:e:2]; xn = np.concatenate([xf[:s+1], xf[s+2:e+1:2], xf[e+1:]]); ln = np.concatenate([lev[:s], np.full((e-s)//2, l-1), lev[e:]])
    vn = np.diff(xn**(d+1))/(d+1); return np.concatenate([Q[:, :s], Qm, Q[:, e:]], 1)/vn, xn, ln

@njit(cache=True)
def slope(q, h, i):
    """Undivided limited slope: Colella's fourth-order one on uniform stretches, monotonised-central across a change of cell size."""
    a = q[i]-q[i-1]; b = q[i+1]-q[i]
    if a*b <= 0: return 0.
    lim = 2*min(abs(a), abs(b))
    # Widths are differences of rounded face positions, so equal cells differ in the last digits. Neighbouring levels differ by a factor of 2.
    e = 1e-6*h[i]
    if abs(h[i-2]-h[i]) < e and abs(h[i-1]-h[i]) < e and abs(h[i+1]-h[i]) < e and abs(h[i+2]-h[i]) < e:
        def_ = .5*(a+b); m = p = 0.
        x, y = q[i-1]-q[i-2], a
        if x*y > 0: c = .5*(x+y); m = np.sign(c)*min(abs(c), 2*min(abs(x), abs(y)))
        x, y = b, q[i+2]-q[i+1]
        if x*y > 0: c = .5*(x+y); p = np.sign(c)*min(abs(c), 2*min(abs(x), abs(y)))
        return np.sign(def_)*min(abs(2/3*(q[i+1]-q[i-1])-(m+p)/6), lim)
    sa = 2*a*h[i]/(h[i]+h[i-1]); sb = 2*b*h[i]/(h[i]+h[i+1]); w = (h[i]+h[i-1])/(h[i-1]+2*h[i]+h[i+1])
    c = (1-w)*sa+w*sb; return np.sign(c)*min(abs(c), lim)

@njit(cache=True)
def advance(U, xf, g, d, t, tend, cfl, fac, solver, reflect, maxstep):
    """March on a fixed mesh from t to tend. U: rho, rho u, E plus passive densities. Returns t, cfl factor, steps, cell updates, min p
    and the time-integrated flux through the two ends of the domain (net inflow)."""
    nq, n0 = U.shape; G = 4; n = n0+2*G; h = np.empty(n); V = np.empty(n); A = np.empty(n+1); xc = np.empty(n)
    for i in range(n0): h[i+G] = xf[i+1]-xf[i]; xc[i+G] = .5*(xf[i]+xf[i+1]); V[i+G] = (xf[i+1]**(d+1)-xf[i]**(d+1))/(d+1)
    for i in range(n0+1): A[i+G] = xf[i]**d
    for i in range(G):
        h[i] = h[G]; h[n-1-i] = h[n-1-G]; V[i] = V[G]; V[n-1-i] = V[n-1-G]; A[i] = A[G]; A[n-i] = A[n-G]; xc[i] = xc[G]; xc[n-1-i] = xc[n-1-G]
    W = np.zeros((nq, n)); WL = np.zeros((nq, n)); WR = np.zeros((nq, n)); F = np.zeros((nq, n+1)); P = np.zeros(n+1)
    for i in range(n0):
        r = U[0, i]; W[0, i+G] = r; W[1, i+G] = U[1, i]/r; W[2, i+G] = (g-1)*(U[2, i]-.5*U[1, i]**2/r)
        for k in range(3, nq): W[k, i+G] = U[k, i]/r
    lo = G; hi = n-1-G; rest = lambda i, j: abs(W[1, i]) < 1e-15 and abs(W[2, i]/W[2, j]-1) < 1e-13
    while lo < hi and rest(min(lo+3, n-1-G), G): lo += 1
    while hi > lo and rest(max(hi-3, G), n-1-G): hi -= 1
    k = 0; upd = 0; pmin = 1e300; net = np.zeros(nq)
    if lo >= hi: lo = G; hi = n-1-G
    else: lo = max(G, lo-3); hi = min(n-1-G, hi+3)
    while t < tend*(1-1e-14) and k < maxstep:
        for i in range(G):
            for m in range(nq): W[m, i] = W[m, 2*G-1-i]; W[m, n-1-i] = W[m, n-1-G]
            W[1, i] *= -1. if reflect else 1.
        s = 1e300
        for i in range(lo, hi+1): s = min(s, h[i]/(abs(W[1, i])+np.sqrt(g*W[2, i]/W[0, i])))
        dt = min(fac*cfl*s, tend-t)
        for i in range(lo-1, hi+2):
            r, u, p = W[0, i], W[1, i], W[2, i]; c = np.sqrt(g*p/r); dr, du, dp = slope(W[0], h, i), slope(W[1], h, i), slope(W[2], h, i); z = dt/h[i]
            am = -r/(2*c)*(du-dp/(r*c)); a0 = dr-dp/c**2; ap = r/(2*c)*(du+dp/(r*c)); lm, lp = u-c, u+c; geo = .5*dt*d*u/xc[i]
            for s_ in (0, 1):
                y = .5*(1-z*max(lp, 0.)) if s_ == 0 else -.5*(1+z*min(lm, 0.)); big = lp if s_ == 0 else lm
                o0, o1, o2 = r+y*dr, u+y*du, p+y*dp
                for l, a, v1, v2 in ((lm, am, -c/r, c*c), (u, a0, 0., 0.), (lp, ap, c/r, c*c)):
                    if (l > 0) if s_ == 0 else (l < 0): q = .5*z*(big-l)*a; o0 += q; o1 += q*v1; o2 += q*v2
                O = WL if s_ == 0 else WR
                if o0 <= 0 or o2 <= 0: o0, o1, o2 = r, u, p         # fall back to first order rather than clip
                O[0, i] = o0*(1-geo); O[1, i] = o1; O[2, i] = o2*(1-g*geo)
                for m in range(3, nq): O[m, i] = W[m, i]+(.5*(1-z*max(u, 0.)) if s_ == 0 else -.5*(1+z*min(u, 0.)))*slope(W[m], h, i)
        for i in range(lo, hi+2):
            f0, f1, f2, us = riemann(WL[0, i-1], WL[1, i-1], WL[2, i-1], WR[0, i], WR[1, i], WR[2, i], g, solver)
            if d > 0:                                          # split off the pressure: it acts through its difference only
                P[i] = f1-f0*(WL[1, i-1] if f0 >= 0 else WR[1, i])  # upwind momentum; exact for the two flux functions at contacts
                f1 -= P[i]
            F[0, i], F[1, i], F[2, i] = f0, f1, f2
            for m in range(3, nq): F[m, i] = f0*(WL[m, i-1] if f0 >= 0 else WR[m, i])
        for i in range(lo, hi+1):
            j = i-G
            for m in range(nq): U[m, j] -= dt/V[i]*(A[i+1]*F[m, i+1]-A[i]*F[m, i])
            if d > 0: U[1, j] -= dt/h[i]*(P[i+1]-P[i])
            r = U[0, j]; W[0, i] = r; W[1, i] = U[1, j]/r; W[2, i] = (g-1)*(U[2, j]-.5*U[1, j]**2/r); pmin = min(pmin, W[2, i])
            for m in range(3, nq): W[m, i] = U[m, j]/r
        for e, sg in ((G, 1.), (n-G, -1.)):
            if lo <= e <= hi+1:
                for m in range(nq): net[m] += sg*dt*A[e]*F[m, e]
            elif d == 0: net[1] += sg*dt*W[2, e if e == G else e-1]            # gas at rest: only its pressure acts
        t += dt; k += 1; upd += hi-lo+1; fac = min(1., fac*1.05); lo = max(G, lo-3); hi = min(n-1-G, hi+3)
        if not (pmin > 0): break
        while lo < hi and lo+3 <= n-1-G and rest(lo+3, G): lo += 1
        while hi > lo and hi-3 >= G and rest(hi-3, n-1-G): hi -= 1
    return t, fac, k, upd, pmin, net

def levels(L_, R_, g, ncross, Ktarget=4.):
    """How many levels? The gas that ends in the left star state is a fraction kappa = (p*/p_L)^((g+1)/(2g)) of the gas swept by the
    fan head, i.e. K = ncross*kappa cells of initial gas after the head has crossed ncross cells. Choose 2^L >= Ktarget/K.
    Uses only a Riemann solve at the jump, as any Godunov scheme does. (L_: the high-pressure side.)"""
    p, _ = exact_star(*L_, *R_, g); return max(0, int(np.ceil(np.log2(Ktarget/(ncross*(p/L_[2])**((g+1)/(2*g)))))))

def run(init, dom, N, xj, T, g=1.4, d=0, L=0, n0=8, cfl=.9, solver=0, amax=None, reflect=False, times=None, probe=None):
    """init(xf) -> conserved cell averages. amax: largest sound speed at the jump at t = 0. Returns U, xf, info."""
    xf, lev = mesh(*dom, N, xj, L, n0, right=max(13., 2.1*(g+1)/(g-1))); U = init(xf); dx = (dom[1]-dom[0])/N; t = 0.; fac = .1; info = dict(steps=0, updates=0, cells=len(lev), pmin=1e300, track=[], net=np.zeros(len(U)))
    vol = lambda x: np.diff(x**(d+1))/(d+1); info['before'] = (U*vol(xf)).sum(1)
    stops = [2*n0*dx/2**l/amax for l in range(L, 0, -1)] if L else []
    for k, te in enumerate(stops+[T]):
        te = min(te, T); t, fac, s, w, pm, net = advance(U, xf, g, d, t, te, cfl, fac, solver, reflect, 10**9); info['steps'] += s; info['net'] += net; info['updates'] += w; info['pmin'] = min(info['pmin'], pm)
        if not (pm > 0) or t < te*(1-1e-12): raise RuntimeError(f'run failed at t = {t:.4g} of {T:.4g}, smallest pressure {pm:.2e}')
        if probe: info['track'].append(probe(U, xf, t))
        if k < len(stops): U, xf, lev = merge(U, xf, lev, L-k, d)
    info['after'] = (U*vol(xf)).sum(1); info['balance'] = (info['after']-info['before']-info['net'])[:3]/info['before'][[0, 0, 2]]   # momentum is scaled with the mass (sound speed about 1)
    return U, xf, info
