"""Finite-volume laboratory for extreme expansions (Numba, float64). Lengths are in cells: dx = 1, interface at x = 0.

For Riemann data on an unbounded grid the discrete solution depends only on (cell, step), never on N. One long run
therefore contains the result of every coarser grid: the grid with N cells per unit length, stopped at time T, is this
run at time t = N*T. `march` records the shock position whenever t passes one of the requested values.

Schemes (all conservative in mass, momentum and total energy):
  recon   0 first order | 1 PLM of the planning probe (fourth-order limited slopes, characteristic tracing)
  solver  0 HLLC | 1 exact Godunov | 2 HLL | 3 HLLC with wave speeds from the exact star pressure
Passive tracers follow the mass flux: q0 = Y, the mass fraction of left gas, q1 = Lagrangian label x(0).
"""
import numpy as np, numba as nb
from numba import njit
TINY = 1e-300

@njit(cache=True, fastmath=False)
def exact_star(rl, ul, pl, rr, ur, pr, g):
    """Star pressure and velocity: Newton in log p from the two-rarefaction guess, with step limit and bisection safeguard."""
    cl = np.sqrt(g*pl/rl); cr = np.sqrt(g*pr/rr); z = (g-1)/(2*g)
    num = cl+cr-.5*(g-1)*(ur-ul)
    if num <= 0: return TINY, .5*(ul+ur)
    lp = np.log(num/(cl/pl**z+cr/pr**z))/z; a = -700.; b = 700.
    for _ in range(100):
        p = np.exp(lp); f = ur-ul; d = 0.
        for r, pk, c in ((rl, pl, cl), (rr, pr, cr)):
            if p > pk:
                A = 2/((g+1)*r); B = (g-1)/(g+1)*pk; q = np.sqrt(A/(p+B)); f += (p-pk)*q; d += q*(1-.5*(p-pk)/(p+B))
            else:
                h = (p/pk)**z; f += 2*c/(g-1)*(h-1); d += h*c/(g*p)
        if f > 0: b = lp
        else: a = lp
        new = lp-min(2., max(-2., f/(d*p)))
        if abs(new-lp) < 1e-13: lp = new; break
        if not (a < new < b): new = .5*(a+b)
        lp = new
    p = np.exp(lp)
    def_ = 0.
    for s, r, pk, c in ((-1., rl, pl, cl), (1., rr, pr, cr)):
        if p > pk: def_ += s*(p-pk)*np.sqrt(2/((g+1)*r)/(p+(g-1)/(g+1)*pk))
        else: def_ += s*2*c/(g-1)*((p/pk)**z-1)
    return p, .5*(ul+ur)+.5*def_

@njit(cache=True)
def sample0(rl, ul, pl, rr, ur, pr, g):
    """Exact Riemann solution on the ray x/t = 0."""
    p, u = exact_star(rl, ul, pl, rr, ur, pr, g); s = 1. if u >= 0 else -1.
    if u >= 0: r, v, pk = rl, ul, pl
    else: r, v, pk = rr, -ur, pr
    us = s*u; c = np.sqrt(g*pk/r)            # mirrored so that the wave runs to the left
    if p > pk:
        if v-c*np.sqrt((g+1)/(2*g)*p/pk+(g-1)/(2*g)) >= 0: return r, s*v, pk, u
        z = (g-1)/(g+1); return r*(p/pk+z)/(z*p/pk+1), u, p, u
    if v-c >= 0: return r, s*v, pk, u
    cs = c*(p/pk)**((g-1)/(2*g))
    if us-cs <= 0: return r*(p/pk)**(1/g), u, p, u
    k = 2/(g+1)+(g-1)/(g+1)*v/c; return r*k**(2/(g-1)), s*c*k, pk*k**(2*g/(g-1)), u

@njit(cache=True)
def riemann(rl, ul, pl, rr, ur, pr, g, kind):
    """Returns the flux (mass, momentum, energy) and the contact speed."""
    El = pl/(g-1)+.5*rl*ul*ul; Er = pr/(g-1)+.5*rr*ur*ur
    if kind == 1:
        r, u, p, us = sample0(rl, ul, pl, rr, ur, pr, g)
        return r*u, r*u*u+p, u*(g/(g-1)*p+.5*r*u*u), us
    cl = np.sqrt(g*pl/rl); cr = np.sqrt(g*pr/rr)
    ps = max(0., .5*(pl+pr)-.125*(ur-ul)*(rl+rr)*(cl+cr))
    sl = ul-cl*(np.sqrt(1+(g+1)/(2*g)*(ps/pl-1)) if ps > pl else 1.); sr = ur+cr*(np.sqrt(1+(g+1)/(2*g)*(ps/pr-1)) if ps > pr else 1.)
    if kind == 3: ps, _ = exact_star(rl, ul, pl, rr, ur, pr, g); sl = ul-cl*(np.sqrt(1+(g+1)/(2*g)*(ps/pl-1)) if ps > pl else 1.); sr = ur+cr*(np.sqrt(1+(g+1)/(2*g)*(ps/pr-1)) if ps > pr else 1.)
    if kind == 2: sl = min(sl, ur-cr); sr = max(sr, ul+cl)
    sm = (pr-pl+rl*ul*(sl-ul)-rr*ur*(sr-ur))/(rl*(sl-ul)-rr*(sr-ur))
    if sl >= 0: return rl*ul, rl*ul*ul+pl, ul*(El+pl), sm
    if sr <= 0: return rr*ur, rr*ur*ur+pr, ur*(Er+pr), sm
    if kind == 2:
        w = 1/(sr-sl)
        return (w*(sr*rl*ul-sl*rr*ur+sl*sr*(rr-rl)), w*(sr*(rl*ul*ul+pl)-sl*(rr*ur*ur+pr)+sl*sr*(rr*ur-rl*ul)),
                w*(sr*ul*(El+pl)-sl*ur*(Er+pr)+sl*sr*(Er-El)), sm)
    if sm >= 0: r, u, p, E, s = rl, ul, pl, El, sl
    else: r, u, p, E, s = rr, ur, pr, Er, sr
    k = r*(s-u)/(s-sm); Es = k*(E/r+(sm-u)*(sm+p/(r*(s-u))))
    return r*u+s*(k-r), r*u*u+p+s*(k*sm-r*u), u*(E+p)+s*(Es-E), sm

@njit(cache=True)
def mc4(q, i):
    """Colella (1985) fourth-order monotonised-central slope."""
    def two(j):
        a = q[j]-q[j-1]; b = q[j+1]-q[j]; c = .5*(a+b); l = 2*min(abs(a), abs(b)) if a*b > 0 else 0.
        return np.sign(c)*min(abs(c), l), c, l
    m = two(i-1)[0]; s, c, l = two(i); p = two(i+1)[0]
    return np.sign(c)*min(abs(2/3*(q[i+1]-q[i-1])-(m+p)/6), l)

@njit(cache=True)
def step(U, W, lo, hi, dt, g, recon, solver, WL, WR, F, ent=0, delta=.1):
    """One step on cells lo..hi (the rest is at rest). U: rho, rho u, E, rho q0, rho q1. W: rho, u, p, q0, q1.
    ent > 0 needs a sixth variable U[5] = phi = p^(1/gamma), transported conservatively. Where the flow is judged smooth the
    pressure is phi^gamma; the rest of E, Q = E - rho u^2/2 - p/(gamma-1), stays in E and moves with the gas as unresolved kinetic
    energy. Elsewhere phi is reset from E, which releases Q as heat. E itself is always updated in flux form.
      1 smooth = mostly left gas (an oracle, for diagnosis) | 2 smooth = no compression with a pressure jump above delta
      3 as 1, but Q is thrown away (not conservative, for diagnosis)"""
    nq = U.shape[0]
    for i in range(lo-1, hi+2):
        if recon == 0:
            for k in range(nq): WL[k, i] = WR[k, i] = W[k, i]
            continue
        r, u, p = W[0, i], W[1, i], W[2, i]; c = np.sqrt(g*p/r); dr, du, dp = mc4(W[0], i), mc4(W[1], i), mc4(W[2], i)
        am = -r/(2*c)*(du-dp/(r*c)); a0 = dr-dp/c**2; ap = r/(2*c)*(du+dp/(r*c)); lm, lp = u-c, u+c
        for s in (0, 1):
            h = .5*(1-dt*max(lp, 0.)) if s == 0 else -.5*(1+dt*min(lm, 0.)); big = lp if s == 0 else lm
            o0, o1, o2 = r+h*dr, u+h*du, p+h*dp
            for l, a, v0, v1, v2 in ((lm, am, 1., -c/r, c*c), (u, a0, 1., 0., 0.), (lp, ap, 1., c/r, c*c)):
                if (l > 0) if s == 0 else (l < 0): k = .5*dt*(big-l)*a; o0 += k*v0; o1 += k*v1; o2 += k*v2
            O = WL if s == 0 else WR; O[0, i] = max(o0, 1e-14); O[1, i] = o1; O[2, i] = max(o2, 1e-14)
            for k in range(3, nq): O[k, i] = W[k, i]+(.5*(1-dt*max(u, 0.)) if s == 0 else -.5*(1+dt*min(u, 0.)))*mc4(W[k], i)
    for i in range(lo, hi+2):                 # F[:, i] is the flux through the left face of cell i
        a, b, c, us = riemann(WL[0, i-1], WL[1, i-1], WL[2, i-1], WR[0, i], WR[1, i], WR[2, i], g, solver)
        F[0, i], F[1, i], F[2, i] = a, b, c
        if ent > 0: j = i-1 if a >= 0 else i; F[2, i] += a*(U[2, j]-.5*U[1, j]**2/U[0, j]-W[2, j]/(g-1))/U[0, j]
        for k in range(3, nq): F[k, i] = a*(WL[k, i-1] if a >= 0 else WR[k, i])
    for k in range(nq):
        for i in range(lo, hi+1): U[k, i] -= dt*(F[k, i+1]-F[k, i])
    for i in range(lo, hi+1):
        r = U[0, i]; W[0, i] = r; W[1, i] = U[1, i]/r; W[2, i] = (g-1)*(U[2, i]-.5*U[1, i]**2/r)
        for k in range(3, nq): W[k, i] = U[k, i]/r
    if ent > 0:
        F[0, lo-1:hi+2] = W[2, lo-1:hi+2]                              # pressure from E, used by the sensor
        for i in range(lo, hi+1):
            if ent == 2:
                pa, pb = F[0, i-1], F[0, i+1]; smooth = not (W[1, i-1] > W[1, i+1] and max(pa, pb) > (1+delta)*min(pa, pb))
            else: smooth = W[3, i] > .5
            if smooth and U[5, i] > 0:
                W[2, i] = U[5, i]**g
                if ent == 3: U[2, i] = .5*U[1, i]**2/U[0, i]+W[2, i]/(g-1)
            else: U[5, i] = W[2, i]**(1/g); W[5, i] = U[5, i]/U[0, i]

@njit(cache=True)
def shock_pos(r, mid, lo, hi, x0):
    """Rightmost crossing of density through mid, interpolated in log density (the planning probe's definition)."""
    for i in range(hi, lo, -1):
        if r[i] > mid: return i+.5-x0+np.log(r[i]/mid)/np.log(r[i]/r[i+1])
    return np.nan

@njit(cache=True)
def march(U, x0, g, t, times, mid, cfl, recon, solver, fac, maxstep, ent=0, delta=.1):
    """Advance to times[-1]; returns the shock position and step count at each requested time. x0: index of the interface."""
    nq, n = U.shape; W = np.zeros((nq, n)); WL = np.zeros((nq, n)); WR = np.zeros((nq, n)); F = np.zeros((nq, n+1))
    for i in range(n):
        W[0, i] = U[0, i]; W[1, i] = U[1, i]/U[0, i]; W[2, i] = (g-1)*(U[2, i]-.5*U[1, i]**2/U[0, i])
        for k in range(3, nq): W[k, i] = U[k, i]/U[0, i]
    lo = 3; hi = n-4
    while lo < n-4 and W[0, lo+3] == W[0, 0] and W[1, lo+3] == W[1, 0] and W[2, lo+3] == W[2, 0]: lo += 1
    while hi > 4 and W[0, hi-3] == W[0, n-1] and W[1, hi-3] == W[1, n-1] and W[2, hi-3] == W[2, n-1]: hi -= 1
    out = np.full(len(times), np.nan); cnt = np.zeros(len(times), np.int64); k = 0; j = 0
    while j < len(times) and k < maxstep:
        if lo < 5 or hi > n-6: break           # domain exhausted: the remaining entries stay NaN
        s = 0.
        for i in range(lo-1, hi+2): s = max(s, abs(W[1, i])+np.sqrt(g*W[2, i]/W[0, i]))
        dt = fac*cfl/s
        if t+dt >= times[j]*(1-1e-13): dt = times[j]-t
        step(U, W, lo, hi, dt, g, recon, solver, WL, WR, F, ent, delta); t += dt; k += 1; fac = min(1., fac*1.05)
        lo = max(3, lo-3); hi = min(n-4, hi+3)
        while lo < hi and abs(W[1, lo+3]) < 1e-15 and abs(W[2, lo+3]/W[2, 0]-1) < 1e-15: lo += 1
        while hi > lo and abs(W[1, hi-3]) < 1e-15 and abs(W[2, hi-3]/W[2, n-1]-1) < 1e-15: hi -= 1
        if t >= times[j]*(1-1e-13): out[j] = shock_pos(W[0], mid, lo, hi, x0); cnt[j] = k; j += 1
    return out, cnt, W, t
