"""Independent check code for REVIEW.md. Shares nothing with solver.py, telescope.py or lagrange.py.
Scheme: MUSCL on (rho, u, p) with van Leer slopes, HLLC with Roe-averaged (Einfeldt) speeds, two-stage SSP Runge-Kutta, plane geometry.
Mesh: own graded mesh and own pairwise merge. Everything is written in units where the domain is [0, 1]."""
import numpy as np
from numba import njit
from scipy.optimize import brentq

def star(L, R, g):
    """Exact star pressure and velocity by bracketing in log p. States are (rho, u, p)."""
    def f(p, s):
        r, _, q = s; c = np.sqrt(g*q/r)
        if p > q: return (p-q)*np.sqrt(2/((g+1)*r)/(p+(g-1)/(g+1)*q))
        return 2*c/(g-1)*((p/q)**((g-1)/(2*g))-1)
    lp = brentq(lambda z: f(np.exp(z), L)+f(np.exp(z), R)+R[1]-L[1], np.log(1e-30), np.log(1e6*max(L[2], R[2])), xtol=1e-15, rtol=1e-15); p = np.exp(lp)
    return p, .5*(L[1]+R[1])+.5*(f(p, R)-f(p, L))

def front(L, R, g):
    """Speed of the right shock, density behind it, and star state (left rarefaction, right shock)."""
    p, u = star(L, R, g); z = (g-1)/(g+1); q = p/R[2]; rs = R[0]*(q+z)/(z*q+1); return R[1]+np.sqrt(g*R[2]/R[0])*np.sqrt((g+1)/(2*g)*q+(g-1)/(2*g)), rs, p, u

@njit(cache=False)
def rhs(U, h, g, first):
    n = U.shape[1]; W = np.empty((3, n)); S = np.zeros((3, n)); smax = np.zeros(n)
    for i in range(n): r = U[0, i]; u = U[1, i]/r; W[0, i] = r; W[1, i] = u; W[2, i] = (g-1)*(U[2, i]-.5*r*u*u)
    if not first:
        for i in range(1, n-1):
            for k in range(3):
                a = (W[k, i]-W[k, i-1])*2/(h[i]+h[i-1]); b = (W[k, i+1]-W[k, i])*2/(h[i]+h[i+1]); S[k, i] = 2*a*b/(a+b)*.5*h[i] if a*b > 0 else 0.
            if W[0, i]-abs(S[0, i]) <= 0 or W[2, i]-abs(S[2, i]) <= 0: S[0, i] = S[1, i] = S[2, i] = 0.
    F = np.empty((3, n+1)); lam = 0.
    for j in range(n+1):
        a = max(j-1, 0); b = min(j, n-1)
        rl, ul, pl = W[0, a]+S[0, a], W[1, a]+S[1, a], W[2, a]+S[2, a]; rr, ur, pr = W[0, b]-S[0, b], W[1, b]-S[1, b], W[2, b]-S[2, b]
        if j == 0: rl, ul, pl = rr, ur, pr
        if j == n: rr, ur, pr = rl, ul, pl
        el = pl/(g-1)+.5*rl*ul*ul; er = pr/(g-1)+.5*rr*ur*ur; x = np.sqrt(rl); y = np.sqrt(rr); ub = (x*ul+y*ur)/(x+y); hb = (x*(el+pl)/rl+y*(er+pr)/rr)/(x+y)
        cb = np.sqrt((g-1)*(hb-.5*ub*ub)); sl = min(ul-np.sqrt(g*pl/rl), ub-cb); sr = max(ur+np.sqrt(g*pr/rr), ub+cb)
        if abs(ul) > 1e-14 or abs(ur) > 1e-14 or abs(pl-pr) > 1e-12*pl: smax[a] = max(smax[a], -sl, sr); smax[b] = max(smax[b], sr, -sl)
        else: smax[a] = max(smax[a], sr); smax[b] = max(smax[b], sr)
        if sl >= 0: F[0, j] = rl*ul; F[1, j] = rl*ul*ul+pl; F[2, j] = ul*(el+pl); continue
        if sr <= 0: F[0, j] = rr*ur; F[1, j] = rr*ur*ur+pr; F[2, j] = ur*(er+pr); continue
        sm = (pr-pl+rl*ul*(sl-ul)-rr*ur*(sr-ur))/(rl*(sl-ul)-rr*(sr-ur)); ps = pl+rl*(sl-ul)*(sm-ul)
        if sm >= 0: r, u, p, e, s = rl, ul, pl, el, sl
        else: r, u, p, e, s = rr, ur, pr, er, sr
        rs = r*(s-u)/(s-sm); es = ((s-u)*e-p*u+ps*sm)/(s-sm)
        F[0, j] = r*u+s*(rs-r); F[1, j] = r*u*u+p+s*(rs*sm-r*u); F[2, j] = u*(e+p)+s*(es-e)
    for i in range(n): lam = max(lam, smax[i]/h[i])
    D = np.empty((3, n))
    for k in range(3):
        for i in range(n): D[k, i] = -(F[k, i+1]-F[k, i])/h[i]
    return D, lam, F[:, 0].copy(), F[:, n].copy()

@njit(cache=False)
def march(U, h, g, t, tend, cfl, first):
    """Two-stage SSP Runge-Kutta. The time step uses the speeds of the Riemann solver, so the first step obeys the CFL condition.
    Returns state, steps, active cell updates (cells whose state changes, counted once per step) and the net inflow."""
    k = 0; upd = 0; net = np.zeros(3)
    while t < tend*(1-1e-13):
        D, lam, a, b = rhs(U, h, g, first); dt = min(cfl/lam, tend-t); V = U+dt*D; D2, _, a2, b2 = rhs(V, h, g, first); new = .5*(U+V+dt*D2)
        for i in range(U.shape[1]): upd += abs(new[1, i]) > 1e-13*new[0, i]
        U = new; net += .5*dt*(a+a2-b-b2); t += dt; k += 1
    return U, k, upd, net

def graded(N, xj, L, n0, left=3., right=14.):
    """Level l fills [xj - left n0 h_l, xj + right n0 h_l], rounded outwards to the faces of level l-1."""
    f = np.arange(N+1.); lev = np.zeros(N, int); j = xj*N
    for l in range(1, L+1):
        h = .5**l; lo = np.floor((j-left*n0*h)/(2*h))*2*h; hi = np.ceil((j+right*n0*h)/(2*h))*2*h; s = (f[:-1] >= max(lo, 0)-1e-12) & (f[1:] <= min(hi, N)+1e-12)
        f = np.sort(np.concatenate([f, .5*(f[1:]+f[:-1])[s]])); lev = np.repeat(np.where(s, l, lev), np.where(s, 2, 1))
    return f/N, lev

def pairs(U, xf, lev, l):
    """Add the conserved amounts of neighbouring level-l cells."""
    s = lev == l; keep = np.ones(len(xf), bool); i = np.flatnonzero(s); keep[i[1::2]] = False; g = np.cumsum(keep[:-1])-1; h = np.diff(xf); Q = np.array([np.bincount(g, q*h) for q in U])
    x = xf[keep]; return Q/np.diff(x), x, np.where(s, l-1, lev)[keep[:-1]]

def solve(init, N, xj, T, g, c0, L=0, n0=16, cfl=.45, first=False, t0=0., static=False, log=None):
    """init(xf) -> conserved cell averages. static=True never merges: ordinary static refinement."""
    xf, lev = graded(N, xj, L, n0); U = init(xf); h = np.diff(xf); s0 = (U*h).sum(1); t = t0; info = dict(steps=0, updates=0, cells=len(h)); net = np.zeros(3)
    stops = [] if static else [2*n0/(N*2**l*c0) for l in range(L, 0, -1)]
    for k, te in enumerate(stops+[T]):
        U, s, u, f = march(U, np.diff(xf), g, t, min(te, T), cfl, first); t = min(te, T); info['steps'] += s; info['updates'] += u; net += f
        if k < len(stops):
            if log is not None: log.append((U, xf, lev, L-k))
            U, xf, lev = pairs(U, xf, lev, L-k)
    s1 = (U*np.diff(xf)).sum(1); info['balance'] = (s1-s0-net)/s0[[0, 0, 2]]; return U, xf, info

def riemann_data(A, B, xj, g):
    con = lambda s: np.array([s[0], s[0]*s[1], s[2]/(g-1)+.5*s[0]*s[1]**2])[:, None]
    return lambda xf: con(A)*(f := np.clip((xj-xf[:-1])/np.diff(xf), 0, 1))+con(B)*(1-f)

def prim(U, g): r = U[0]; u = U[1]/r; return np.array([r, u, (g-1)*(U[2]-.5*r*u*u)])

def locate(q, x, level):
    """Rightmost crossing of q through level, linear in log q."""
    i = np.flatnonzero(q > level)[-1]; return x[i]+(x[i+1]-x[i])*np.log(q[i]/level)/np.log(q[i]/q[i+1])
