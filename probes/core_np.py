"""Planning-probe core (NumPy, float64). Throwaway code: the package must not import it.

Second-order Godunov (PLMDE-like: Colella 1985 fourth-order slopes, characteristic tracing, HLLC), CFL 0.9.
WENO5 lives in core_jax only.
Exact Riemann solver: root find in log(pressure); point samples and exact cell averages.
"""
import numpy as np
G = 1.4

# ---------- exact Riemann ----------
def star(L, R, g):
    rl, ul, pl = L; rr, ur, pr = R
    cl, cr = np.sqrt(g*pl/rl), np.sqrt(g*pr/rr)
    def f(p, r, pk, c):
        if p > pk:
            A = 2/((g+1)*r); B = (g-1)/(g+1)*pk
            return (p-pk)*np.sqrt(A/(p+B))
        return 2*c/(g-1)*((p/pk)**((g-1)/(2*g))-1)
    F = lambda lp: f(np.exp(lp), rl, pl, cl)+f(np.exp(lp), rr, pr, cr)+ur-ul
    a, b = np.log(min(pl, pr))-80, np.log(max(pl, pr))+20
    if F(a) > 0: raise ValueError('vacuum')
    for _ in range(200):
        m = .5*(a+b)
        if F(m) > 0: b = m
        else: a = m
    p = np.exp(.5*(a+b)); u = .5*(ul+ur)+.5*(f(p, rr, pr, cr)-f(p, rl, pl, cl))
    return p, u

def waves(L, R, g):
    p, u = star(L, R, g); out = {}
    for s, (r, v, pk) in (('L', L), ('R', R)):
        sg = -1 if s == 'L' else 1; c = np.sqrt(g*pk/r)
        if p > pk:
            S = v+sg*c*np.sqrt((g+1)/(2*g)*p/pk+(g-1)/(2*g)); z = (g-1)/(g+1)
            out[s] = ('S', S, S, r*(p/pk+z)/(z*p/pk+1))
        else:
            rs = r*(p/pk)**(1/g); cs = c*(p/pk)**((g-1)/(2*g))
            out[s] = ('F', v+sg*c, u+sg*cs, rs)
    return p, u, out

def sample(L, R, g, xi):
    p, u, w = waves(L, R, g); xi = np.asarray(xi, float)
    r = np.empty_like(xi); v = np.empty_like(xi); q = np.empty_like(xi)
    for s, (rk, uk, pk) in (('L', L), ('R', R)):
        sg = -1 if s == 'L' else 1; side = (xi < u) if s == 'L' else (xi >= u)
        k, head, tail, rs = w[s]; y = sg*xi
        out = side & (y > sg*head); st = side & (y <= sg*tail); fan = side & ~out & ~st
        r[out], v[out], q[out] = rk, uk, pk
        r[st], v[st], q[st] = rs, u, p
        if fan.any():
            c = np.sqrt(g*pk/rk); cf = 2/(g+1)*c+(-sg)*(g-1)/(g+1)*(uk-xi[fan])
            v[fan] = 2/(g+1)*(-sg*c+(g-1)/2*uk+xi[fan]); r[fan] = rk*(cf/c)**(2/(g-1)); q[fan] = pk*(cf/c)**(2*g/(g-1))
    return np.array([r, v, q])

GX, GW = np.polynomial.legendre.leggauss(8)
def cell_avg(L, R, g, xf, x0, t):
    """Conserved cell averages; cells are split at every wave edge, so quadrature is exact to round-off."""
    _, u, w = waves(L, R, g); br = sorted({x0+t*s for s in (w['L'][1], w['L'][2], u, w['R'][1], w['R'][2])})
    U = np.zeros((3, len(xf)-1))
    for i in range(len(xf)-1):
        e = [xf[i]]+[b for b in br if xf[i] < b < xf[i+1]]+[xf[i+1]]
        for a, b in zip(e[:-1], e[1:]):
            xq = .5*(a+b)+.5*(b-a)*GX; r, v, q = sample(L, R, g, (xq-x0)/t)
            U[:, i] += .5*(b-a)*np.array([(GW*r).sum(), (GW*r*v).sum(), (GW*(q/(g-1)+.5*r*v*v)).sum()])
    return U/np.diff(xf)

# ---------- helpers ----------
def cons(W, g): return np.array([W[0], W[0]*W[1], W[2]/(g-1)+.5*W[0]*W[1]**2])
def prim(U, g): return np.array([U[0], U[1]/U[0], (g-1)*(U[2]-.5*U[1]**2/U[0])])
def flux(W, g):
    E = W[2]/(g-1)+.5*W[0]*W[1]**2
    return np.array([W[0]*W[1], W[0]*W[1]**2+W[2], (E+W[2])*W[1]])
def pad(U, n): return np.concatenate([np.repeat(U[:, :1], n, 1), U, np.repeat(U[:, -1:], n, 1)], 1)

def hllc(WL, WR, g):
    rl, ul, pl = WL; rr, ur, pr = WR
    cl, cr = np.sqrt(g*pl/rl), np.sqrt(g*pr/rr)
    ps = np.maximum(0, .5*(pl+pr)-.125*(ur-ul)*(rl+rr)*(cl+cr))
    q = lambda p, pk: np.where(p <= pk, 1, np.sqrt(1+(g+1)/(2*g)*(p/pk-1)))
    sl, sr = ul-cl*q(ps, pl), ur+cr*q(ps, pr)
    sm = (pr-pl+rl*ul*(sl-ul)-rr*ur*(sr-ur))/(rl*(sl-ul)-rr*(sr-ur))
    def side(W, s):
        r, u, p = W; U = cons(W, g); k = r*(s-u)/(s-sm)
        Us = k*np.array([np.ones_like(r), sm, U[2]/r+(sm-u)*(sm+p/(r*(s-u)))])
        return flux(W, g), flux(W, g)+s*(Us-U)
    FL, FLs = side(WL, sl); FR, FRs = side(WR, sr)
    return np.where(sl >= 0, FL, np.where(sm >= 0, FLs, np.where(sr >= 0, FRs, FR)))

# ---------- PLMDE-like ----------
def slopes4(W):
    """Colella 1985 fourth-order monotonized-central slopes on primitive variables. W has 2+ ghosts."""
    dl = W[:, 1:-1]-W[:, :-2]; dr = W[:, 2:]-W[:, 1:-1]; dc = .5*(dl+dr)
    lim = np.where(dl*dr > 0, 2*np.minimum(abs(dl), abs(dr)), 0)
    df = np.sign(dc)*np.minimum(abs(dc), lim)
    d4 = 2/3*(W[:, 3:-1]-W[:, 1:-3])-1/6*(df[:, 2:]+df[:, :-2])
    c = slice(1, -1)
    return np.sign(dc[:, c])*np.minimum(abs(d4), lim[:, c])

def step_plm(U, dtdx, g, order4=True):
    W = prim(pad(U, 3), g); d = slopes4(W); Wc = W[:, 2:-2]
    r, u, p = Wc; c = np.sqrt(g*p/r)
    dr, du, dp = d
    am, a0, ap = -r/(2*c)*(du-dp/(r*c)), dr-dp/c**2, r/(2*c)*(du+dp/(r*c))
    lm, l0, lp = u-c, u, u+c
    def tr(sgn):
        ref = .5*(1-dtdx*np.maximum(lp, 0)) if sgn > 0 else -.5*(1+dtdx*np.minimum(lm, 0))
        W0 = Wc+ref*d; big = lp if sgn > 0 else lm; out = W0.copy()
        for l, a, rv in ((lm, am, (1, -c/r, c*c)), (l0, a0, (1, 0*c, 0*c)), (lp, ap, (1, c/r, c*c))):
            on = (l > 0) if sgn > 0 else (l < 0)
            k = np.where(on, .5*dtdx*(big-l)*a, 0)
            out = out+k*np.array([rv[0]*np.ones_like(c), rv[1], rv[2]])
        out[0] = np.maximum(out[0], 1e-14); out[2] = np.maximum(out[2], 1e-14)
        return out
    R_, L_ = tr(+1), tr(-1)
    F = hllc(R_[:, :-1], L_[:, 1:], g)
    return U-dtdx*(F[:, 1:]-F[:, :-1])
