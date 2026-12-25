"""Planning-probe core (JAX port of core_np). Throwaway code: the package must not import it.

theta = (th, k4): th = compression factor of the generalized MC limiter (2 = Colella 1985),
k4 = weight of the fourth-order slope (1 = PLMDE, 0 = plain second-order slope).
"""
import jax, jax.numpy as jnp
from functools import partial

def cons(W, g): return jnp.stack([W[0], W[0]*W[1], W[2]/(g-1)+.5*W[0]*W[1]**2])
def prim(U, g): return jnp.stack([U[0], U[1]/U[0], (g-1)*(U[2]-.5*U[1]**2/U[0])])
def flux(W, g):
    E = W[2]/(g-1)+.5*W[0]*W[1]**2
    return jnp.stack([W[0]*W[1], W[0]*W[1]**2+W[2], (E+W[2])*W[1]])
def pad(U, n): return jnp.pad(U, ((0, 0), (n, n)), mode='edge')

def hllc(WL, WR, g):
    rl, ul, pl = WL; rr, ur, pr = WR
    cl, cr = jnp.sqrt(g*pl/rl), jnp.sqrt(g*pr/rr)
    ps = jnp.maximum(0., .5*(pl+pr)-.125*(ur-ul)*(rl+rr)*(cl+cr))
    q = lambda p, pk: jnp.sqrt(1+(g+1)/(2*g)*jnp.maximum(p/pk-1, 0.))
    sl, sr = ul-cl*q(ps, pl), ur+cr*q(ps, pr)
    sm = (pr-pl+rl*ul*(sl-ul)-rr*ur*(sr-ur))/(rl*(sl-ul)-rr*(sr-ur))
    def side(W, s):
        r, u, p = W; U = cons(W, g); k = r*(s-u)/(s-sm); F = flux(W, g)
        return F, F+s*(k*jnp.stack([jnp.ones_like(r), sm, U[2]/r+(sm-u)*(sm+p/(r*(s-u)))])-U)
    FL, FLs = side(WL, sl); FR, FRs = side(WR, sr)
    return jnp.where(sl >= 0, FL, jnp.where(sm >= 0, FLs, jnp.where(sr >= 0, FRs, FR)))

def slopes(W, th):
    dl = W[:, 1:-1]-W[:, :-2]; dr = W[:, 2:]-W[:, 1:-1]; dc = .5*(dl+dr)
    lim = jnp.where(dl*dr > 0, th[0]*jnp.minimum(jnp.abs(dl), jnp.abs(dr)), 0.)
    df = jnp.sign(dc)*jnp.minimum(jnp.abs(dc), lim); c = slice(1, -1)
    d4 = (1-th[1])*dc[:, c]+th[1]*(2/3*(W[:, 3:-1]-W[:, 1:-3])-1/6*(df[:, 2:]+df[:, :-2]))
    return jnp.sign(dc[:, c])*jnp.minimum(jnp.abs(d4), lim[:, c])

def step_plm(U, dtdx, g, th, solver=hllc):
    W = prim(pad(U, 3), g); d = slopes(W, th); Wc = W[:, 2:-2]
    r, u, p = Wc; c = jnp.sqrt(g*p/r); dr, du, dp = d
    am, a0, ap = -r/(2*c)*(du-dp/(r*c)), dr-dp/c**2, r/(2*c)*(du+dp/(r*c)); lm, lp = u-c, u+c
    def tr(sgn):
        big = lp if sgn > 0 else lm
        out = Wc+(.5*(1-dtdx*jnp.maximum(lp, 0)) if sgn > 0 else -.5*(1+dtdx*jnp.minimum(lm, 0)))*d
        for l, a, v in ((lm, am, (1., -c/r, c*c)), (u, a0, (1., 0.*c, 0.*c)), (lp, ap, (1., c/r, c*c))):
            k = jnp.where((l > 0) if sgn > 0 else (l < 0), .5*dtdx*(big-l)*a, 0.)
            out = out+k*jnp.stack([jnp.ones_like(c)*v[0], v[1], v[2]])
        tiny = 1e-14 if U.dtype == jnp.float64 else 1e-30
        return jnp.stack([jnp.maximum(out[0], tiny), out[1], jnp.maximum(out[2], tiny)])
    R_, L_ = tr(+1), tr(-1); F = solver(R_[:, :-1], L_[:, 1:], g)
    return U-dtdx*(F[:, 1:]-F[:, :-1])

def weno5(a, b, c, d, e):
    q0, q1, q2 = (2*a-7*b+11*c)/6, (-b+5*c+2*d)/6, (2*c+5*d-e)/6
    b0 = 13/12*(a-2*b+c)**2+.25*(a-4*b+3*c)**2; b1 = 13/12*(b-2*c+d)**2+.25*(b-d)**2; b2 = 13/12*(c-2*d+e)**2+.25*(3*c-4*d+e)**2
    a0, a1, a2 = .1/(1e-6+b0)**2, .6/(1e-6+b1)**2, .3/(1e-6+b2)**2
    return (a0*q0+a1*q1+a2*q2)/(a0+a1+a2)

def rhs_weno(U, dx, g, fac=1., local=True):
    """Lax-Friedrichs speed per characteristic field: stencil-local maximum (matches Greenough & Rider 2004) or global."""
    P = pad(U, 3); W = prim(P, g); F = flux(W, g); n = U.shape[1]+1; c = jnp.sqrt(g*W[2]/W[0])
    s = jnp.stack([jnp.abs(W[1]-c), jnp.abs(W[1]), jnp.abs(W[1]+c)])
    lam = fac*(jnp.max(jnp.stack([s[:, i:i+n] for i in range(6)]), 0) if local else jnp.max(s, 1, keepdims=True)*jnp.ones((3, n), U.dtype))
    r, u, p = .5*(W[:, 2:2+n]+W[:, 3:3+n]); a = jnp.sqrt(g*p/r); H = a*a/(g-1)+.5*u*u; b2 = (g-1)/a**2; b1 = .5*b2*u*u
    def L(v): return jnp.stack([.5*((b1+u/a)*v[0]-(b2*u+1/a)*v[1]+b2*v[2]), (1-b1)*v[0]+b2*u*v[1]-b2*v[2], .5*((b1-u/a)*v[0]-(b2*u-1/a)*v[1]+b2*v[2])])
    f = [L(F[:, i:i+n]) for i in range(6)]; q = [L(P[:, i:i+n]) for i in range(6)]
    fp = [.5*(x+lam*y) for x, y in zip(f, q)]; fm = [.5*(x-lam*y) for x, y in zip(f, q)]
    h = weno5(*fp[:5])+weno5(*fm[:0:-1])
    Fh = jnp.stack([h[0]+h[1]+h[2], (u-a)*h[0]+u*h[1]+(u+a)*h[2], (H-u*a)*h[0]+.5*u*u*h[1]+(H+u*a)*h[2]])
    return -(Fh[:, 1:]-Fh[:, :-1])/dx

def step_weno(U, dt, dx, g, fac=1., local=True):
    f = lambda V: V+dt*rhs_weno(V, dx, g, fac, local)
    return U/3+2/3*f(.75*U+.25*f(f(U)))

@partial(jax.jit, static_argnames=('kind', 'maxit'))
def march(U, dx, g, T, cfl, th, kind='plm', maxit=2_000_000):
    """kind: plm | weno (local LF) | weno_global (LF x1.1). Adaptive CFL loop with the 1.05 start-up ramp. Returns U, steps, t. Forward-mode differentiable."""
    def cond(s): return (s[1] < T*(1-1e-6 if U.dtype == jnp.float32 else 1-1e-13)) & (s[2] < maxit) & jnp.isfinite(s[0]).all()
    def body(s):
        U, t, k, fac = s; w = prim(U, g); sp = jnp.max(jnp.abs(w[1])+jnp.sqrt(g*jnp.maximum(w[2], 0)/w[0]))
        dt = jnp.minimum(fac*cfl*dx/sp, T-t)
        Un = step_plm(U, dt/dx, g, th) if kind == 'plm' else step_weno(U, dt, dx, g, 1.1 if kind == 'weno_global' else 1., kind != 'weno_global')
        return Un, t+dt, k+1, jnp.minimum(1., fac*1.05)
    o = jnp.asarray(0., U.dtype); U, t, k, _ = jax.lax.while_loop(cond, body, (U, o, 0, jnp.asarray(.1, U.dtype)))
    return U, k, t
