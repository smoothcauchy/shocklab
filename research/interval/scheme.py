"""Energy-budget scheme, second version: one self-contained file. Research code, one dimension, ideal gas, float64.

Evolved cell averages A = (rho, m, E, R), all by flux differences. R = rho sigma, sigma = (p/rho^g)^(1/(g+1)).
Changes from high.py, each answering an objection in REVIEW_THEORY.md:
  1. A tolerance that vanishes under refinement, C2 rho (max u - min u)^2 / N^2, is added to the budget. It is Galilean invariant.
  2. Face pressures are reconstructed directly, so u and p stay constant across contacts. Sigma at faces is used only in the flux of R.
  3. WENO-Z weights (Borges et al. 2008) instead of WENO-JS, with no dimensional constant.
  4. The closure acts after every Runge-Kutta stage.
  5. The bank, b = (top - ea - K)/rho, is carried with the gas: the energy flux gains (mass flux) x (upwind b). Fluxes built from face values
     of rho, u, p know nothing of it, so without this term stored energy stays on the grid while the gas moves on.
Both constants are 1 and were fixed before testing.
"""
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from functools import partial

NG = 5          # ghost cells
C1, C2 = 1., 1.  # budget width in units of K*, and the vanishing tolerance
TINY = 1e-300

left, right = (lambda q: jnp.roll(q, 1)), (lambda q: jnp.roll(q, -1))
def near_max(q): return jnp.maximum(q, jnp.maximum(left(q), right(q)))
def variance(q): return (.5*(right(q)-left(q)))**2/12+(right(q)-2*q+left(q))**2/720   # of a quadratic profile inside a cell

def budget(A, g):
    """Sub-cell energies seen by the neighbours. Returns rho, v, resolved-motion remainder `top`, adiabatic pa and ea, K_kinetic, K_acoustic, width."""
    r, m, E, R = A; v = m/r; pa = (R/r)**(g+1)*r**g
    kinetic, acoustic = .5*r*variance(v), .5*variance(pa)/(g*near_max(pa)); u = v[NG:-NG]
    return r, v, E-.5*m*v, pa, pa/(g-1), kinetic, acoustic, C1*near_max(kinetic+acoustic)+C2*r*(u.max()-u.min())**2/u.size**2

def closure(A, g):
    """New R, and where it changed. Heat keeps its adiabat while the unexplained energy fits the budget. E is not touched."""
    r, v, top, pa, ea, kin, ac, width = budget(A, g); K = kin+ac
    e = jnp.clip(ea, top-K-width, jnp.maximum(jnp.maximum(top-K+width, width), TINY)); hit = e != ea
    return jnp.where(hit, r*((g-1)*e/r**g)**(1/(g+1)), A[3]), hit

def wenoz(a, b, c, d, e):
    q0, q1, q2 = (2*a-7*b+11*c)/6, (-b+5*c+2*d)/6, (2*c+5*d-e)/6
    b0 = 13/12*(a-2*b+c)**2+.25*(a-4*b+3*c)**2; b1 = 13/12*(b-2*c+d)**2+.25*(b-d)**2; b2 = 13/12*(c-2*d+e)**2+.25*(3*c-4*d+e)**2
    t = jnp.abs(b0-b2); ep = 1e-12*(b0+b1+b2)+TINY; w0, w1, w2 = (s*(1+(t/(b+ep))**2) for s, b in ((.1, b0), (.6, b1), (.3, b2))); return (w0*q0+w1*q1+w2*q2)/(w0+w1+w2)

def hllc(WL, WR, g):
    """HLLC with pressure-based wave speeds (Toro)."""
    (rl, ul, pl), (rr, ur, pr) = WL, WR; cl, cr = jnp.sqrt(g*pl/rl), jnp.sqrt(g*pr/rr); ps = jnp.maximum(0., .5*(pl+pr)-.125*(ur-ul)*(rl+rr)*(cl+cr))
    q = lambda p: jnp.sqrt(1+(g+1)/(2*g)*jnp.maximum(ps/p-1, 0.)); sl, sr = ul-cl*q(pl), ur+cr*q(pr); ml, mr = rl*(sl-ul), rr*(sr-ur); s = (pr-pl+ml*ul-mr*ur)/(ml-mr)
    lft = s >= 0; r, u, p, S, M = (jnp.where(lft, a, b) for a, b in ((rl, rr), (ul, ur), (pl, pr), (sl, sr), (ml, mr))); E = p/(g-1)+.5*r*u*u; sup = jnp.where(lft, sl >= 0, sr <= 0)
    gap = jnp.where(S == s, 1., S-s); pstar = p+M*(s-u); rs = M/gap; Es = ((S-u)*E+(s-u)*(M*s+p))/gap
    return jnp.where(sup, jnp.stack([r*u, r*u*u+p, u*(E+p)]), jnp.stack([rs*s, rs*s*s+pstar, s*(Es+pstar)]))

def rhs(A, dx, g):
    """-dF/dx for the interior cells of a padded A."""
    r, v, top, pa, ea, kin, ac, _ = budget(A, g); m, sg, bank = A[1], A[3]/r, (top-ea-kin-ac)/r; n = r.size-5
    pbar = (g-1)*jnp.clip(top-kin, ea, ea+2*near_max(ac))                 # average pressure: adiabatic value plus at most the acoustic sub-cell part
    def side(ix, c):
        at = lambda q, i: q[i:i+n]; f = lambda q: wenoz(*(at(q, i) for i in ix)); w, r0, p0 = (at(q, c) for q in (v, r, pbar))
        rf = f(r); du = wenoz(*(at(m, i)-w*at(r, i) for i in ix)); pf = f(pbar); ok = (rf > .05*r0) & (pf > 0)   # momentum in the frame of the upwind cell
        def limited(q):   # stays inside the range of a monotone profile
            q0, a, b = at(q, c), at(q, ix[1]), at(q, ix[3]); lim = jnp.minimum(jnp.maximum(jnp.maximum(a, b), q0)-q0, q0-jnp.minimum(jnp.minimum(a, b), q0)); return q0+jnp.clip(f(q)-q0, -lim, lim)
        return jnp.stack([jnp.where(ok, rf, r0), jnp.where(ok, w+du/jnp.where(ok, rf, 1.), w), jnp.where(ok, pf, p0)]), limited(sg), limited(bank)
    (WL, sL, bL), (WR, sR, bR) = side((0, 1, 2, 3, 4), 2), side((5, 4, 3, 2, 1), 3); F = hllc(WL, WR, g); up = F[0] > 0
    F = jnp.stack([F[0], F[1], F[2]+F[0]*jnp.where(up, bL, bR), F[0]*jnp.where(up, sL, sR)])
    k = NG-3; F = F[:, k:-k]; return -(F[:, 1:]-F[:, :-1])/dx

@partial(jax.jit, static_argnames=('ghost', 'ramp', 'maxit'))
def solve(A, dx, g, T, cfl, ghost, ramp=False, maxit=10**6):
    """SSPRK(10,4). Returns A, W = (rho, u, p, sigma), steps, clips, entropy added, entropy removed. W[2] is the adiabatic pressure."""
    def fix(A, t): R, hit = closure(ghost(A, t), g); return A.at[3].set(R[NG:-NG]), hit[NG:-NG].sum()
    def body(st):
        A, t, k, f, n, up, dn = st; r, m, E, R = A; dt = jnp.minimum(f*cfl*dx/jnp.max(jnp.abs(m/r)+jnp.sqrt(g*(R/r)**(g+1)*r**(g-1))), T-t); h = dt/6
        def stage(A, t, acc): B = A+h*rhs(ghost(A, t), dx, g); D, z = fix(B, t+h); d = D[3]-B[3]; return D, (acc[0]+z, acc[1]+jnp.maximum(d, 0).sum(), acc[2]+jnp.maximum(-d, 0).sum())
        q, acc, s = A, (0, 0., 0.), t
        for i in range(5): q, acc = stage(q, s, acc); s = s+h
        y = (A+9*q)/25; q, z = fix(15*y-5*q, t+dt/3); s = t+dt/3
        for i in range(4): q, acc = stage(q, s, acc); s = s+h
        A, z = fix(y+.6*q+.1*dt*rhs(ghost(q, t+dt), dx, g), t+dt); return A, t+dt, k+1, jnp.minimum(1., f*1.05), n+acc[0]+z, up+dx*acc[1], dn+dx*acc[2]
    A, t, k, _, n, up, dn = jax.lax.while_loop(lambda s: (s[1] < T*(1-1e-13)) & jnp.isfinite(s[0]).all() & (s[2] < maxit), body, (A, 0., 0, .1 if ramp else 1., 0, 0., 0.))
    r, m, E, R = A; return A, jnp.stack([r, m/r, (R/r)**(g+1)*r**g, R/r]), k, n, up, dn

def march(A, dx, g, T, cfl, C, mode, ghost, linear=False, ramp=False, when='stage'):
    """Same signature as high.march, so that the existing test drivers can run this scheme."""
    return solve(A, dx, g, T, cfl, ghost, ramp)
