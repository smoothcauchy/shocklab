"""Second referee review: baselines built on the same base scheme as scheme.py, and shared helpers. Nothing here edits scheme.py.

Schemes, all SSPRK(10,4), fifth-order WENO-Z faces, HLLC, same time step rule, total energy never overwritten in any of them:
  new     scheme.py as it stands (closure and right-hand side imported, not copied)
  cons    ordinary fifth-order finite volume: WENO-Z on characteristic variables of (rho, m, E), pressure from the reconstructed state
  dualE   dual energy, classical test: total energy where top > 1e-3 E (Bryan et al. 1995, Enzo, AthenaK, Castro)
  dualF   dual energy, frame-free test: total energy where top > 1e-3 max over neighbours of rho (v_nbr - v)^2/2 + thermal (AREPO, GIZMO)
          and top > rho dv^2/4 with dv the jump between neighbours (RAMSES)
  dualG   dual energy, classical test in the frame of the flow: total energy where top > 1e-3 rho (max u - min u)^2/8 (Galilean invariant, fixed)
  dualB   total energy where top > rho dv^2/4 (RAMSES) + 1e-4 rho (max u - min u)^2/8, both frame-free; loses cold shocks
  dualS   the budget of scheme.py used as a plain switch: total energy as soon as top - ea leaves the budget, no interior value
In the dual schemes a cell that trusts the total energy uses the `cons` face states and resets R from it; the others use face values of
rho, u and adiabatic pressure (also the fallback of the `cons` faces, before first order), and carry their unexplained energy with the gas as scheme.py does (bank=True) or not."""
import scheme as S, jax, jax.numpy as jnp, numpy as np
from functools import partial
NG, wz, hllc = S.NG, S.wenoz, S.hllc
periodic = lambda A, t: jnp.pad(A, ((0, 0), (NG, NG)), mode='wrap')
outflow = lambda A, t: jnp.pad(A, ((0, 0), (NG, NG)), mode='edge')
def wall(A, t): return jnp.concatenate([A[:, :NG][:, ::-1]*jnp.array([1., -1., 1., 1.])[:, None], A, jnp.repeat(A[:, -1:], NG, 1)], 1)
def walls(A, t): s = jnp.array([1., -1., 1., 1.])[:, None]; return jnp.concatenate([A[:, :NG][:, ::-1]*s, A, A[:, -NG:][:, ::-1]*s], 1)
GX, GW = np.polynomial.legendre.leggauss(8)
def averages(f, N, dom=(0, 1)):
    h = (dom[1]-dom[0])/N; x = dom[0]+(np.arange(N)[:, None]+.5+.5*GX)*h; r, u, p, g = f(x); a = lambda q: (q*np.ones_like(x)*GW).sum(1)/2; r = r*np.ones_like(x); p = p*np.ones_like(x)
    return jnp.asarray(np.stack([a(r), a(r*u), a(p/(g-1)+.5*r*u*u), a(r*(p/r**g)**(1/(g+1)))]))
def from_prim(W, g): r, u, p = W; return jnp.asarray(np.stack([r, r*u, p/(g-1)+.5*r*u*u, r*(p/r**g)**(1/(g+1))]))

def trust(A, g, mode):
    """True where the thermal energy is taken from the total energy."""
    r, m, E, R = A; v = m/r; top = E-.5*m*v; ea = (R/r)**(g+1)*r**g/(g-1); l, q = S.left, S.right
    if mode == 'cons': return jnp.ones_like(r, bool)
    if mode == 'dualE': return top > 1e-3*E
    if mode == 'dualF':
        k = jnp.maximum(l(r)*(l(v)-v)**2, q(r)*(q(v)-v)**2)/2; dv = jnp.maximum(abs(l(v)-v), abs(q(v)-v))
        return (top > 1e-3*(k+jnp.abs(top))) & (top > .25*r*dv**2) & (top > 1e-13*E)
    if mode == 'dualG': return top > 1e-3*r*jnp.ptp(v[NG:-NG])**2/8
    if mode == 'dualB': dv = jnp.maximum(abs(l(v)-v), abs(q(v)-v)); return top > .25*r*dv**2+1e-4*r*jnp.ptp(v[NG:-NG])**2/8
    if mode == 'dualS': kin, ac, w = S.budget(A, g)[5:]; return (abs(top-ea-kin-ac) > w) & (top > 0)
def closure(A, g, mode):
    if mode == 'new': return S.closure(A, g)
    r, m, E, R = A; use = trust(A, g, mode); top = E-.5*m*m/r
    return jnp.where(use, r*((g-1)*jnp.maximum(top, 1e-300)/r**g)**(1/(g+1)), R), use

def rhs(A, dx, g, mode, bank):
    if mode == 'new': return S.rhs(A, dx, g)
    r, v, top, pa, ea, kin, ac, _ = S.budget(A, g); m, E, sg = A[1], A[2], A[3]/r; n = r.size-5; use = trust(A, g, mode); psel = jnp.where(use, (g-1)*jnp.maximum(top, 1e-300), pa)
    bk = jnp.where(use, 0., (top-ea-kin-ac)/r)*bank; at = lambda q, i: q[..., i:i+n]
    ua = .5*(at(v, 2)+at(v, 3)); H = .5*(at((E+psel)/r, 2)+at((E+psel)/r, 3)); a = jnp.sqrt(jnp.maximum(.5*(g*at(psel/r, 2)+g*at(psel/r, 3)), 1e-300)); b2 = (g-1)/a**2; b1 = .5*ua**2*b2; H = a*a/(g-1)+.5*ua*ua
    Lm = lambda q: jnp.stack([.5*((b1+ua/a)*q[0]-(b2*ua+1/a)*q[1]+b2*q[2]), (1-b1)*q[0]+b2*ua*q[1]-b2*q[2], .5*((b1-ua/a)*q[0]-(b2*ua-1/a)*q[1]+b2*q[2])])
    Rm = lambda w: jnp.stack([w[0]+w[1]+w[2], (ua-a)*w[0]+ua*w[1]+(ua+a)*w[2], (H-ua*a)*w[0]+.5*ua*ua*w[1]+(H+ua*a)*w[2]])
    def side(ix, c):
        w0, r0, p0, tr = at(v, c), at(r, c), at(psel, c), at(use, c); f = lambda q: wz(*(at(q, i) for i in ix))
        U = Rm(wz(*(Lm(at(A[:3], i)) for i in ix))); rc = U[0]; pc = (g-1)*(U[2]-.5*U[1]**2/jnp.where(rc > 0, rc, 1.)); okc = (rc > .05*r0) & (pc > 1e-3*p0)
        ra = f(r); du = wz(*(at(m, i)-w0*at(r, i) for i in ix)); pf = f(psel); oka = (ra > .05*r0) & (pf > 0)
        def lim(q): q0, x, y = at(q, c), at(q, ix[1]), at(q, ix[3]); z = jnp.minimum(jnp.maximum(jnp.maximum(x, y), q0)-q0, q0-jnp.minimum(jnp.minimum(x, y), q0)); return q0+jnp.clip(f(q)-q0, -z, z)
        pick = lambda c_, a_, z: jnp.where(tr & okc, c_, jnp.where(oka, a_, z))
        return jnp.stack([pick(rc, ra, r0), pick(U[1]/jnp.where(okc, rc, 1.), w0+du/jnp.where(oka, ra, 1.), w0), pick(pc, pf, p0)]), lim(sg), lim(bk)
    (WL, sL, bL), (WR, sR, bR) = side((0, 1, 2, 3, 4), 2), side((5, 4, 3, 2, 1), 3); F = hllc(WL, WR, g); up = F[0] > 0
    F = jnp.stack([F[0], F[1], F[2]+F[0]*jnp.where(up, bL, bR), F[0]*jnp.where(up, sL, sR)]); k = NG-3; F = F[:, k:-k]; return -(F[:, 1:]-F[:, :-1])/dx

def pressure(A, g, mode, ghost=periodic):
    """Pressure the scheme itself uses."""
    G = ghost(jnp.asarray(A), 0.); r, m, E, R = G; pa = (R/r)**(g+1)*r**g
    return np.asarray(pa if mode == 'new' else jnp.where(trust(G, g, mode), (g-1)*(E-.5*m*m/r), pa))[NG:-NG]

@partial(jax.jit, static_argnames=('ghost', 'mode', 'bank', 'maxit'))
def solve(A, dx, g, T, cfl, ghost, mode='new', bank=True, ramp=1., maxit=4*10**5):
    """Same loop as scheme.solve. Returns A, steps, and extremes over all steps: smallest top/(rho (max u - min u)^2), smallest and largest bank in the same unit."""
    def fix(A, t): R, hit = closure(ghost(A, t), g, mode); return A.at[3].set(R[NG:-NG])
    def body(s):
        A, t, k, f, ex = s; r, m, E, R = A; dt = jnp.minimum(f*cfl*dx/jnp.max(jnp.abs(m/r)+jnp.sqrt(g*(R/r)**(g+1)*r**(g-1))), T-t); h = dt/6; F = lambda q, t: rhs(ghost(q, t), dx, g, mode, bank)
        q, c = A, t
        for i in range(5): q = fix(q+h*F(q, c), c+h); c = c+h
        y = (A+9*q)/25; q = fix(15*y-5*q, t+dt/3); c = t+dt/3
        for i in range(4): q = fix(q+h*F(q, c), c+h); c = c+h
        A = fix(y+.6*q+.1*dt*F(q, t+dt), t+dt); b = [z[NG:-NG] for z in S.budget(ghost(A, t), g)]; w = b[0]*jnp.ptp(b[1])**2+1e-300; bk = b[2]-b[4]-b[5]-b[6]
        return A, t+dt, k+1, jnp.minimum(1., f*1.05), (jnp.minimum(ex[0], (b[2]/w).min()), jnp.minimum(ex[1], (bk/w).min()), jnp.maximum(ex[2], (bk/w).max()))
    A, t, k, _, ex = jax.lax.while_loop(lambda s: (s[1] < T*(1-1e-13)) & jnp.isfinite(s[0]).all() & (s[2] < maxit), body, (A, 0., 0, ramp, (1e300, 1e300, -1e300))); return A, k, ex, t
MODES = ('cons', 'dualE', 'dualF', 'dualG', 'dualB', 'dualS', 'new')
