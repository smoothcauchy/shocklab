"""Interval closure on a fifth-order finite-volume base (WENO5 faces, HLLC, SSPRK(10,4)).

Evolved, all in conservation form: rho, m, E and R = rho sigma with sigma = (p/rho^g)^(1/(g+1)).
Budget of a cell: X = E - m^2/2rho - rho e(sigma), the energy not explained by resolved motion plus adiabatic heat.
Sub-cell energy of smooth flow, from a quadratic profile of u and p:
    K = [rho du^2 + dp^2/(rho c^2)]/24 + [rho D2u^2 + D2p^2/(rho c^2)]/1440   (du = central difference, D2u = second difference)
Closure: keep the transported entropy while |X - K| <= C K*, K* = largest K of the cell and its two neighbours. Otherwise move
the thermal energy to the nearest end of the range. Where the flow is uniform K* = 0 and this is the usual recovery.
Total energy is never modified.
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
from functools import partial
NG = 5

def closure(A, g, C, mode):
    """A = (rho, m, E, R) padded. Returns W = (rho, u, p, sigma), and where the entropy was changed.
    Thermal energy keeps its transported adiabat while |X - K| <= C K*, with K* the largest K of the cell and its neighbours."""
    r, m, E, R = A; v = m/r; top = E-.5*m*v; sg = R/r; pa = sg**(g+1)*r**g; ea = pa/(g-1)
    if mode == 'standard': p = (g-1)*top; return jnp.stack([r, v, p, (jnp.maximum(p, 1e-300)/r**g)**(1/(g+1))]), jnp.ones_like(r)
    L, Rt = (lambda q: jnp.roll(q, 1)), (lambda q: jnp.roll(q, -1)); q2 = lambda q: (.5*(Rt(q)-L(q)))**2/24+(Rt(q)-2*q+L(q))**2/1440
    mx = lambda q: jnp.maximum(q, jnp.maximum(L(q), Rt(q)))
    K = r*q2(v)+q2(pa)/(g*mx(pa)); Ks = mx(K)   # largest nearby pressure: next to a shock the local one is almost zero and K would blow up
    lo, up = top-K-C*Ks, top-K+C*Ks
    e = jnp.clip(ea, lo, jnp.maximum(jnp.maximum(up, Ks), 1e-300)); hit = e != ea   # up >= top when C >= 1, so the second bound matters only if top <= 0
    return jnp.stack([r, v, (g-1)*e, jnp.where(hit, ((g-1)*e/r**g)**(1/(g+1)), sg)]), hit

def weno(q):
    L = J.weno5(q[..., :-5], q[..., 1:-4], q[..., 2:-3], q[..., 3:-2], q[..., 4:-1]); R = J.weno5(q[..., 5:], q[..., 4:-1], q[..., 3:-2], q[..., 2:-3], q[..., 1:-4]); return L, R

@partial(jax.jit, static_argnames=('mode', 'ghost', 'linear', 'ramp', 'when'))
def march(A, dx, g, T, cfl, C, mode, ghost, linear=False, ramp=False, when='step'):
    """A = (rho, m, E, R) cell averages. ghost(A, t) pads by NG cells."""
    """when: apply the closure after every full 'step' or every Runge-Kutta 'stage'. Between applications p follows the transported adiabat.
    Returns averages, W, steps, clips, and the total entropy (integral of R) added and removed by the closure."""
    adia = lambda G: (lambda r, m, R: jnp.stack([r, m/r, (R/r)**(g+1)*r**g, R/r]))(G[0], G[1], G[3])
    stage = when == 'stage' or mode == 'standard'
    def fix(A, t): W, hit = closure(ghost(A, t), g, C, mode); W = W[:, NG:-NG]; return A.at[3].set(W[0]*W[3]), hit[NG:-NG]
    def rhs(A, t):
        G = ghost(A, t); W = closure(G, g, C, mode)[0] if stage else adia(G); r, v, p, s = W; n = r.size-5; m = G[1]
        lin = lambda a, b, c, d, e: (2*a-13*b+47*c+27*d-3*e)/60; f = lin if linear else J.weno5; at = lambda q, i: q[i:i+n]
        def side(ix, c):
            w = at(v, c); sn = [at(s, i) for i in ix]; near = jnp.stack(sn[1:4]); lim = jnp.minimum(near.max(0)-sn[2], sn[2]-near.min(0))   # a cell may not export more entropy than a monotone profile holds
            return jnp.stack([f(*[at(r, i) for i in ix]), f(*[at(m, i)-w*at(r, i) for i in ix]), sn[2]+jnp.clip(f(*sn)-sn[2], -lim, lim)]), w   # momentum in the frame of the upwind cell
        (L, vL), (Rr, vR) = side((0, 1, 2, 3, 4), 2), side((5, 4, 3, 2, 1), 3)
        def st(Q, w, c):
            ok = (Q[0] > .05*r[c]) & (Q[2] > 0); rf = jnp.where(ok, Q[0], r[c]); uf = jnp.where(ok, w+Q[1]/rf, v[c]); sf = jnp.where(ok, Q[2], s[c]); return jnp.stack([rf, uf, sf**(g+1)*rf**g]), sf
        (WL, sL), (WR, sR) = st(L, vL, slice(2, -3)), st(Rr, vR, slice(3, -2)); F = J.hllc(WL, WR, g); F = jnp.concatenate([F, (F[0]*jnp.where(F[0] > 0, sL, sR))[None]])
        k = NG-3; F = F[:, k:-k]; return -(F[:, 1:]-F[:, :-1])/dx
    def body(st):
        A, t, k, f, n, up, dn = st; W = closure(ghost(A, t), g, C, mode)[0]; dt = jnp.minimum(f*cfl*dx/jnp.max(jnp.abs(W[1])+jnp.sqrt(g*W[2]/W[0])), T-t)
        h = dt/6; mid = fix if stage else (lambda A, t: (A, jnp.zeros(1, int))); s = lambda A, t: mid(A+h*rhs(A, t), t+h); q1 = A; q2 = A; c = t; hits = 0
        for i in range(5): q1, z = s(q1, c); c = c+h; hits = hits+z.sum()
        q2 = (q2+9*q1)/25; q1 = 15*q2-5*q1; c = t+dt/3; q1, z = mid(q1, c)
        for i in range(4): q1, z = s(q1, c); c = c+h; hits = hits+z.sum()
        B = q2+.6*q1+.1*dt*rhs(q1, t+dt); A, z = fix(B, t+dt); d = A[3]-B[3]
        return A, t+dt, k+1, jnp.minimum(1., f*1.05), n+hits+z.sum(), up+dx*jnp.maximum(d, 0).sum(), dn+dx*jnp.maximum(-d, 0).sum()
    A, t, k, _, n, up, dn = jax.lax.while_loop(lambda s: (s[1] < T*(1-1e-13)) & jnp.isfinite(s[0]).all() & (s[2] < 200000), body, (A, 0., 0, .1 if ramp else 1., 0, 0., 0.))
    return A, closure(ghost(A, t), g, C, mode)[0][:, NG:-NG], k, n, up, dn
periodic = lambda A, t: jnp.pad(A, ((0, 0), (NG, NG)), mode='wrap'); outflow = lambda A, t: jnp.pad(A, ((0, 0), (NG, NG)), mode='edge')
def wall(A, t): return jnp.concatenate([A[:, :NG][:, ::-1]*jnp.array([1., -1., 1., 1.])[:, None], A, jnp.repeat(A[:, -1:], NG, 1)], 1)

GX, GW = np.polynomial.legendre.leggauss(8)
def averages(f, N, dom=(0, 1)):
    """Exact-to-round-off cell averages of (rho, m, E, R) from a point function x -> (rho, u, p, sigma, g)."""
    h = (dom[1]-dom[0])/N; x = dom[0]+(np.arange(N)[:, None]+.5+.5*GX)*h; r, u, p, s, g = f(x); a = lambda q: (q*np.ones_like(x)*GW).sum(1)/2
    return jnp.asarray(np.stack([a(r), a(r*u), a(p/(g-1)+.5*r*u*u), a(r*s)]))

def sine(N, p0, mode, C=1., g=5/3, frac=.6, cfl=.5, linear=False, when='step'):
    A = averages(lambda x: (1., np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); B, W, k, n, up, dn = march(A, 1/N, g, frac/(2*np.pi), cfl, C, mode, periodic, linear, False, when)
    W = np.asarray(W); s = W[2]/W[0]**g/p0; return s.max(), s.min(), (W[0]*s).mean(), float(jnp.max(jnp.abs((B-A)[:3].mean(1)))), int(n)/(10*int(k)*N)
def pulse(N, M, mode, C=1., g=1.4, cfl=.5, linear=False, when='step'):
    c = np.sqrt(g); A = averages(lambda x: ((r := 1+.2*np.exp(-((x-.5)/.08)**2)), M*c, r**g, 1., g), N); B, W, k, n, up, dn = march(A, 1/N, g, 1/(M*c+3), cfl, C, mode, periodic, linear, False, when); W = np.asarray(W); return np.max(abs(W[2]/W[0]**g-1)), int(n)/(10*int(k)*N)

if __name__ == '__main__':
    F = lambda o: f'S max {o[0]:.6g} min {o[1]:.4g} mean {o[2]:.6g} clip {o[4]:.1e} cons {o[3]:.0e}'
    if sys.argv[1] == 'sine':
        for p0 in map(float, sys.argv[2].split(',')):
            for N in map(int, sys.argv[3].split(',')):
                for lin in (False, True): print(f'sine p0={p0:.0e} N={N:3d} {"linear5" if lin else "weno5  "} standard: {F(sine(N, p0, "standard", linear=lin))}\n{"":33s}interval: {F(sine(N, p0, "interval", linear=lin))}', flush=True)
    else:
        for M in (1, 10, 100, 1000):
            for N in (50, 100, 200, 400): print(f'pulse Mach {M} N={N} max|S-1| (clip share):', ' | '.join(f'{m} %.1e (%.1e)' % pulse(N, M, m) for m in ('standard', 'interval')), flush=True)
