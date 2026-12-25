"""First test of the interval closure. Research code, CPU, float64.

Cell averages fix only a range for the thermal energy: with velocity in [a, b] inside the cell, sub-cell kinetic energy is at
most rho (b - v)(v - a)/2 (Bhatia-Davis). So
    rho e  is in  [E - m^2/2rho - rho (b-v)(v-a)/2,  E - m^2/2rho].
The usual scheme always takes the upper end. Here a transported entropy proposes a value and it is clipped to the range.
Total energy is never overwritten, so conservation is exact.
"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
from functools import partial

def closure(U, R, g, bounds, mode):
    """U padded (3, n), R = rho * sigma padded, sigma = (p/rho^g)^(1/(g+1)). Returns primitive W and the clipped R."""
    r, m, E = U; v = m/r; top = E-.5*m*v
    if mode == 'standard': p = (g-1)*top; return jnp.stack([r, v, p]), r*(p/r**g)**(1/(g+1))
    dl, dr = v-jnp.roll(v, 1), jnp.roll(v, -1)-v; mono = dl*dr > 0
    # largest sub-cell kinetic energy the cell may claim. linear profile = rho du^2/24
    if bounds == 'bd': bank = jnp.where(mono, .5*r*jnp.abs(dl*dr), 0.)                                 # Bhatia-Davis, rigorous
    elif bounds[0] != 'q': bank = jnp.where(mono, float(bounds)*r*jnp.minimum(jnp.abs(dl), jnp.abs(dr))**2/24, 0.)      # multiple of the minmod-linear value
    else: bank = float(bounds[1:])*r*(jnp.where(mono, jnp.minimum(jnp.abs(dl), jnp.abs(dr))**2, 0.)/24+(dr-dl)**2/1440)   # variance of a quadratic
    th = (R/r)**(g+1)*r**g/(g-1); e = jnp.clip(th, jnp.maximum(top-bank, 0.), jnp.maximum(top, 1e-300)); p = (g-1)*e
    return jnp.stack([r, v, p]), r*(p/r**g)**(1/(g+1))

@partial(jax.jit, static_argnames=('mode', 'bounds', 'ghost', 'maxit'))
def march(U, dx, g, T, cfl, mode, bounds='bd', ghost=None, maxit=10**6):
    """MUSCL-Hancock + HLLC. sigma rides on the mass flux, upwinded and limited."""
    pad = (lambda A, t: jnp.pad(A, ((0, 0), (3, 3)), mode='edge')) if ghost is None else ghost
    def prims(U, R, t): A = pad(jnp.concatenate([U, R[None]]), t); return closure(A[:3], A[3], g, bounds, mode)
    def body(s):
        U, R, t, k, f = s; W, Rp = prims(U, R, t); W = W[:, 1:-1]; q = (Rp[1:-1]/W[0]); r, u, p = W
        dt = jnp.minimum(f*cfl*dx/jnp.max(jnp.abs(u)+jnp.sqrt(g*p/r)), T-t); h = .5*dt/dx
        Q = jnp.concatenate([W, q[None]]); Q = jnp.pad(Q, ((0, 0), (1, 1)), mode='edge'); d = J.slopes(Q, (2., 1.)); Q = Q[:, 2:-2]
        r, u, p, q = Q; dr, du, dp, dq = d
        H = Q-h*jnp.stack([u*dr+r*du, u*du+dp/r, u*dp+g*p*du, u*dq]); pos = lambda A: A.at[0].max(1e-300).at[2].max(1e-300)
        L, Rr = pos(H+.5*d)[:, :-1], pos(H-.5*d)[:, 1:]; F = J.hllc(L[:3], Rr[:3], g); Fs = F[0]*jnp.where(F[0] > 0, L[3], Rr[3])
        Un = U-dt/dx*(F[:, 1:]-F[:, :-1]); Rn = R-dt/dx*(Fs[1:]-Fs[:-1])
        _, Rn = prims(Un, Rn, t+dt); return Un, Rn[3:-3], t+dt, k+1, jnp.minimum(1., f*1.05)
    W = J.prim(U, g); R = W[0]*(W[2]/W[0]**g)**(1/(g+1))
    U, R, t, k, _ = jax.lax.while_loop(lambda s: (s[2] < T*(1-1e-13)) & (s[3] < maxit) & jnp.isfinite(s[0]).all(), body, (U, R, 0., 0, .1))
    A = pad(jnp.concatenate([U, R[None]]), t); W, _ = closure(A[:3], A[3], g, bounds, mode); return U, W[:, 3:-3], k, t

def riemann(name, L, R, g, T, x0, dom, N, mode, cfl=.8, bounds='bd'):
    xf = np.linspace(*dom, N+1); x = .5*(xf[1:]+xf[:-1]); U0 = jnp.asarray(P.cons(np.where(x < x0, np.array(L)[:, None], np.array(R)[:, None]), g))
    U, W, k, t = march(U0, xf[1]-xf[0], g, T, cfl, mode, bounds); ex = P.sample(L, R, g, (x-x0)/T); r = np.asarray(U[0]); W = np.asarray(W)
    if not np.isfinite(r).all(): return None
    w = P.waves(L, R, g)[2]; out = [np.sum(abs(r-ex[0]))/np.sum(ex[0]), np.mean(abs(r-ex[0])/ex[0]), np.mean(abs(W[2]-ex[2])/ex[2])]
    if w['R'][0] == 'S':
        S = w['R'][1]; mid = np.sqrt(w['R'][3]*R[0]); i = np.where(r > mid)[0][-1]; out.append((x[i]+.5*(x[1]-x[0])-x0-S*T)/(S*T))
    F = lambda W: np.array([W[0]*W[1], W[0]*W[1]**2+W[2], W[1]*(g/(g-1)*W[2]+.5*W[0]*W[1]**2)]); fl = F(np.array(L))-F(np.array(R))
    out.append(np.max(abs((np.asarray(U)-np.asarray(U0)).sum(1)*(xf[1]-xf[0])-T*fl)/np.maximum(abs(np.asarray(U0).sum(1)*(xf[1]-xf[0])), 1e-3))); return out

if __name__ == '__main__':
    C = {'sod': ((1., 0., 1.), (.125, 0., .1), 1.4, .2, .5, (0, 1)), 'lax': ((.445, .698, 3.528), (.5, 0., .571), 1.4, .14, .5, (0, 1)),
         'strong': ((1., 0., 1000.), (1., 0., .01), 1.4, .012, .5, (0, 1)), 'collision': ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 1.4, .035, .4, (0, 1)),
         'leblanc': ((1., 0., 2/30), (1e-3, 0., 2/3e10), 5/3, 6., 3., (0, 9))}
    for m in (4, 6): L, R = (1., 0., 1.), (10.**-m, 0., 10.**-m); C[f'1e{m}'] = (L, R, 1.4, .25/P.waves(L, R, 1.4)[2]['R'][1], .5, (0, 1))
    names = sys.argv[1].split(','); Ns = [int(v) for v in sys.argv[2].split(',')]
    for n in names:
        L, R, g, T, x0, dom = C[n]
        for N in Ns:
            for mode in ('standard', 'interval'):
                o = riemann(n, L, R, g, T, x0, dom, N, mode); print(f'{n:9s} N={N:5d} {mode:9s}', 'FAILED' if o is None else f'E1 {o[0]:.3e} E_GR {o[1]:.3e} p-err {o[2]:.3e}'+(f' x_shock {o[3]:+.2e}' if len(o) > 4 else '')+f' conservation {o[-1]:.0e}', flush=True)
