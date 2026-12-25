"""P3. Extreme expansions. usage: p03_expansion.py leblanc | p03_expansion.py M N[,N..] [log]
Family: (rho,u,p) = (1,0,1) | (10^-M,0,10^-M), gamma 1.4, stopped when the exact shock has travelled 0.25 of the unit domain
(it starts at 0.5, so an error of up to +100% still fits; an earlier version stopped at 0.45 and silently capped the error at +11%).
Reports the relative shock-position error and the pointwise relative L1 density error."""
import sys, jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
from functools import partial

@partial(jax.jit)
def march_log(U, dx, g, T, cfl):
    """MUSCL-Hancock with slopes taken in log(rho), u, log(p): a cheap candidate that turned out not to help."""
    def body(s):
        U, t, k, f = s; w = J.prim(U, g); dt = jnp.minimum(f*cfl*dx/jnp.max(jnp.abs(w[1])+jnp.sqrt(g*w[2]/w[0])), T-t)
        W = J.prim(J.pad(U, 3), g); q = jnp.stack([jnp.log(W[0]), W[1], jnp.log(W[2])]); d = J.slopes(q, (2., 1.)); r, u, p = W[:, 2:-2]; dr, du, dp = r*d[0], d[1], p*d[2]
        h = .5*dt/dx; qh = q[:, 2:-2]-h*jnp.stack([(u*dr+r*du)/r, u*du+dp/r, (u*dp+g*p*du)/p]); e = lambda q: jnp.stack([jnp.exp(q[0]), q[1], jnp.exp(q[2])])
        F = J.hllc(e(qh+.5*d)[:, :-1], e(qh-.5*d)[:, 1:], g); return U-dt/dx*(F[:, 1:]-F[:, :-1]), t+dt, k+1, jnp.minimum(1., f*1.05)
    U, t, k, _ = jax.lax.while_loop(lambda s: (s[1] < T*(1-1e-13)) & jnp.isfinite(s[0]).all(), body, (U, 0., 0, .1)); return U, k, t

def go(L, R, g, dom, x0, T, N, dt=jnp.float64, log=False):
    xf = np.linspace(*dom, N+1); x = .5*(xf[1:]+xf[:-1]); c = lambda v: jnp.asarray(v, dt); U = c(P.cons(np.where(x < x0, np.array(L)[:, None], np.array(R)[:, None]), g))
    U, k, _ = march_log(U, xf[1]-xf[0], g, T, .8) if log else J.march(U, c(xf[1]-xf[0]), c(g), c(T), c(.9), c([2., 1.]))
    r = np.asarray(U, float)[0]; _, _, w = P.waves(L, R, g); S = w['R'][1]; mid = np.sqrt(w['R'][3]*R[0]); ex = P.sample(L, R, g, (x-x0)/T)[0]
    i = np.where(r > mid)[0][-1]
    if i+2 >= N: raise SystemExit(f'N={N}: numerical shock reached the boundary, measurement invalid')
    f = np.log(r[i]/mid)/np.log(r[i]/r[i+1]); return (x[i]+f*(x[1]-x[0])-x0-S*T)/(S*T), np.mean(abs(r-ex)/ex), int(k)

if sys.argv[1] == 'leblanc':
    for d in (jnp.float64, jnp.float32):
        for N in (450, 900, 1800, 3600): a = go((1., 0., 2/3*1e-1), (1e-3, 0., 2/3*1e-10), 5/3, (0, 9), 3., 6., N, d); print(f'LeBlanc {d.__name__} N={N:5d} shock position {a[0]:+.2e} relative L1 {a[1]:.2e}', flush=True)
else:
    m = int(sys.argv[1]); L, R = (1., 0., 1.), (10.**-m, 0., 10.**-m); T = .25/P.waves(L, R, 1.4)[2]['R'][1]; log = len(sys.argv) > 3
    for N in map(int, sys.argv[2].split(',')):
        for d in ((jnp.float64,) if log or N > 7000 else (jnp.float64, jnp.float32)): a = go(L, R, 1.4, (0, 1), .5, T, N, d, log); print(f'1e{m}:1 {"log slopes " if log else ""}{d.__name__} N={N:5d} steps {a[2]:5d} shock position {a[0]:+.2e} relative L1 {a[1]:.2e}', flush=True)
