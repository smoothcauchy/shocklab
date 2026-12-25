"""P6. Shu-Osher as in Greenough & Rider 2004: do their PLMDE and WENO5 errors reproduce, and does the WENO variant matter?
x in [-5,5], shock at x=-4, rho = 1 - 0.2 sin(5 pi x), t = 1.8. Error = their relative L1 on density.
usage: python p06_shu_osher.py ref        (about 45 s, writes so_ref.npy)
       python p06_shu_osher.py N [N ...]  (needs so_ref.npy)
"""
import sys, os
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np
from functools import partial
import core_np as P, core_jax as J
g = 1.4; HERE = os.path.dirname(os.path.abspath(__file__)); REF = os.path.join(HERE, 'so_ref.npy')

def ic(N, point=False):
    xf = np.linspace(-5, 5, N+1); dx = 10/N; x = .5*(xf[1:]+xf[:-1]); k = 5*np.pi
    r = 1-.2*np.sin(k*x) if point else 1-.2*(np.cos(k*xf[:-1])-np.cos(k*xf[1:]))/(k*dx)
    return jnp.asarray(P.cons(np.where(x < -4, np.array([3.857143, 2.629369, 10.33333])[:, None], np.stack([r, 0*r, 1+0*r])), g)), dx

@partial(jax.jit, static_argnames='local')
def weno(U, dx, fac, local, T=1.8, cfl=.6):
    def body(s):
        U, t, f = s; w = J.prim(U, g); dt = jnp.minimum(f*cfl*dx/jnp.max(jnp.abs(w[1])+jnp.sqrt(g*w[2]/w[0])), T-t); R = lambda V: J.rhs_weno(V, dx, g, fac, local)
        a = U+dt*R(U); b = .75*U+.25*(a+dt*R(a)); return U/3+2/3*(b+dt*R(b)), t+dt, jnp.minimum(1., f*1.05)
    return jax.lax.while_loop(lambda s: (s[1] < T*(1-1e-13)) & jnp.isfinite(s[0]).all(), body, (U, 0., .1))[0]

if sys.argv[1] == 'ref':
    U, dx = ic(25600); np.save(REF, np.asarray(J.march(U, dx, g, 1.8, .9, jnp.array([2., 1.]))[0][0])); sys.exit()
ref = np.load(REF); pub = {200: (1.858e-2, 2.104e-2), 400: (1.837e-2, 1.959e-2), 800: (1.669e-2, 1.626e-2), 1600: (7.018e-3, 4.001e-3), 3200: (2.423e-3, 1.358e-3)}
for N in map(int, sys.argv[1:]):
    avg = ref.reshape(N, -1).mean(1); m = ref.reshape(N, -1); k = m.shape[1]//2; pt = .5*(m[:, k-1]+m[:, k]); e = lambda a, b: np.mean(abs(a-b)/b)
    U, dx = ic(N); plm = e(np.asarray(J.march(U, dx, g, 1.8, .9, jnp.array([2., 1.]))[0][0]), avg)
    print(f'N={N} published PLMDE {pub[N][0]:.2e} WENO {pub[N][1]:.2e} | ours PLM {plm:.2e}', flush=True)
    for name, fac, loc, point in (('global LF x1.1', 1.1, False, False), ('global LF x1.0', 1., False, False), ('local LF x1.0', 1., True, False), ('local LF, point values', 1., True, True)):
        V, dx = ic(N, point); w = e(np.asarray(weno(V, dx, fac, loc)[0]), pt if point else avg); print(f'   WENO5 {name:24s} {w:.2e}  ours/published {w/pub[N][1]:.2f}  PLM/WENO {plm/w:.2f} (published {pub[N][0]/pub[N][1]:.2f})', flush=True)
