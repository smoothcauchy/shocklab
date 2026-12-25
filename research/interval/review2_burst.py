"""Attack 2: is the bank released as a burst? The driven bubble of review2_bubble.py, with the driver switched off at t = .2. Follows the shocked gas of the quiet,
causally disconnected tube, whose exact state is constant in time. usage: review2_burst.py N rho_bubble mode"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import review2_lib as L, core_np as P, numpy as np, jax.numpy as jnp
N = int(sys.argv[1]); rb = float(sys.argv[2]); mode = sys.argv[3]; g = 5/3; l, r = (1., 0., 1.), (1., 0., .01); c = float(np.sqrt(g/rb))
def gh(A, t):
    u = jnp.where(t < .2, .8*c*jnp.sin(2*jnp.pi*t*c/.2), 0.); one = jnp.ones(L.NG); left = jnp.stack([rb*one, rb*u*one, (1/(g-1)+.5*rb*u*u)*one, rb*(1/rb**g)**(1/(g+1))*one]); return jnp.concatenate([left, A, jnp.repeat(A[:, -1:], L.NG, 1)], 1)
def tail(t0): return lambda A, t: gh(A, t+t0)
x = (np.arange(N)+.5)/N; b = x < .2; W = np.stack([np.where(b, rb, 1.), np.where(b, .8*c*np.sin(2*np.pi*x/.2), 0.), np.where(x < .7, 1., .01)]); w = P.waves(l, r, g)[2]['R']; ps, us = P.star(l, r, g); A = L.from_prim(W, g); t = 0.
for T in (.16, .18, .199, .203, .21, .22, .24, .27, .3):
    A, st, e, _ = L.solve(A, 1/N, g, T-t, .5, tail(t), mode); t = T; B = np.asarray(A); p = L.pressure(B, g, mode, L.outflow); u = B[1]/B[0]; q = (x > .7+us*T+2/N) & (x < .7+w[1]*T-2/N); m = (x > .7+us*.16-.01) & (x < .97)
    print(f'{mode} N={N} t={T:.3f} max u - min u {np.ptp(u):6.1f} | shocked quiet gas, over exact: S {np.mean((p/B[0]**g)[q])/(ps/w[3]**g):.3f} rho {B[0][q].mean()/w[3]:.3f} p {p[q].mean()/ps:.3f} | heat used/available there {np.mean((p/(g-1)/(B[2]-.5*B[1]**2/B[0]))[q]):.3f} | largest p anywhere x>.68 {p[x > .68].max():.3f} (exact {ps:.3f})', flush=True)
