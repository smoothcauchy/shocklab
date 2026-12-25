"""Attack 1: a dilute, fast region beside a dense quiet one that has its own strong shock. Pressure is 1 on both sides of the interface at x = .2.
The shock tube at x = .7 is causally disconnected from the bubble. Its shocked gas (x > .87 at the final time) must be the exact Riemann state whatever the
bubble does. The first wave of the bubble has just passed x = .68 at the end, so compare the L1 columns with `cons`, not with zero. The bubble holds sound waves of Mach number M_b that are either free (they steepen and die) or fed by the left boundary
(a pulsating dilute wind). usage: review2_bubble.py free|driven N[,N..] rho_bubble M_b modes"""
import sys, os; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'probes'))
import review2_lib as L, core_np as P, numpy as np, jax.numpy as jnp
kind, rb, Mb, modes = sys.argv[1], float(sys.argv[3]), float(sys.argv[4]), sys.argv[5].split('+'); g = 5/3; T = .3; l, r = (1., 0., 1.), (1., 0., .01); c = float(np.sqrt(g/rb))
def driven(A, t):
    u = Mb*c*jnp.sin(2*jnp.pi*t*c/.2); one = jnp.ones(L.NG); left = jnp.stack([rb*one, rb*u*one, (1/(g-1)+.5*rb*u*u)*one, rb*(1/rb**g)**(1/(g+1))*one]); return jnp.concatenate([left, A, jnp.repeat(A[:, -1:], L.NG, 1)], 1)
gh = driven if kind == 'driven' else L.walls; w = P.waves(l, r, g)[2]['R']; us = P.star(l, r, g)[1]
for N in map(int, sys.argv[2].split(',')):
    x = (np.arange(N)+.5)/N; b = x < .2; W = np.stack([np.where(b, rb, 1.), np.where(b, Mb*c*np.sin(2*np.pi*x/.2), 0.), np.where(x < .7, 1., .01)]); ex = P.sample(l, r, g, (x-.7)/T); q = x > .68; Sx = ex[2]/ex[0]**g; post = (x > .7+us*T+2.5/N) & (x < .7+w[1]*T-2.5/N)
    for mode in modes:
        B, st, e, t = L.solve(L.from_prim(W, g), 1/N, g, T, .5, gh, mode); B = np.asarray(B); p = L.pressure(B, g, mode, L.outflow); u = B[1]/B[0]; s = p/B[0]**g; i = np.where((B[0] > np.sqrt(w[3])) & q)[0]; i = i[-1] if len(i) else 0
        print(f'{kind} rho_b={rb:g} M_b={Mb:g} N={N:4d} {mode:5s} x>.68: L1(rho) {np.mean(abs(B[0]-ex[0])[q]):.3e} L1(p) {np.mean(abs(p-ex[2])[q]):.3e} | shocked gas ({post.sum()} cells): S/exact {np.mean((s/Sx)[post]):.3f} rho/exact {np.mean((B[0]/ex[0])[post]):.3f} p/exact {np.mean((p/ex[2])[post]):.3f} | shock moved {x[i]+.5/N-.7:.4f} (exact {w[1]*T:.4f}) | final max u - min u {np.ptp(u):.1f}, tolerance/e_quiet {(np.ptp(u)/N)**2/(.01/(g-1)):.2g}, steps {int(st)}', flush=True)
