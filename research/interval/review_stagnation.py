"""Referee test of (H) in the max norm at rest: is the order above 4 where the flow stagnates (u = 0), once time error is removed?
Cold sine, closure off, dt proportional to h^(5/4). Prints error of rho in the worst cell, its position, and the error away from stagnation points."""
import sys, high as H, review_hypothesis as Q, numpy as np
g = 5/3; T = .6/(2*np.pi); p0 = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-14; old = None
for N in map(int, sys.argv[1].split(',')):
    A = H.averages(lambda x: (1., np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); B, *_ = H.march(A, 1/N, g, T, .5*(50/N)**.25, 1e300, 'interval', H.periodic, True)
    e = abs(np.asarray(B[0])-Q.exact(N, 0., T, g, p0)[0]); x = (np.arange(N)+.5)/N; far = (abs(x-.5) > .02) & (x > .02) & (x < .98); v = np.array([e.max(), e[far].max(), e.mean()])
    print(f'N={N:4d} rho error: max {v[0]:.2e} at x={x[e.argmax()]:.4f}, max away from u=0 {v[1]:.2e}, mean {v[2]:.2e}', '' if old is None else 'orders '+' '.join('%.2f' % o for o in np.log2(old/v)), flush=True); old = v
