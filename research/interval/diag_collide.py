"""Where does the 1e-10 collision fail? Runs to increasing times and reports the state just before failure."""
import sys, dual as D, high as H, numpy as np, jax.numpy as jnp
N = int(sys.argv[1]); when = sys.argv[2]; p0 = 1e-10; g = 5/3
A0 = H.averages(lambda x: (1., np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); lo, hi = 0., .5
run = lambda T, cfl=.5: H.march(A0, 1/N, g, T, cfl, 1., 'interval', H.periodic, False, False, when)
ok = lambda T: np.isfinite(np.asarray(run(T)[0])).all()
if ok(.5): print(N, when, 'no failure'); W = np.asarray(run(.5)[1]); m = abs((np.arange(N)+.5)/N-.5) < .03; print('centre', W[0][m].mean(), W[2][m].mean()); sys.exit()
for _ in range(14): mid = .5*(lo+hi); lo, hi = (mid, hi) if ok(mid) else (lo, mid)
B, W, k, n, up, dn = run(lo); B, W = np.asarray(B), np.asarray(W); i = int(np.argmin(B[0])); j = int(np.argmax(abs(np.diff(W[1])))); print(f'N={N} {when} fails after t={lo:.4f} (caustic .1592), step {int(k)}; min rho {B[0].min():.2e} at cell {i}, max |u| {abs(W[1]).max():.3f}')
print('cfl .1 ok:', np.isfinite(np.asarray(run(.5, .1)[0])).all())
for c in range(max(j-4, 0), j+6): print(c, 'rho %.3e u %+.4f p %.2e S/S0 %.2e top %.2e' % (W[0][c], W[1][c], W[2][c], W[2][c]/W[0][c]**g/p0, B[2][c]-.5*B[1][c]**2/B[0][c]))
