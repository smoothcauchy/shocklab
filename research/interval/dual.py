"""Harder smooth and mixed tests, with a conventional dual-energy scheme as a second baseline.

dual-energy (Bryan et al. 1995 style, single-cell criterion): use total energy where (E - m^2/2rho)/E > eta, otherwise the transported
adiabat. E is never overwritten here, so it also conserves energy. Its weakness is the threshold eta (1e-3 is customary).
usage: dual.py sine|mixed|collide [warm]|tubes names N[,N..]
"""
import sys, high as H, jax, jax.numpy as jnp, numpy as np
P, NG = H.P, H.NG
_interval = H.closure; g_ = 5/3

def closure(A, g, C, mode):
    if mode == 'deaverage':
        # After WHAM (Tchekhovskoy et al. 2007): sixth-order point values of rho, m, E at the cell centre, pressure from those.
        # Our simplification: fall back to the plain average where the result is not positive, instead of their 5-10% switch.
        S = lambda k: jnp.roll(A[:3], k, 1); Q = A[:3]-(S(1)-2*A[:3]+S(-1))/24+3/640*(S(2)-4*S(1)+6*A[:3]-4*S(-1)+S(-2))
        r, m, E, _ = A; top = E-.5*m*m/r; pt = Q[2]-.5*Q[1]**2/Q[0]; ok = (Q[0] > .2*r) & (pt > 0)
        sg = jnp.where(ok, ((g-1)*jnp.maximum(pt, 1e-300)/jnp.maximum(Q[0], 1e-300)**g)**(1/(g+1)), ((g-1)*jnp.maximum(top, 1e-300)/r**g)**(1/(g+1)))
        return jnp.stack([r, m/r, sg**(g+1)*r**g, sg]), ok
    if mode[:4] != 'dual': return _interval(A, g, C, mode)
    eta = float(mode[4:]); r, m, E, R = A; v = m/r; top = E-.5*m*v; sg = R/r; ea = sg**(g+1)*r**g/(g-1); use = top/E > eta; e = jnp.where(use, top, ea)
    return jnp.stack([r, v, (g-1)*e, jnp.where(use, (jnp.maximum((g-1)*e, 1e-300)/r**g)**(1/(g+1)), sg)]), use
H.closure = closure
MODES = ('standard', 'dual1e-3', 'dual1e-1', 'deaverage', 'interval')

def march(A, N, g, T, mode, ghost, dom=1., cfl=.5, ramp=False): return H.march(A, dom/N, g, T, cfl, 1., mode, ghost, False, ramp)

def mixed(N, p0, mode, g=5/3, frac=.6):
    """Cold sine flow with a smooth 4:1 entropy variation: S is a material invariant, so its range must not change."""
    f = lambda x: (1., np.sin(2*np.pi*x), p0*(1+.6*np.cos(2*np.pi*x)), (p0*(1+.6*np.cos(2*np.pi*x)))**(1/(g+1)), g)
    B, W, k, n, up, dn = march(H.averages(f, N), N, g, frac/(2*np.pi), mode, H.periodic); W = np.asarray(W); s = W[2]/W[0]**g/p0; ex = lagr(N, frac/(2*np.pi)); return np.mean(abs(s-ex)*W[0]), s.max(), s.min()

def collide(N, p0, mode, g=5/3, T=.5):
    """Cold sine flow run well past the caustic (at 1/2pi = .159), so two strong shocks form at x = .5 (after Ryu et al. 1993)."""
    B, W, k, n, up, dn = march(H.averages(lambda x: (1., np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N), N, g, T, mode, H.periodic); return np.asarray(W), np.asarray(B)

def lagr(N, t):
    """Exact entropy at cell centres in the pressureless limit: x = a + t sin(2 pi a)."""
    x = (np.arange(N)+.5)/N; a = x.copy()
    for _ in range(200): a = a-(a+t*np.sin(2*np.pi*a)-x)/(1+2*np.pi*t*np.cos(2*np.pi*a))
    return 1+.6*np.cos(2*np.pi*a)

if __name__ == '__main__':
    if sys.argv[1] == 'mixed':
        for p0 in (1e-3, 1e-6, 1e-10):
            for N in (50, 100, 200): print(f'mixed entropy p0={p0:.0e} N={N:3d} mean|S-exact|, max (1.6), min (.4):', ' | '.join('%s %.2e %.3g %.3g' % ((m,)+mixed(N, p0, m)) for m in MODES), flush=True)
    elif sys.argv[1] == 'collide':
        ref = collide(1600, 1e-2, 'standard')[0] if len(sys.argv) > 2 and sys.argv[2] == 'warm' else None
        for p0 in ((1e-2,) if ref is not None else (1e-6, 1e-10, 1e-14)):
            for N in (100, 200, 400):
                for m in MODES:
                    W, B = collide(N, p0, m); x = (np.arange(N)+.5)/N; s = W[2]/W[0]**g_/p0; pre = (x < .2) | (x > .8); mid = abs(x-.5) < .03
                    print(f'collide p0={p0:.0e} N={N} {m:9s}', 'FAILED' if not np.isfinite(W).all() else f'pre-shock S/S0 median {np.median(s[pre]):.4g} max {s[pre].max():.4g} | centre rho {W[0][mid].mean():.4f} p {W[2][mid].mean():.5f} | energy drift {abs(B[2].mean()-(p0/(g_-1)+.25)):.0e}'+('' if ref is None else f' | L1(rho) against fine standard {np.mean(abs(W[0]-ref[0].reshape(N, -1).mean(1))):.3e}'), flush=True)
    elif sys.argv[1] == 'sine':
        def sine(N, p0, m, g=5/3): B, W, k, n, up, dn = march(H.averages(lambda x: (1., np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N), N, g, .6/(2*np.pi), m, H.periodic); W = np.asarray(W); s = W[2]/W[0]**g/p0; return s.max(), (W[0]*s).mean()
        for p0 in (1e-2, 1e-4, 1e-6, 1e-10):
            for N in (50, 100, 200): print(f'sine p0={p0:.0e} N={N:3d} S/S0 max, mean:', ' | '.join('%s %.4g %.4g' % ((m,)+sine(N, p0, m)) for m in MODES), flush=True)
    else:
        import shocks as Q
        for n in sys.argv[2].split(','):
            for N in map(int, sys.argv[3].split(',')):
                for m in MODES:
                    o = Q.noh(N, m, 'step') if n == 'noh' else Q.tube(n, N, m, 'step'); print(f'{n:9s} N={N} {m:9s}', 'FAILED' if o is None or not np.isfinite(o[0]) else (f'L1 {o[0]:.2e} wall {o[1]:.2f} plateau {o[2]:.4f}' if n == 'noh' else f'E1 {o[0]:.3e} E_GR {o[1]:.3e} x_shock {o[2]:+.2e}'), flush=True)
