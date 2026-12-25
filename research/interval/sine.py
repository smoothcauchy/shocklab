"""Cold sine flow: u = A sin(2 pi x), rho = 1, p = p0, periodic, stopped at 60% of the caustic time. Isentropic for all time shown."""
import sys, adiabat as A, proto as I, jax, jax.numpy as jnp, numpy as np
def sine(N, p0, mode, bounds, g=5/3, amp=1., frac=.6):
    f = np.linspace(0, 1, N+1); k = 2*np.pi; m = amp*(np.cos(k*f[:-1])-np.cos(k*f[1:]))/k*N; q = amp**2*(.5-(np.sin(2*k*f[1:])-np.sin(2*k*f[:-1]))/(4*k)*N)
    U = jnp.asarray(np.stack([np.ones(N), m, p0/(g-1)+.5*q])); per = lambda A, t: jnp.pad(A, ((0, 0), (3, 3)), mode='wrap')
    U1, W, n, t = A.march2(U, jnp.full(N, p0**(1/(g+1))), 1/N, g, frac/(k*amp), .5, mode, bounds, per); W = np.asarray(W); U1 = np.asarray(U1); s = W[2]/W[0]**g/p0
    top = U1[2]-.5*U1[1]**2/U1[0]; kap = (top-W[2]/(g-1))
    return s.max(), s.min(), (W[0]*s).mean(), abs(U1.sum(1)-np.asarray(U).sum(1)).max()/N, np.mean(abs(s-1) < 1e-10)
if __name__ == '__main__':
    for p0 in map(float, sys.argv[1].split(',')):
        for N in (50, 100, 200, 400, 800):
            print(f'sine p0={p0:.0e} N={N:3d}  S/S0 max, min, mass mean, fraction of cells exact:', ' | '.join(f'{b} {o[0]:.3g} {o[1]:.3g} {o[2]:.4g} {o[4]:.2f}' for b in ('std', 'bd', '2', 'q2') for o in [sine(N, p0, 'standard' if b == 'std' else 'interval', 'bd' if b == 'std' else b)]), flush=True)
