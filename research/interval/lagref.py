"""Independent reference for the cold collision: staggered Lagrangian scheme with artificial viscosity (von Neumann-Richtmyer type) and
compatible energy (Caramana et al. 1998), so total energy is conserved and cold gas stays on its adiabat by construction. It shares no code
or idea with the interval scheme. usage: lagref.py cells p0 -> writes nothing, prints; import cell_means for comparisons."""
import sys, numpy as np, numba as nb

@nb.njit(cache=True)
def solve(M, p0, g, T, cq, cl):
    x = np.arange(M+1)/M; u = np.sin(2*np.pi*x); m = np.full(M, 1./M); e = np.full(M, p0/(g-1)); rho = np.ones(M); t = 0.; F = np.zeros(M); k = 0
    def_force = lambda: None
    while t < T:
        dt = T-t
        for j in range(M):
            c = np.sqrt(g*(g-1)*e[j]); du = max(u[j]-u[j+1], 0.); dt = min(dt, .2*(x[j+1]-x[j])/(c+1.5*cq*du+1e-300))
        xo, uo, eo = x.copy(), u.copy(), e.copy(); un = u.copy()
        for it in range(2):   # predictor, corrector with time-centred forces
            for j in range(M):
                r = m[j]/(x[j+1]-x[j]); du = un[j+1]-un[j]; p = (g-1)*r*e[j]; q = r*(cq*du*du+cl*np.sqrt(g*(g-1)*e[j])*abs(du)) if du < 0 else 0.; F[j] = p+q
            un1 = uo.copy()
            for i in range(M+1):
                L = F[i-1] if i > 0 else F[M-1]; R = F[i] if i < M else F[0]; mn = .5*((m[i-1] if i > 0 else m[M-1])+(m[i] if i < M else m[0])); un1[i] = uo[i]+dt*(L-R)/mn
            uh = .5*(uo+un1); w = 1. if it == 1 else .5
            for j in range(M): en = eo[j]-dt*F[j]*(uh[j+1]-uh[j])/m[j]; e[j] = en if it == 1 else .5*(eo[j]+en)
            x = xo+w*dt*uh; un = un1 if it == 1 else uh
        u = un; t += dt; k += 1
    return x, u, e, m, k

def cell_means(M, p0, N, g=5/3, T=.5):
    x, u, e, m, k = solve(M, p0, g, T, 2., .5); r = m/np.diff(x); f = np.linspace(0, 1, N+1); X = np.concatenate([x-1, x[1:], x[1:]+1])  # periodic copies
    mass = np.concatenate([[0], np.cumsum(np.tile(m, 3))]); rho = np.diff(np.interp(f, X, mass))*N; vol = lambda q: np.diff(np.interp(f, X, np.concatenate([[0], np.cumsum(np.tile(q*np.diff(x), 3))])))*N
    en = (m*e).sum()+.5*(m*.5*(u[1:]**2+u[:-1]**2)).sum(); return rho, vol((5/3-1)*r*e), en

if __name__ == '__main__':
    p0 = float(sys.argv[2]); R = {}
    for M in map(int, sys.argv[1].split(',')):
        r, p, en = cell_means(M, p0, 100); R[M] = r; mid = slice(47, 53); print(f'Lagrangian M={M} p0={p0:.0e}: centre rho {r[mid].mean():.4f} p {p[mid].mean():.5f} | energy drift {abs(en-(p0*1.5+.25)):.1e}', '' if M//2 not in R else f'| L1 change from half the cells {np.mean(abs(r-R[M//2])):.2e}', flush=True)
