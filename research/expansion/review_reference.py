"""Independent value for the reference shock positions of the two plane non-Riemann problems (M = 6): the scheme of review_scheme.py, no
shared code (other flux, limiter, time stepping, mesh), refined in N and n0 together. Compared with the Lagrangian levels.
usage: review_reference.py gradient|waves"""
import sys, numpy as np, problems as Q, review_scheme as R
name = sys.argv[1]; g = 1.4; l, r, _, Te = Q.make(name, 6); c0 = (g*l(np.array([.5]))[2][0]/l(np.array([.5]))[0][0])**.5; z, wt = np.polynomial.legendre.leggauss(5)
def init(xf):
    x = .5*(xf[1:]+xf[:-1])[:, None]+.5*np.diff(xf)[:, None]*z; a, b = l(x), r(x); s = x < .5; q, u, p = (np.where(s, i, j) for i, j in zip(a, b)); return np.array([(q*wt).sum(1)/2, (q*u*wt).sum(1)/2, ((p/(g-1)+.5*q*u*u)*wt).sum(1)/2])
s = [float(np.load(f'results/ref_{name}_M6_{k}.npz')['shock']) for k in range(4)]; d = np.diff(s); ref = 2*s[3]-s[2]
print(f'{name}: Lagrangian levels '+' '.join(f'{v:.5f}' for v in s)+f'  ratios of successive changes {d[0]/d[1]:.1f} {d[1]/d[2]:.1f}  value used {ref:.5f}')
for N, n0 in ((800, 16), (1600, 24), (3200, 32)):
    U, xf, I = R.solve(init, N, .5, Te, g, c0, L=12, n0=n0); x = R.locate(R.prim(U, g)[2], .5*(xf[1:]+xf[:-1]), 5e-6); print(f'  independent N={N} n0={n0}: {x:.5f}   difference from the value used {100*(x-ref)/(ref-.5):+.3f}% of the distance', flush=True)
