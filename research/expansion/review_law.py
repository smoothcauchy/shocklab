"""Is A in error = A/K a property of the problem or of the scheme? Uniform mesh, K > 1. Rows: author's scheme with three fluxes, first order,
then the independent scheme. Printed: error * K at increasing N."""
import numpy as np, solver as V, review_scheme as R
from common import Problem
for M, Ns in ((3, (1600, 3200, 6400, 12800)), (4, (6400, 12800, 25600))):
    q = Problem(M); K = np.array(Ns)/q.N1; U0, x0 = q.initial(Ns[-1], tracers=False)
    for name, rec, sol in (('PLM HLLC', 1, 0), ('PLM exact flux', 1, 1), ('PLM HLL', 1, 2), ('first order exact flux', 0, 1)):
        out = V.march(U0.copy(), x0, q.g, 0., np.array(Ns)*q.T, q.mid, .9, rec, sol, .1, 10**9)[0]; print(f'M={M} {name:24s} K = '+' '.join(f'{k:.2f}' for k in K)+'  error*K = '+' '.join(f'{v:+.5f}' for v in (out/(q.S*np.array(Ns)*q.T)-1)*K), flush=True)
    e = []
    for N in Ns[:3 if M == 3 else 1]: U, xf, I = R.solve(R.riemann_data(q.L, q.R, .5, q.g), N, .5, q.T, q.g, q.c0); e.append((R.locate(U[0], .5*(xf[1:]+xf[:-1]), q.mid)-.5)/.25-1)
    print(f'M={M} {"independent scheme":24s} error*K = '+' '.join(f'{v*k:+.5f}' for v, k in zip(e, K)), flush=True)
