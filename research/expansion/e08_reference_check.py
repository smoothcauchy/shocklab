"""E8. The Lagrangian reference against the exact Riemann solution, on three resolutions. usage: e08_reference_check.py M"""
import sys, time, numpy as np
from common import Problem; import lagrange as Lg
M = float(sys.argv[1]); q = Problem(M); c = lambda s: (lambda x: tuple(np.full_like(x, v) for v in s)); lev = np.sqrt(q.p*q.R[2])
for m0, w0, ratio, hmax in ((4e-8, 2e-4, 1.04, 1/500), (1e-8, 1e-4, 1.02, 1/1000), (2.5e-9, 5e-5, 1.01, 1/2000)):
    t = time.time(); R = Lg.reference(c(q.L), c(q.R), (0., 1.), .5, q.T, q.g, 0, m0, w0, ratio, hmax); xc = .5*(R['x'][1:]+R['x'][:-1])
    print(f'M={M:g} zones {len(xc)} steps {R["steps"]} {time.time()-t:.0f}s  shock {(Lg.p_front(xc, R["p"], lev)-.5)/(q.S*q.T)-1:+.5f}  contact {(R["contact"]-.5)/(q.u*q.T)-1:+.5f}', flush=True)
