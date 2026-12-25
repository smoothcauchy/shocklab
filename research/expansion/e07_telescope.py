"""E7. Riemann family with the telescoping start. usage: e07_telescope.py M solver n0 L|auto N[,N..]"""
import sys, time, numpy as np
from common import Problem, P; import telescope as T, solver as V
def shock(r, xf, mid, x0):
    x = .5*(xf[1:]+xf[:-1]); i = np.where(r > mid)[0][-1]
    if i+2 >= len(r): raise SystemExit('shock reached the boundary, measurement invalid')
    return x[i]+np.log(r[i]/mid)/np.log(r[i]/r[i+1])*(x[i+1]-x[i])-x0
if __name__ == '__main__':
    # optional last argument: offset of the jump inside its cell, in cells
    off = float(sys.argv[6]) if len(sys.argv) > 6 else 0.
    M, sol, n0 = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); q = Problem(M)
    for N in map(int, sys.argv[5].split(',')):
        L = T.levels(q.L, q.R, q.g, q.c0*q.T*N) if sys.argv[4] == 'auto' else int(sys.argv[4])
        xj = .5+off/N; f = lambda xf: np.clip((xj-xf[:-1])/np.diff(xf), 0, 1); cl, cr = (P.cons(np.array(s)[:, None], q.g) for s in (q.L, q.R))
        init = lambda xf: cl*f(xf)+cr*(1-f(xf))
        t0 = time.time(); U, xf, I = T.run(init, (0., 1.), N, xj, q.T, q.g, L=L, n0=n0, solver=sol, amax=q.c0); el = time.time()-t0
        x = .5*(xf[1:]+xf[:-1]); ex = q.exact((x-xj)/q.T); W = P.prim(U, q.g); bal = I['balance']
        i = np.argmin(abs(x-xj-(.5*(q.tail+q.u))*q.T)); j = np.argmin(abs(x-xj-.5*(q.u+q.S)*q.T))
        print(f'M={M:g} solver={sol} n0={n0} N={N:6d} L={L:2d} cells {I["cells"]:5d} steps {I["steps"]:6d} updates {I["updates"]:.2e} {el:5.1f}s | shock {shock(U[0], xf, q.mid, xj)/(q.S*q.T)-1:+.4f} '
              f'| L1 rel rho {np.mean(abs(W[0]-ex[0])/ex[0]):.4f} | u* {W[1, i]/q.u-1:+.4f} p*left {W[2, i]/q.p-1:+.4f} p*right {W[2, j]/q.p-1:+.4f} | conservation {abs(bal).max():.0e}', flush=True)
