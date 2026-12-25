"""E16. The 1e4:1 test of Li & Wang (arXiv 1702.02515, section 6): how much does its grid resolve? (1e4,0,1e4 | 1,0,1), jump at 0.3.
usage: e16_literature_case.py t_end     (domain [0,1], gamma 1.4, CFL 0.9; prints K and our errors on their grids)"""
import sys, numpy as np
from common import P; import telescope as T; from e07_telescope import shock
L_, R_, g, x0, te = (1e4, 0., 1e4), (1., 0., 1.), 1.4, .3, float(sys.argv[1]); p, u, w = P.waves(L_, R_, g); S = w['R'][1]; mid = np.sqrt(w['R'][3]*R_[0]); c0 = g**.5
print(f'exact shock at {x0+S*te:.4f}, left star state {(u-w["L"][2])*te:.4f} wide')
for N in (100, 200, 300, 1000, 10000):
    K = N*te*c0*(p/L_[2])**(6/7); row = []
    for L, n0 in ((0, 8), (8, 8), (8, 16)):
        init = lambda xf: P.cons(np.where(.5*(xf[1:]+xf[:-1]) < x0, np.array(L_)[:, None], np.array(R_)[:, None]), g)
        U, xf, I = T.run(init, (0., 1.), N, x0, te, g, L=L, n0=n0, amax=c0); row.append(f'L={L} n0={n0} {shock(U[0], xf, mid, x0)/(S*te)-1:+.4f}')
    print(f'  N={N:6d} K={K:7.3f}  '+'  '.join(row))
