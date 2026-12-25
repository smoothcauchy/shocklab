"""E18. Fixed rule on problems not used while developing: n0 = 16, L from K 2^L >= 40 (telescope.levels), HLLC, CFL 0.9. Run once."""
import numpy as np
from common import P; import telescope as T; from e07_telescope import shock
for name, L_, R_, g in (('p 1e5, rho 1e5', (1., 0., 1.), (1e-5, 0., 1e-5), 1.4), ('p 1e7, rho 1e7', (1., 0., 1.), (1e-7, 0., 1e-7), 1.4), ('p 1e7, rho 1e3', (1., 0., 1.), (1e-3, 0., 1e-7), 1.4),
                        ('p 1e3, rho 1e6', (1., 0., 1.), (1e-6, 0., 1e-3), 1.4), ('LeBlanc', (1., 0., 2/3*.1), (1e-3, 0., 2/3*1e-10), 5/3), ('p 1e6, moving +1', (1., 1., 1.), (1e-6, 1., 1e-6), 1.4), ('p 1e6 gamma 1.3', (1., 0., 1.), (1e-6, 0., 1e-6), 1.3)):
    p, u, w = P.waves(L_, R_, g); S = w['R'][1]; te = .25/S; mid = np.sqrt(w['R'][3]*R_[0]); c = np.sqrt(g*L_[2]/L_[0]); o = {0: [], 1: []}; Ls = []; cons = 0
    for N in (400, 800, 1600, 3200, 6400):
        for k in (0, 1):
            L = T.levels(L_, R_, g, c*te*N, 40.) if k else 0; init = lambda xf: P.cons(np.where(.5*(xf[1:]+xf[:-1]) < .5, np.array(L_)[:, None], np.array(R_)[:, None]), g)
            U, xf, I = T.run(init, (0., 1.), N, .5, te, g, L=L, n0=16, amax=c); o[k].append(shock(U[0], xf, mid, .5)/(S*te)-1); cons = max(cons, abs(I['balance']).max())
        Ls.append(L)
    print(f'{name:18s} uniform '+' '.join(f'{e:+.4f}' for e in o[0])+f' | telescope L={Ls} '+' '.join(f'{e:+.4f}' for e in o[1])+f' | conservation {cons:.0e}', flush=True)
