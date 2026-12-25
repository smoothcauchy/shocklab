"""E15. Robustness of the telescoping start on Riemann problems: gamma, M, CFL, first order start. usage: e15_robust.py"""
import numpy as np, time
from common import Problem, P; import telescope as T; from e07_telescope import shock
def one(M, g, N, L, n0, cfl=.9, sol=0):
    q = Problem(M, g); init = lambda xf: P.cons(np.where(.5*(xf[1:]+xf[:-1]) < .5, np.array(q.L)[:, None], np.array(q.R)[:, None]), g)
    U, xf, I = T.run(init, (0., 1.), N, .5, q.T, g, L=L, n0=n0, cfl=cfl, amax=q.c0, solver=sol); return shock(U[0], xf, q.mid, .5)/(q.S*q.T)-1, I, q
for M, g, Ls in ((6, 5/3, (0, 12)), (6, 1.2, (0, 16)), (8, 1.4, (0, 18)), (3, 1.4, (0, 6)), (2, 1.4, (0, 4)), (1, 1.4, (0, 3))):
    for L in Ls:
        r = [one(M, g, N, L, 16) for N in (400, 800, 1600, 3200, 6400)]; print(f'M={M} gamma={g:.3f} N1={r[0][2].N1:.3g} L={L:2d} n0=16: '+' '.join(f'{e:+.4f}' for e, _, _ in r)+f'   conservation {max(abs(I["balance"]).max() for _, I, _ in r):.0e}', flush=True)
for cfl in (.3, .6, .9): print(f'M=6 cfl={cfl}: uniform '+' '.join(f'{one(6, 1.4, N, 0, 16, cfl)[0]:+.4f}' for N in (400, 800, 1600, 3200, 6400))+' | telescope '+' '.join(f'{one(6, 1.4, N, 12, 16, cfl)[0]:+.4f}' for N in (400, 800, 1600, 3200, 6400)), flush=True)
for N in (400, 1600, 6400):
    row = []
    for L, n0 in ((0, 8), (12, 8), (12, 16)):
        t = []
        for _ in range(5): a = time.perf_counter(); e, I, _ = one(6, 1.4, N, L, n0); t.append(time.perf_counter()-a)
        row.append(f'L={L} n0={n0}: {min(t)*1e3:.0f} ms, {I["updates"]:.2e} updates, {I["steps"]} steps')
    print(f'cost at N={N}: '+' | '.join(row))
