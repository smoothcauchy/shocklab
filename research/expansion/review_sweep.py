"""How much of the headline is luck? The author's telescope.py, M = 6 Riemann problem, over its own free parameters, printed with enough digits
to judge "falls on every refinement". Errors in percent at N = 400, 800, 1600, 3200, 6400."""
import numpy as np, telescope as T, review_scheme as R
g = 1.4; Ns = (400, 800, 1600, 3200, 6400)
def one(M, N, L, n0, cfl=.9, sol=0, off=0., move=0.):
    A, B = (1., move, 1.), (10.**-M, move, 10.**-M); S, rs, _, _ = R.front(A, B, g); d = .25/(S-move); xj = .5+off/N
    U, xf, I = T.run(R.riemann_data(A, B, xj, g), (0., 1.), N, xj, d, g, L=L, n0=n0, cfl=cfl, amax=g**.5, solver=sol); x = .5*(xf[1:]+xf[:-1])
    return 100*((R.locate(U[0], x, (rs*B[0])**.5)-xj)/(S*d)-1), I
def row(name, **k):
    e = [one(N=N, **k) for N in Ns]; v = np.array([a for a, _ in e]); fall = (np.diff(abs(v)) < 0).all()
    print(f'{name:38s}'+' '.join(f'{a:+9.4f}' for a in v)+f'  falls every time: {fall}   updates '+' '.join(f'{I["updates"]:.2e}' for _, I in e), flush=True)
if __name__ == '__main__':
    row('uniform HLLC', M=6, L=0, n0=16); row('uniform exact flux', M=6, L=0, n0=16, sol=1)
    for n0 in (8, 12, 14, 16, 18, 20, 24, 32): row(f'telescope L=12 n0={n0}', M=6, L=12, n0=n0)
    for L in (10, 11, 13, 14): row(f'telescope L={L} n0=16', M=6, L=L, n0=16)
    for c in (.3, .5, .7, .8, .95): row(f'telescope L=12 n0=16 cfl={c}', M=6, L=12, n0=16, cfl=c)
    row('telescope L=12 n0=16 exact flux', M=6, L=12, n0=16, sol=1)
    for o in (.1, .3, .5, .7, .9): row(f'telescope L=12 n0=16 jump at {o} of a cell', M=6, L=12, n0=16, off=o)
