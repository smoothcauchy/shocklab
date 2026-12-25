"""Headline numbers with the independent scheme of review_scheme.py. usage: review_repro.py M n0 L N[,N..] [first]"""
import sys, numpy as np, time
import review_scheme as R
M, n0, L = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); g = 1.4; A, B = (1., 0., 1.), (10.**-M, 0., 10.**-M); S, rs, p, u = R.front(A, B, g); T = .25/S; first = len(sys.argv) > 5
print(f'M={M:g} exact: p*={p:.5e} u*={u:.5f} shock speed={S:.5f} N1={1/(g**.5*T*p**((g+1)/(2*g))):.4g}')
for N in map(int, sys.argv[4].split(',')):
    t = time.time(); U, xf, I = R.solve(R.riemann_data(A, B, .5, g), N, .5, T, g, g**.5, L=L, n0=n0, first=first); x = .5*(xf[1:]+xf[:-1])
    print(f'  N={N:6d} L={L:2d} n0={n0:2d} start cells {I["cells"]:5d} steps {I["steps"]:6d} updates {I["updates"]:.2e} {time.time()-t:5.1f}s | shock error {100*((R.locate(U[0], x, (rs*B[0])**.5)-.5)/.25-1):+8.3f}% | conservation {abs(I["balance"]).max():.0e}', flush=True)
