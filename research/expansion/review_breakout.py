"""Breakout with the author's wide zone (left = 5.2, tuned at M = 6), on the grid he did not run and at two pressure ratios he did not try.
usage: review_breakout.py M L N[,N..]"""
import sys, numpy as np, breakout as B, review_scheme as R
M, L = float(sys.argv[1]), int(sys.argv[2]); A, _, C, t1, Te, w, S = B.setup(M); g = 1.4; mid = (R.front(A, C, g)[1]*C[0])**.5
def err(U, xf, I): return 100*((R.locate(U[0], .5*(xf[1:]+xf[:-1]), mid)-.5)/(S*(Te-t1))-1)
for N in map(int, sys.argv[3].split(',')):
    a = B.run(M, N, 0, 16); b = B.run(M, N, L, 16, left=5.2); n = 2*round(N*(b[2]['updates']/a[2]['updates'])**.5/2); r = f'N={n} {err(*B.run(M, n, 0, 16)):+.1f}%' if n < 5000 else f'N={n} not run'
    print(f'M={M:g} N={N}: uniform {err(*a):+.2f}% ({a[2]["updates"]:.2e} updates)  telescope {err(*b):+.3f}% ({b[2]["updates"]:.2e}, {b[2]["updates"]/a[2]["updates"]:.1f}x)  uniform at equal work: {r}  conservation {abs(b[2]["balance"]).max():.0e}', flush=True)
