"""E14. What sets the plateau in the breakout error? usage: e14_breakout_params.py M N L n0 left   (left: approach zone in units of 2 n0 cells per level)"""
import sys, numpy as np
import breakout as B; from e07_telescope import shock
M, N, L, n0, left = float(sys.argv[1]), *map(int, sys.argv[2:5]), float(sys.argv[5]); A, _, C, t1, Te, w, S = B.setup(M); mid = np.sqrt(w[2]['R'][3]*C[0])
U, xf, I = B.run(M, N, L, n0, 0, left=left); print(f'M={M:g} N={N} L={L} n0={n0} left={left:g}: updates {I["updates"]:.2e} arrival {I["arrived"]/t1-1:+.1e} shock {shock(U[0], xf, mid, .5)/(S*(Te-t1))-1:+.4f}', flush=True)
