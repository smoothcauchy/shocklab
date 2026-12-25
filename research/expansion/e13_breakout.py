"""E13. usage: e13_breakout.py M solver n0 L N[,N..]"""
import sys, numpy as np
import breakout as B; from common import P; from e07_telescope import shock
M, sol, n0, L = float(sys.argv[1]), *map(int, sys.argv[2:5]); g = 1.4; A, _, C, t1, Te, w, S = B.setup(M); print(f'M={M:g}: shocked gas {A}, breakout at {t1:.4f}, p* {w[0]:.3e} u* {w[1]:.3f} front speed {S:.3f}')
for N in map(int, sys.argv[5].split(',')):
    U, xf, I = B.run(M, N, L, n0, sol); mid = np.sqrt(w[2]['R'][3]*C[0]); x = .5*(xf[1:]+xf[:-1]); W = P.prim(U, g); ex = P.sample(A, C, g, (x-.5)/(Te-t1))
    print(f'  N={N:6d} L={L:2d} n0={n0} steps {I["steps"]:6d} updates {I["updates"]:.2e} | shock {shock(U[0], xf, mid, .5)/(S*(Te-t1))-1:+.4f} | L1 log p {np.mean(abs(np.log(W[2]/ex[2]))):.4f} L1 u {np.mean(abs(W[1]-ex[1])):.4f} | conservation {abs(I["balance"]).max():.0e}', flush=True)
