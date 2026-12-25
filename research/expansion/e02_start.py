"""E2. Remove the start-up: begin from exact cell averages at a time t0 when the fan head has crossed n0 cells.
usage: e02_start.py M N recon solver     Prints the shock error at N against n0 (n0=0 is the ordinary start)."""
import sys, numpy as np
from common import Problem; import solver as V
M, N, recon, sol = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); q = Problem(M); row = []
nmax = q.c0*q.T*N
for n0 in (0, 1, 2, 4, 8, 16, 32, 64, 128, 256):
    if n0 > .5*nmax: break
    t0 = n0/q.c0; U, x0 = q.initial(N, t0, tracers=False)
    out, cnt, W, t = V.march(U, x0, q.g, t0, np.array([N*q.T]), q.mid, .9, recon, sol, .1, 10**9)
    row.append((n0, out[0]/(q.S*N*q.T)-1))
print(f'M={M:g} N={N} K={N/q.N1:.3g} recon={recon} solver={sol} fan at the end {nmax:.0f} cells: '+'  '.join(f'n0={a}:{b:+.4f}' for a, b in row))
