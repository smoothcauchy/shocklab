"""E1. Shock-position error against N for several M from one long run each. usage: e01_scaling.py M Nmax recon solver"""
import sys, time, numpy as np
from common import Problem; import solver as V
M, Nmax, recon, sol = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); q = Problem(M)
Ns = []; n = 100
while n <= Nmax: Ns.append(n); n *= 2
U, x0 = q.initial(Nmax, tracers=False); tt = time.time(); s0 = U.sum(1)
out, cnt, W, t = V.march(U, x0, q.g, 0., np.array(Ns)*q.T, q.mid, .9, recon, sol, .1, 10**9)
bal = U.sum(1)-s0-np.array([0, t*(q.L[2]-q.R[2]), 0]); err = out/(q.S*np.array(Ns)*q.T)-1
print(f'M={M:g} recon={recon} solver={sol} N1={q.N1:.0f}  conservation {np.abs(bal/s0[[0, 0, 2]]).max():.1e}  {time.time()-tt:.0f}s')
for n, e, c in zip(Ns, err, cnt): print(f'  N={n:7d} K=N/N1={n/q.N1:9.2e} steps={c:6d} err={e:+.4f}')
