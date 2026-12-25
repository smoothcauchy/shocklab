"""E6. Isentropic dense gas on a uniform grid (see `step` for the modes). usage: e06_entropy.py M recon solver ent [delta] [Nmax]"""
import sys, numpy as np
from common import Problem; import solver as V
M, recon, sol, ent = float(sys.argv[1]), *map(int, sys.argv[2:5]); delta = float(sys.argv[5]) if len(sys.argv) > 5 else .1; Nmax = int(sys.argv[6]) if len(sys.argv) > 6 else 12800
q = Problem(M); Ns = 100*2**np.arange(int(np.log2(Nmax/100))+1); U, x0 = q.initial(Nmax); s0 = U.sum(1)
out, cnt, W, t = V.march(U, x0, q.g, 0., Ns*q.T, q.mid, .9, recon, sol, .1, 10**9, ent, delta)
bal = (U.sum(1)-s0)[:3]-np.array([0, t*(q.L[2]-q.R[2]), 0]); r = np.where(W[0] > 0, W[0], U[0]); Qm = (U[2]-.5*U[1]**2/U[0]-np.where(W[0] > 0, W[2], U[2]*(q.g-1))/(q.g-1))
print(f'M={M:g} recon={recon} solver={sol} ent={ent} delta={delta:g} conservation {np.abs(bal/s0[[0, 0, 2]]).max():.0e} stored Q {Qm.sum():+.3f} cells | '+' '.join(f'{n}:{e:+.4f}' for n, e in zip(Ns, out/(q.S*Ns*q.T)-1)))
