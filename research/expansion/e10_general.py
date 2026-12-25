"""E10. Telescoping start on problems without Riemann structure, against the Lagrangian reference (shock position extrapolated from
its two finest levels). usage: e10_general.py name M solver n0 L|auto N[,N..]"""
import sys, glob, numpy as np
import telescope as T, problems as Q, lagrange as Lg
from common import P
name, M, sol, n0 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); left, right, d, Te = Q.make(name, M); jl, jr, _, _ = Q.jump(name, M); g = 1.4; a = np.sqrt(g*jl[2]/jl[0])
refs = [np.load(f) for f in sorted(glob.glob(f'results/ref_{name}_M{M}_?.npz'))]; s = [float(R['shock']) for R in refs]; xs = 2*s[-1]-s[-2]; R = refs[-1]; rx = .5*(R['x'][1:]+R['x'][:-1])
print(f'{name} M={M} solver={sol} n0={n0}: reference shock levels {" ".join(f"{v:.5f}" for v in s)} -> {xs:.5f}')
def init(xf):
    j = np.searchsorted(xf, .5-1e-12); U = np.concatenate([Lg.averages(left, xf[:j+1], d)(g), Lg.averages(right, xf[j:], d)(g)], 1); return U
for N in map(int, sys.argv[6].split(',')):
    L = T.levels(jl, jr, g, a*Te*N) if sys.argv[5] == 'auto' else int(sys.argv[5])
    U, xf, I = T.run(init, (0., 1.), N, .5, Te, g, d=d, L=L, n0=n0, solver=sol, amax=a, reflect=d > 0); W = P.prim(U, g); x = .5*(xf[1:]+xf[:-1]); xi = Lg.p_front(x, W[2], 5*10.**-M)
    ip = np.interp(x, rx, np.log(R['p'])); iu = np.interp(x, rx, R['u']); bal = I['balance'][[0, 2] if d else [0, 1, 2]]          # no momentum balance in curved geometry
    print(f'  N={N:6d} L={L:2d} steps {I["steps"]:6d} updates {I["updates"]:.2e} | shock {xi:.5f} error/distance {(xi-xs)/(xs-.5):+.4f} | L1 log p {np.mean(abs(np.log(W[2])-ip)):.4f} L1 u {np.mean(abs(W[1]-iu)):.4f} | conservation {abs(bal).max():.0e}', flush=True)
