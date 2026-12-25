"""E5. Budget of the late shock displacement on a uniform grid. With phi = p^(1/gamma), a cell of volume 1 holds phi/p*^(1/gamma) of
gas-volume-at-p*. Relative to the exact solution the shock is displaced by S/u* times the sum of three volume excesses (in cells):
  dense   excess entropy of gas containing left gas, star region and contact      (phi - phi of the same mass at exact entropy)/phi*
  thin    excess entropy of the shocked thin gas (the shock was too fast early on)
  pulse   pressure deficit left behind the fan tail
usage: e05_budget.py M N recon solver"""
import sys, numpy as np
from common import Problem; import solver as V
M, N, recon, sol = float(sys.argv[1]), *map(int, sys.argv[2:5]); q = Problem(M); g = q.g; U, x0 = q.initial(N); T = N*q.T
o, c, W, t = V.march(U, x0, g, 0., np.array([T]), q.mid, .9, recon, sol, .1, 10**9); a = W[0] > 0; r = U[0]; Y = U[3]/r; x = np.arange(U.shape[1])+.5-x0
phi = np.where(a, np.abs(W[2]), (g-1)*(U[2]-.5*U[1]**2/r))**(1/g); sR = q.p**(1/g)/q.rr; ex = (phi-r*Y-r*(1-Y)*sR)/q.rl; end = o[0]-.35*(q.S-q.u)*T
A = x < (q.tail-.35*q.cs)*T; D = ~A & (Y > 1e-6); C = ~A & ~D & (x < end); pe = q.exact(np.clip(x/T, -q.c0*2, .999*q.u))[2]
k = q.S/q.u; dense, thin, pulse = k*ex[D].sum(), k*ex[C].sum(), k*((pe**(1/g)-phi)/q.rl)[D].sum(); d = o[0]-q.S*T
print(f'M={M:g} N={N} K={N/q.N1:.2f}: shock displaced {d:.1f} cells; dense {dense:.1f} + thin {thin:.1f} + pulse {pulse:.1f} = {dense+thin+pulse:.1f}   (frozen dense excess {dense/k*q.rl:.4f} cells of initial gas)', flush=True)
