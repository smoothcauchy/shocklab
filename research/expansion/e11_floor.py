"""E11. Entropy floor. H = sum(rho s) - (its value at t = 0), s = log(p/rho^gamma), in cells of dense gas (s = 0 there at t = 0).
First-order Godunov satisfies a discrete entropy inequality, so H never decreases; B >= H/gamma because exp(x) >= 1+x.
Prints H after 1, 2, 4.. steps (no CFL ramp), split off from the thin gas, and the floor (c*/u*)(H/gamma)/K on the relative volume error once the
dense gas is at p* (first-order Godunov only; the second-order schemes do not satisfy the inequality).
usage: e11_floor.py M cfl recon solver"""
import sys, numpy as np
from common import Problem; import solver as V
M, cfl, recon, sol = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); q = Problem(M); g = q.g
def H(U):
    r, p = U[0], (g-1)*(U[2]-.5*U[1]**2/U[0]); return (r*np.log(p/r**g)).sum()
print(f'M={M:g} cfl={cfl:g} recon={recon} solver={sol}  thin gas adds {q.R[0]*(np.log(q.p/q.rr**g)-np.log(q.R[2]/q.R[0]**g)):.1e} per cell swept')
prev = -1; row = []; mono = True; U0, x0 = q.initial(1600, tracers=False); h0 = H(U0)
for k in [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 128, 256, 512]:
    U = U0.copy(); out, cnt, W, t = V.march(U, x0, g, 0., np.array([1600*q.T]), q.mid, cfl, recon, sol, 1., k); h = H(U)-h0; mono &= h >= prev-1e-15; prev = h; row.append((k, h))
print('  steps:H  '+'  '.join(f'{k}:{h:.4f}' for k, h in row)+f'   nondecreasing: {mono}')
for N in (1600, 6400, 25600, 102400, 409600) if recon == 0 else (): print(f'  N={N}: floor on the volume error from the first step alone {q.cs/q.u*row[0][1]/g/(N/q.N1):.4f}, from 64 steps {q.cs/q.u*row[11][1]/g/(N/q.N1):.4f}')
# closed form of the first step in the limit of an empty right-hand side: sonic flux at the face
nu = cfl/q.c0; cs = q.c0*2/(g+1); rs = (2/(g+1))**(2/(g-1)); m = nu*rs*cs
print(f'  closed form: mass moved {m:.4f}, its S = {(g-1)*(1/(g-1)+.5-.5*(1+1/g)**2)*cs**2*m**(1-g):.3f} (S = 1 is exact)')
