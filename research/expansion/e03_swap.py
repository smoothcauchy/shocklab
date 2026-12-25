"""E3. Which ingredient of the start-up error matters? Run the ordinary start until the fan head has crossed n0 cells, then
build a hybrid state taking each of (rho, u, S) either from the numerical (n) or from the exact (x) solution, and continue.
usage: e03_swap.py M N n0 recon solver     err0 = shock error at the swap, err = at the final time."""
import sys, itertools, numpy as np
from common import Problem; import solver as V; import core_np as P
M, N, n0, recon, sol = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); q = Problem(M); g = q.g
t0 = n0/q.c0; U, x0 = q.initial(N, 0., pad=1.6, tracers=False); out, cnt, Wn, t = V.march(U, x0, g, 0., np.array([t0]), q.mid, .9, recon, sol, .1, 10**9)
Wx = P.prim(q.initial(N, t0, pad=1.6, tracers=False)[0], g); s = lambda W: W[2]/W[0]**g; n = Wn.shape[1]
Wn[:, :3] = np.array(q.L)[:, None]; Wn[:, -3:] = np.array(q.R)[:, None]
Wn = np.where(Wn[0] > 0, Wn[:3], 1.); dead = (U[1] == 0); Wn = np.where(dead, P.prim(U[:3], g), Wn)
print(f'M={M:g} N={N} recon={recon} solver={sol} swap at n0={n0:g} cells, {cnt[0]} steps, shock error there {out[0]/(q.S*t0)-1:+.3f}')
for k in itertools.product('xn', repeat=3):
    pick = lambda c, a, b: a if c == 'x' else b
    r, u, S = pick(k[0], Wx[0], Wn[0]), pick(k[1], Wx[1], Wn[1]), pick(k[2], s(Wx), s(Wn)); UU = P.cons(np.array([r, u, S*r**g]), g); D = UU.sum(1)-U[:3].sum(1)
    o, c, W, t = V.march(UU, x0, g, t0, np.array([N*q.T]), q.mid, .9, recon, sol, .1, 10**9)
    print(f'  rho:{k[0]} u:{k[1]} S:{k[2]}  err={o[0]/(q.S*N*q.T)-1:+.4f}   defect in mass, momentum, energy (cells) {D[0]:+.3f} {D[1]:+.3f} {D[2]:+.3f}', flush=True)
