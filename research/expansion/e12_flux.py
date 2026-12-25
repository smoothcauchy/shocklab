"""E12. What is wrong with HLLC at the jump? (a) fluxes of the first step, (b) exact-pressure wave speeds, (c) exact flux for the
first k steps only, then HLLC. usage: e12_flux.py M"""
import sys, numpy as np
from common import Problem; import solver as V
M = float(sys.argv[1]); q = Problem(M); g = q.g
for k, n in ((1, 'exact Godunov'), (0, 'HLLC'), (3, 'HLLC, exact speeds'), (2, 'HLL')):
    a, b, c, s = V.riemann(*q.L, *q.R, g, k); e = c/a-.5*(b/a)**2
    print(f'M={M:g} {n:20s} mass flux {a:.4f} momentum flux {b:.4f} energy flux {c:.4f} contact speed {s:.3f}  velocity {b/a:.3f} and internal energy {e:.3f} of the first gas across')
Ns = 100*2**np.arange(8)
for k in (0, 1, 2, 3, 5, 10, 20, 50, 200, 10**9):
    U, x0 = q.initial(Ns[-1], tracers=False); r = []; t = 0.; fac = .1; done = 0
    for N in Ns:
        if done < k: o, c, W, t2 = V.march(U, x0, g, t, np.array([N*q.T]), q.mid, .9, 1, 1, fac, k-done); fac = min(1., fac*1.05**(c[0] if c[0] else k-done)); done += c[0] if c[0] else k-done; t = N*q.T if c[0] else t2
        if t < N*q.T*(1-1e-12): o, c, W, t = V.march(U, x0, g, t, np.array([N*q.T]), q.mid, .9, 1, 0, fac, 10**9); fac = min(1., fac*1.05**c[0]); done = 10**9
        r.append(o[0]/(q.S*N*q.T)-1)
    print(f'  exact flux for {k:10d} steps, then HLLC: '+' '.join(f'{n}:{e:+.4f}' for n, e in zip(Ns, r)), flush=True)
U, x0 = q.initial(Ns[-1], tracers=False); o, c, W, t = V.march(U, x0, g, 0., Ns*q.T, q.mid, .9, 1, 3, .1, 10**9); print('  HLLC with exact speeds throughout:       '+' '.join(f'{n}:{e:+.4f}' for n, e in zip(Ns, o/(q.S*Ns*q.T)-1)))
