"""E17. Prediction test: uniform grid, M=6, up to N=204800, in checkpointed segments. usage: e17_predict.py seconds   (repeat until done)"""
import sys, os, time, numpy as np
from common import Problem; import solver as V
q = Problem(6); Ns = np.array([51200, 102400, 204800]); ck = 'results/e17_state.npz'; t0 = time.time()
if os.path.exists(ck):
    with np.load(ck) as z: U, x0, t, fac, done = z['U'].copy(), int(z['x0']), float(z['t']), float(z['fac']), list(z['done'])
else: U, x0 = q.initial(Ns[-1], tracers=False, pad=1.08); t = 0.; fac = .1; done = []
while len(done) < len(Ns) and time.time()-t0 < float(sys.argv[1]):
    N = Ns[len(done)]; o, c, W, t = V.march(U, x0, q.g, t, np.array([N*q.T]), q.mid, .9, 1, 0, fac, 1000); fac = 1.
    if np.isfinite(o[0]): done.append(o[0]/(q.S*N*q.T)-1); print(f'M=6 uniform N={N} K={N/q.N1:.3f} err {done[-1]:+.5f} err*K {done[-1]*N/q.N1:+.5f}', flush=True)
if len(done) < len(Ns): np.savez(ck, U=U, x0=x0, t=t, fac=fac, done=done); print(f'reached N_eff = {t/q.T:.0f}')
elif os.path.exists(ck): os.remove(ck)
