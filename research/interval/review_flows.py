"""Referee flows meant to defeat the closure. usage: review_flows.py flow N[,N..] [key=value ..]
Cold flows use p0 = eps with exact entropy known (isentropic) or an exact pressureless density."""
import sys, high as H, jax.numpy as jnp, numpy as np
def summary(name, N, mode, A, dx, g, T, S0, ghost=H.periodic, linear=False, cfl=.5, C=1., when='step'):
    B, W, k, n, up, dn = H.march(A, dx, g, T, cfl, C, mode, ghost, linear, False, when); W = np.asarray(W)
    if not np.isfinite(np.asarray(B)).all(): print(f'{name} N={N:4d} {mode:8s} FAILED after {int(k)} steps', flush=True); return None
    s = W[2]/W[0]**g/S0; m = np.asarray(B[0]); top = np.asarray(B[2]-.5*B[1]**2/B[0])
    print(f'{name} N={N:4d} {mode:8s} S/S0 max {s.max():.3e} min {s.min():.3e} mass-mean {(m*s).sum()/m.sum():.4e} cells off by >1% {np.mean(abs(s-1) > .01):.3f} clip {int(n)/(10*int(k)*N):.1e} steps {int(k)} min top {top.min():.1e}', flush=True); return B, W, s
def boosted(N, mode, V=10., p0=1e-10, frac=.6, g=5/3, **k):
    A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); return summary(f'boosted sine V={V:g} p0={p0:.0e}', N, mode, A, 1/N, g, frac/(2*np.pi), p0, **k)
def bump(x, a, b):                               # C-infinity bump on (a, b), exactly zero outside
    s = (2*x-a-b)/(b-a); return np.where(abs(s) < 1, np.exp(1-1/np.maximum(1-s*s, 1e-300)), 0.)
def patch(N, mode, V=0., p0=1e-10, amp=1., g=5/3, T=.05, **k):
    A = H.averages(lambda x: (1., V+amp*bump(x, .2, .8), p0, p0**(1/(g+1)), g), N); return summary(f'uniform patch + bump V={V:g} p0={p0:.0e}', N, mode, A, 1/N, g, T, p0, **k)
if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[3:]); kw = {k: (v == '1') if k == 'linear' else v if k == 'when' else float(v) for k, v in kw.items()}
    for N in map(int, sys.argv[2].split(',')):
        for mode in ('standard', 'interval'): globals()[sys.argv[1]](N, mode, **kw)
