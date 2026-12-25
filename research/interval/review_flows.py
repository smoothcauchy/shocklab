"""Referee flows meant to defeat the closure, on the current high.py. usage: review_flows.py flow N[,N..] [key=value ..] [modes=a+b]
boosted  : the cold sine flow of the notes seen from a moving frame (exact answer S = S0 everywhere)
patch    : exactly uniform velocity next to a C-infinity velocity bump, cold (exact answer S = S0)
collide  : the shock-forming cold sine of dual.py in a moving frame; shocks run into cold compressing gas. Gas ahead of them must keep S0
contact  : top-hat density 1 / ratio, uniform u and p (exact answer: u and p stay constant)
wave     : smooth entropy wave, uniform u and p (exact answer: translation)"""
import sys, dual, high as H, jax.numpy as jnp, numpy as np
def go(A, N, g, T, mode, cfl=.5, linear=False): B, W, k, n, up, dn = H.march(A, 1/N, g, T, cfl, 1., mode, H.periodic, linear); return np.asarray(B), np.asarray(W), int(k), int(n)/(10*int(k)*N)
def tell(name, N, mode, B, W, k, clip, g, p0, sel=None):
    if not np.isfinite(B).all(): print(f'{name} N={N:4d} {mode:9s} FAILED at step {k}', flush=True); return
    s = W[2]/W[0]**g/p0; m = B[0]; q = np.ones(N, bool) if sel is None else sel
    print(f'{name} N={N:4d} {mode:9s} S/S0{"" if sel is None else " ahead of the shocks"} max {s[q].max():.3e} min {s[q].min():.3e} mass-mean {(m*s)[q].sum()/m[q].sum():.4e} cells off by >1% {np.mean(abs(s[q]-1) > .01):.3f} clip share {clip:.1e} steps {k}', flush=True)
def boosted(N, mode, V=10., p0=1e-6, frac=.6, g=5/3, **k):
    A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); tell(f'boosted V={V:g} p0={p0:.0e}', N, mode, *go(A, N, g, frac/(2*np.pi), mode, **k), g, p0)
def bump(x, a, b): s = (2*x-a-b)/(b-a); return np.where(abs(s) < 1, np.exp(1-1/np.maximum(1-s*s, 1e-300)), 0.)
def patch(N, mode, V=1., p0=1e-6, amp=1., g=5/3, T=.05, **k):
    A = H.averages(lambda x: (1., V+amp*bump(x, .2, .8), p0, p0**(1/(g+1)), g), N); tell(f'patch V={V:g} p0={p0:.0e}', N, mode, *go(A, N, g, T, mode, **k), g, p0)
def collide(N, mode, V=10., p0=1e-6, T=.5, g=5/3, **k):
    A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); r = go(A, N, g, T, mode, **k); y = ((np.arange(N)+.5)/N-V*T) % 1
    tell(f'collide V={V:g} p0={p0:.0e}', N, mode, *r, g, p0, (y < .2) | (y > .8))
    if np.isfinite(r[0]).all(): c = abs(y-.5) < .03; print(f'{"":20s} centre rho {r[1][0][c].mean():.4f} p {r[1][2][c].mean():.5f}', flush=True)
def contact(N, mode, ratio=1e-3, V=1., g=1.4, T=.5, **k):
    x = (np.arange(N)+.5)/N; r = np.where(abs(x-.5) < .25, 1., ratio); A = jnp.asarray(np.stack([r, r*V, 1/(g-1)+.5*r*V*V, r*(1/r**g)**(1/(g+1))])); B, W, n, c = go(A, N, g, T, mode, **k)
    print(f'contact 1:{ratio:g} V={V:g} N={N:4d} {mode:9s}', 'FAILED' if not np.isfinite(B).all() else f'max|p-1| {abs(W[2]-1).max():.2e} mean|p-1| {abs(W[2]-1).mean():.2e} max|u-V| {abs(W[1]-V).max():.2e} mean|u-V| {abs(W[1]-V).mean():.2e}', flush=True)
def wave(N, mode, a=.5, V=1., g=1.4, T=1., **k):
    A = H.averages(lambda x: ((r := 1+a*np.sin(2*np.pi*x)), V, 1., (1/r**g)**(1/(g+1)), g), N); B, W, n, c = go(A, N, g, T, mode, **k)
    print(f'entropy wave N={N:4d} {mode:9s} mean|rho error| {abs(B[0]-np.asarray(A[0])).mean():.2e} max|p-1| {abs(W[2]-1).max():.2e}', flush=True)
if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[3:]); modes = kw.pop('modes', 'standard+interval').split('+'); kw = {k: v == '1' if k == 'linear' else float(v) for k, v in kw.items()}
    for N in map(int, sys.argv[2].split(',')):
        for mode in modes: globals()[sys.argv[1]](N, mode, **kw)
