"""Error in u and size of X against distance from the forming shock, in the gas frame. usage: diag_tail.py V N T [js]"""
import sys, high as H, scheme as S, numpy as np, jax
V, N, T = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); g = 5/3; p0 = 1e-10
if len(sys.argv) > 4: S.wenoz = H.J.weno5; jax.clear_caches()
A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); A, W, *_ = S.solve(A, 1/N, g, T, .5, H.periodic); W = np.asarray(W); y = ((np.arange(N)+.5)/N-V*T) % 1
a = y.copy()
for _ in range(400): a = a-.5*(a+T*np.sin(2*np.pi*a)-y)/(1+2*np.pi*T*np.maximum(np.cos(2*np.pi*a), -.9/(2*np.pi*max(T, .16))))
ue = np.sin(2*np.pi*a); b = [np.asarray(q)[S.NG:-S.NG] for q in S.budget(H.periodic(A, 0.), g)]; X = b[2]-b[4]; o = np.argsort(y); S0 = W[2]/W[0]**g/p0
print(f'V={V:g} N={N} t={T} {"JS" if len(sys.argv) > 4 else "Z"}'); 
for lo in np.arange(0, 1, .1): m = (y >= lo) & (y < lo+.1); print(f'  y {lo:.1f}-{lo+.1:.1f}: max|u err| {abs(W[1]-V-ue)[m].max():.1e}  max X {X[m].max():.1e} min X {X[m].min():.1e} width {b[7][m].max():.1e} S/S0 max {S0[m].max():.1e}')
