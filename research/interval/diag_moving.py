"""When does gas ahead of moving shocks get heated? usage: diag_moving.py V N p0"""
import sys, high as H, scheme as S, numpy as np
V, N, p0 = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); g = 5/3
A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); t = 0.
for T in (.1, .15, .17, .18, .2, .25, .3, .4, .5):
    A, W, k, n, up, dn = S.solve(A, 1/N, g, T-t, .5, H.periodic); t = T; W, B = np.asarray(W), np.asarray(A); y = ((np.arange(N)+.5)/N-V*t) % 1; a = (y < .2) | (y > .8); u = W[1]-V
    b = [np.asarray(q)[S.NG:-S.NG] for q in S.budget(H.periodic(A, 0.), g)]; X = b[2]-b[4]
    print(f't={t:.2f} S/S0 ahead max {(W[2]/W[0]**g)[a].max()/p0:.2e} | osc u {np.ptp(u):.3f} tol {np.ptp(u)**2/N**2:.1e} | ahead: max X {X[a].max():.1e} max K {(b[5]+b[6])[a].max():.1e} max width {b[7][a].max():.1e} ea {b[4][a].max():.1e} | u range [{u.min():.3f},{u.max():.3f}] mean drift {(B[1]).mean()-V*B[0].mean():+.1e} | hottest cell y={y[a][np.argmax((W[2]/W[0]**g)[a])]:.3f}', flush=True)
