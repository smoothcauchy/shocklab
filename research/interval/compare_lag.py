"""Interval scheme against the independent Lagrangian reference on the cold collision. usage: compare_lag.py p0 mode N[,N..]"""
import sys, numpy as np, dual as D, lagref as L
if sys.argv[2] == 'v2': import high as H, scheme as S; H.march = S.march
p0 = float(sys.argv[1]); g = 5/3; Ns = [int(v) for v in sys.argv[3].split(',')]; ref = {}
f = L.cell_means(4000, p0, 3200)
def shock(r, x):  # outermost place where density crosses 3 (between the pre-shock and post-shock values), averaged over both sides
    i = np.where(r > 4)[0]; return .5*(x[i[-1]]-x[i[0]])+.5*(x[1]-x[0])
xf = (np.arange(3200)+.5)/3200; print(f'p0={p0:.0e} Lagrangian: shock half-width {shock(f[0], xf):.4f}; density at distance 0, .01, .02, .04, .06 from the centre:', [round(float(f[0][1600+int(d*3200)]), 3) for d in (0, .01, .02, .04, .06)])
for N in Ns:
    r, p, _ = L.cell_means(4000, p0, N); W, B = D.collide(N, p0, sys.argv[2]); x = (np.arange(N)+.5)/N; d = abs(x-.5); c = d < .03; s = W[2]/W[0]**g
    print(f'{sys.argv[2]} N={N:4d} L1(rho) all {np.mean(abs(W[0]-r)):.3e} outside centre {np.sum(abs(W[0]-r)[~c])/N:.3e} | L1(p) {np.mean(abs(W[2]-p)):.3e} | shock half-width {shock(W[0], x):.4f} | density at 0, .02, .04, .06:', [round(float(W[0][int(N*(.5+q))]), 3) for q in (0, .02, .04, .06)], '| p', [round(float(W[2][int(N*(.5+q))]), 4) for q in (0, .02, .04, .06)], flush=True)
