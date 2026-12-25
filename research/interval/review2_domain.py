"""Attack 1: the same flow in a longer box. u = V + sin(2 pi x), uniform cold gas, n cells per wave, k identical waves in the box.
By periodicity the exact and the discrete solution of any local scheme do not depend on k. usage: review2_domain.py V p0 n1[,n2..] k1[,k2..] [T/caustic] [modes]"""
import sys, review2_lib as L, numpy as np
V, p0 = float(sys.argv[1]), float(sys.argv[2]); g = 5/3; frac = float(sys.argv[5]) if len(sys.argv) > 5 else .6
for n in map(int, sys.argv[3].split(',')):
    for k in map(int, sys.argv[4].split(',')):
        for mode in (sys.argv[6].split('+') if len(sys.argv) > 6 else ['new']):
            N = n*k; A = L.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, g), N, (0, k)); T = frac/(2*np.pi); B, st, ex, t = L.solve(A, 1/n, g, T, .5, L.periodic, mode); B = np.asarray(B); p = L.pressure(B, g, mode); s = p/B[0]**g/p0; y = ((np.arange(N)+.5)/n-V*T) % 1; a = (y < .2) | (y > .8) if frac > 1 else y > -1
            print(f'V={V:g} p0={p0:.0e} t={frac:g} caustic, {n} cells per wave, {k:3d} waves in the box, {mode:5s}: S/S0{" ahead" if frac > 1 else ""} max {s[a].max():.4g} mean {s[a].mean():.4g} min {s[a].min():.4g}, cells off by >1% {np.mean(abs(s[a]-1) > .01):.3f}, steps {int(st)}', flush=True)
