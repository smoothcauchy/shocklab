"""Is the frame dependence a base-scheme accuracy problem? Cold sine flow plus a constant velocity V. Exact answer: S = S0.
Varies reconstruction (weno5 / linear 5th order) and CFL. usage: boost.py V p0 N[,N..]"""
import sys, high as H, numpy as np
V, p0 = float(sys.argv[1]), float(sys.argv[2]); g = 5/3
for N in map(int, sys.argv[3].split(',')):
    A = H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N); o = []
    for lin in (False, True):
        for cfl in (.5, 2., .125):
            B, W, k, n, up, dn = H.march(A, 1/N, g, .6/(2*np.pi), cfl, 1., 'interval', H.periodic, lin); W = np.asarray(W); s = W[2]/W[0]**g/p0; o.append(f'{"lin" if lin else "weno"} cfl {cfl}: {s.max()-1:.1e}')
    print(f'V={V:g} p0={p0:.0e} N={N} max S/S0-1 |', ' | '.join(o), flush=True)
