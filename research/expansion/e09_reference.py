"""E9. Reference solutions for the problems of problems.py. usage: e09_reference.py name M level(0..3)   Writes results/ref_<name>_M<M>_<level>.npz"""
import sys, time, numpy as np
import lagrange as Lg, problems as Q
name, M, l = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); left, right, d, T = Q.make(name, M); t = time.time()
R = Lg.reference(left, right, (0., 1.), .5, T, 1.4, d, 4e-8/4**l*10**(6-M), 2e-4/2**l, 1+.04/2**l, 1/500/2**l); xc = .5*(R['x'][1:]+R['x'][:-1]); lev = 5*10.**-M
s = Lg.p_front(xc, R['p'], lev); np.savez_compressed(f'results/ref_{name}_M{M}_{l}.npz', shock=s, **R)
print(f'{name} M={M} level {l}: zones {len(xc)} steps {R["steps"]} {time.time()-t:.0f}s  shock {s:.6f} contact {R["contact"]:.6f}', flush=True)
