"""Attack 1 and 5: many weak shocks inside a strong cold flow. u = sin(2 pi x) + a sin(2 pi k x), p0 = 1e-10. The ripples form k shocks of strength ~a that heat
the gas a little before the two main shocks arrive. Reference: the Lagrangian code of lagref.py with this initial velocity. Compared in the gas the main shocks
have not reached (x < .2 or x > .8). usage: review2_train.py a k T N[,N..] modes"""
import sys, os, review2_lib as L, numpy as np
a, k, T = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); modes = sys.argv[5].split('+'); g = 5/3; p0 = 1e-10; R = {}
exec(compile(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lagref.py')).read().split("if __name__")[0].replace('cache=True', '').replace('u = np.sin(2*np.pi*x)', f'u = np.sin(2*np.pi*x)+{a}*np.sin(2*np.pi*{k}*x)').replace('p0*1.5+.25', '0'), 'lag', 'exec'), R)
fine = R['cell_means'](8000, p0, 100, T=T); half = R['cell_means'](4000, p0, 100, T=T); sel = lambda N: (lambda x: (x < .2) | (x > .8))((np.arange(N)+.5)/N)
print(f'a={a} k={k} T={T}: Lagrangian heat in the quiet gas {fine[1][sel(100)].mean()*1.5:.4e} (half the cells {half[1][sel(100)].mean()*1.5:.4e}); kinetic energy per mass of the main flow .25, of the ripples {a*a/4:.1e}')
for N in map(int, sys.argv[4].split(',')):
    r, p, _ = R['cell_means'](8000, p0, N, T=T); q = sel(N)
    for m in modes:
        A = L.averages(lambda x: (1., np.sin(2*np.pi*x)+a*np.sin(2*np.pi*k*x), p0, g), N); B, st, ex, _ = L.solve(A, 1/N, g, T, .5, L.periodic, m); B = np.asarray(B); z = L.pressure(B, g, m); u = B[1]/B[0]
        print(f'  N={N:4d} ({N/k:.0f} cells per ripple) {m:5s} quiet gas: heat/reference {z[q].mean()/p[q].mean():.3f} L1(p)/mean {np.mean(abs(z-p)[q])/p[q].mean():.3f} L1(rho) {np.mean(abs(B[0]-r)[q]):.3e} | everywhere L1(p)/mean {np.mean(abs(z-p))/p.mean():.3e} | tolerance per mass now {np.ptp(u)**2/N**2:.1e}', flush=True)
