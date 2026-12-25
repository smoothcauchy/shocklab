"""Which bank size works? bounds: bd = rho|dl dr|/2, or a multiple of the minmod-linear value rho du^2/24."""
import sys, adiabat as A, proto as I, numpy as np
B = ('std', 'bd', '12', '4', '2', '1.2')
f = lambda fn, b: fn('standard' if b == 'std' else 'interval', b if b != 'std' else 'bd')
if sys.argv[1] == 'a':
    for p0, N in ((1e-4, 100), (1e-6, 100), (1e-6, 400), (1e-10, 100)): print(f'collapse p0={p0:.0e} N={N} S/S0:', ' '.join(f'{b}:{f(lambda m, k: A.collapse(N, p0, m, k), b)[0]:.6g}' for b in B), flush=True)
    for N in (100, 400): print(f'pulse M=100 N={N} max|S-1|:', ' '.join(f'{b}:{f(lambda m, k: A.pulse(N, 100, m, bounds=k), b)[0]:.1e}' for b in B), flush=True)
elif sys.argv[1] == 'b':
    for N in (100, 200, 400): print(f'Noh N={N} L1/wall:', ' '.join('%s:%.2e/%.3f' % ((b,)+tuple(np.array(f(lambda m, k: A.noh(N, m, bounds=k), b))[[0, 3]])) for b in B), flush=True)
else:
    C = {'sod': ((1., 0., 1.), (.125, 0., .1), 1.4, .2, .5, (0, 1)), 'collision': ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 1.4, .035, .4, (0, 1)), 'strong': ((1., 0., 1000.), (1., 0., .01), 1.4, .012, .5, (0, 1)), 'leblanc': ((1., 0., 2/30), (1e-3, 0., 2/3e10), 5/3, 6., 3., (0, 9))}
    for m in (4, 6): L, R = (1., 0., 1.), (10.**-m, 0., 10.**-m); C[f'1e{m}'] = (L, R, 1.4, .25/I.P.waves(L, R, 1.4)[2]['R'][1], .5, (0, 1))
    for n in sys.argv[2].split(','):
        for N in map(int, sys.argv[3].split(',')):
            L, R, g, T, x0, dom = C[n]; o = {b: f(lambda m, k: I.riemann(n, L, R, g, T, x0, dom, N, m, bounds=k), b) for b in B}; print(f'{n} N={N} E_GR:', ' '.join(f'{b}:{v[1]:.2e}' for b, v in o.items()), '| x_shock:', ' '.join(f'{b}:{v[3]:+.1e}' for b, v in o.items()), flush=True)
