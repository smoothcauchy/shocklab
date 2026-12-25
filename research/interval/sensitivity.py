"""Conservation of the final scheme, and sensitivity to its two constants. usage: sensitivity.py cons | sens C1 C2"""
import sys, high as H, scheme as S, numpy as np, jax
g = 5/3; sine = lambda N, V, p0: H.averages(lambda x: (1., V+np.sin(2*np.pi*x), p0, p0**(1/(g+1)), g), N)
if sys.argv[1] == 'cons':
    for V, p0, T in ((0., 1e-10, .5), (10., 1e-6, .5), (0., 1e-2, .5)):
        A = sine(200, V, p0); B, *_ = S.solve(A, 1/200, g, T, .5, H.periodic); A, B = np.asarray(A), np.asarray(B); print(f'V={V:g} p0={p0:.0e} N=200, shocks formed: relative drift of mass, momentum, energy', ['%.0e' % (abs(B[i].mean()-A[i].mean())/max(abs(A[i]).mean(), 1e-300)) for i in range(3)], flush=True)
else:
    S.C1, S.C2 = float(sys.argv[2]), float(sys.argv[3]); H.march = S.march; import shocks as Q; o = []
    A = sine(100, 10., 1e-10); B, W, *_ = S.solve(A, .01, g, .6/(2*np.pi), .5, H.periodic); W = np.asarray(W); o.append('boosted S-1 %.0e' % (np.max(W[2]/W[0]**g)/1e-10-1))
    A = sine(200, 10., 1e-6); B, W, *_ = S.solve(A, .005, g, .5, .5, H.periodic); W = np.asarray(W); y = ((np.arange(200)+.5)/200-5) % 1; a = (y < .2) | (y > .8); o.append('moving shocks S ahead %.3g' % ((W[2]/W[0]**g)[a].max()/1e-6))
    for n in ('sod', 'collision', 'strong'): r = Q.tube(n, 200, 'interval', 'stage'); o.append(f'{n} E1 {r[0]:.2e} TV {r[4]:.2f}')
    r = Q.noh(200, 'interval', 'stage'); print(f'C1={S.C1:g} C2={S.C2:g}:', ' | '.join(o), '| Noh L1 %.2e wall %.2f' % r[:2], flush=True)
