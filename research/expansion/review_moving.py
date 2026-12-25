"""Both gases moving at speed v at t = 0 (M = 6, N = 1600): does telescope.run finish, and does it say so when it does not?
Same with the flux functions of solver.py (0 HLLC, 1 exact, 2 HLL, 3 HLLC with exact speeds) and with the independent scheme."""
import numpy as np, telescope as T, review_scheme as R
g = 1.4; c0 = g**.5; N = 1600
for v in (-.3, -.7, -.8, -.9, -1., -2., -3.):
    a, b = (1., v, 1.), (1e-6, v, 1e-6); S, rs, _, _ = R.front(a, b, g); Te = .25/(S-v); xj = .55; mid = (rs*1e-6)**.5; f = R.riemann_data(a, b, xj, g); out = []
    def err(U, xf):
        with np.errstate(all='ignore'):
            if not np.isfinite(U).all(): return '   NaN  '
            return f'{100*(R.locate(U[0], .5*(xf[1:]+xf[:-1]), mid)-xj-S*Te)/.25:+7.2f}%'
    for L in (0, 12):
        for s in (0, 1, 2, 3): U, xf, I = T.run(f, (0., 1.), N, xj, Te, g, L=L, n0=16, amax=c0, solver=s); out.append(err(U, xf)+(' FAILED p<0' if not I['pmin'] > 0 else ''))
    U, xf, I = R.solve(f, N, xj, Te, g, c0, L=12)
    print(f'v={v:+.1f} uniform: '+' | '.join(out[:4])+'\n        telescope: '+' | '.join(out[4:])+f'\n        independent scheme, telescope: {err(U, xf)}', flush=True)
