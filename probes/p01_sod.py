"""P1. Do the Greenough & Rider (2004) Sod errors reproduce, and how much does the choice of error metric matter?"""
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
L, R, g, T = (1., 0., 1.), (.125, 0., .1), 1.4, .2
print('exact p*, u* =', *np.round(P.star(L, R, g), 6), '(literature 0.303130 0.927453)')
xf = np.linspace(0, 1, 101); I = (P.cell_avg(L, R, g, xf, .5, T)*np.diff(xf)).sum(1)
print('conservation defect of exact cell averages: %.1e' % np.max(abs(I-np.array([.5625, .9*T, 1.375]))))
pub = {'plm': (8.22e-3, 4.48e-3, 2.62e-3), 'weno': (1.58e-2, 8.24e-3, 4.47e-3)}; steps = {'plm': (72, 127, 238), 'weno': (95, 173, 329)}; res = {}
for k in ('plm', 'weno', 'weno_global'):
    for i, N in enumerate((100, 200, 400, 800)):
        xf = np.linspace(0, 1, N+1); x = .5*(xf[1:]+xf[:-1]); U = jnp.asarray(P.cons(np.where(x < .5, np.array(L)[:, None], np.array(R)[:, None]), g))
        V, n, _ = J.march(U, 1/N, g, T, .9 if k == 'plm' else .6, jnp.array([2., 1.]), kind=k); r = np.asarray(V[0]); pt = P.sample(L, R, g, (x-.5)/T)[0]; av = P.cell_avg(L, R, g, xf, .5, T)[0]
        res[k, N] = (np.mean(abs(r-pt)/pt), np.sum(abs(r-av))/np.sum(av)); b = pub[k.split('_')[0]]
        print(f'{k:12s} N={N:3d} GR04 metric {res[k, N][0]:.3e}', f'published {b[i]:.2e} ratio {res[k, N][0]/b[i]:.2f} steps {int(n)}/{steps[k.split("_")[0]][i]}' if i < 3 else '', f'| cell-average L1 {res[k, N][1]:.3e}')
print('WENO5/PLM error ratio  N: GR04 metric (published) | cell-average L1')
for i, N in enumerate((100, 200, 400)): print(f'  {N}: {res["weno", N][0]/res["plm", N][0]:.2f} ({pub["weno"][i]/pub["plm"][i]:.2f}) | {res["weno", N][1]/res["plm", N][1]:.2f}')
