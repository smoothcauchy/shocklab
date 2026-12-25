"""P5. Is gradient tuning of scheme parameters worthwhile? Two-parameter PLM family (th, k4), N=200, cell-average L1 on density.
Checks: headroom by brute force, transfer between problems, AD against central differences, landscape smoothness, harm to smooth flow."""
import time, jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
g = 1.4; N = 200; xf = np.linspace(0, 1, N+1); x = .5*(xf[1:]+xf[:-1])
Q = {'sod': ((1, 0, 1), (.125, 0, .1), .2, .5), 'lax': ((.445, .698, 3.528), (.5, 0, .571), .14, .5), 'strong': ((1, 0, 1000), (1, 0, .01), .012, .5), 'collision': ((5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), .035, .4)}
C = {}
for k, (L, R, T, x0) in Q.items():
    L, R = [tuple(map(float, v)) for v in (L, R)]; C[k] = (jnp.asarray(P.cons(np.where(x < x0, np.array(L)[:, None], np.array(R)[:, None]), g)), jnp.asarray(P.cell_avg(L, R, g, xf, x0, T)), T)
def err(th, k): U, E, T = C[k]; V = J.march(U, 1/N, g, T, .9, th)[0]; return jnp.sum(jnp.abs(V[0]-E[0]))/jnp.sum(jnp.abs(E[0]))
a = np.linspace(1, 2.6, 17); b = np.linspace(0, 1.6, 17); TH = jnp.asarray(np.stack([v.ravel() for v in np.meshgrid(a, b, indexing='ij')], 1)); t = time.time()
D = {k: np.asarray(jax.jit(jax.vmap(lambda th: err(th, k)))(TH)).reshape(17, 17) for k in Q}; print(f'{4*len(TH)} runs in {time.time()-t:.1f} s including compilation')
best = {k: np.unravel_index(np.nanargmin(Z), Z.shape) for k, Z in D.items()}
for k, Z in D.items(): i = best[k]; print(f'{k:10s} default (2,1) {Z[10, 10]:.3e} best {Z[i]:.3e} at th={a[i[0]]:.1f} k4={b[i[1]]:.1f}: {100*(1-Z[i]/Z[10, 10]):.0f}% lower')
print('regret (%) when tuned on the row problem and used on the column problem:', list(Q))
for k in Q: print(f'  {k:10s}', [round(100*(D[j][best[k]]/D[j][best[j]]-1), 1) for j in Q])
for th in ([1.55, .45], [1.95, .93], [2.2, 1.1]):
    th = jnp.array(th); fd = [float((err(th+1e-5*e, 'sod')-err(th-1e-5*e, 'sod'))/2e-5) for e in np.eye(2)]; print('AD', np.asarray(jax.jacfwd(lambda q: err(q, 'sod'))(th)).round(6).tolist(), 'central differences', np.round(fd, 6).tolist())
s = jnp.linspace(1.2, 2.5, 521); d = np.diff(np.asarray(jax.jit(jax.vmap(lambda v: err(jnp.array([v, 1.]), 'sod')))(s))); print('521-point line scan in th: slope sign changes', int((np.diff(np.sign(d)) != 0).sum()), '| largest neighbour jump / range %.4f' % (abs(d).max()/abs(d.sum())))
J.pad = lambda U, n: jnp.pad(U, ((0, 0), (n, n)), mode='wrap')
def wave(th, M):
    f = np.linspace(0, 1, M+1); r = 1+.2*(np.cos(2*np.pi*f[:-1])-np.cos(2*np.pi*f[1:]))/(2*np.pi)*M; U = jnp.asarray(P.cons(np.stack([r, np.ones(M), np.ones(M)]), g)); n = int(np.ceil(4*M*(1+np.sqrt(g/.8))/.9))
    return np.mean(abs(np.asarray(jax.jit(lambda U: jax.lax.scan(lambda V, _: (J.step_plm(V, 4*M/n, g, jnp.array(th)), None), U, None, length=n)[0])(U))[0]-r))
print('smooth entropy wave, 4 periods. Convergence guard: observed order at least 1.9 on every refinement')
for name, th in (('default', [2., 1.]), ('tuned on sod', [a[best['sod'][0]], b[best['sod'][1]]]), ('tuned on lax', [a[best['lax'][0]], b[best['lax'][1]]])):
    e = np.array([wave(th, M) for M in (32, 64, 128, 256, 512)]); o = np.log2(e[:-1]/e[1:]); print(f'  {name:13s} L1 at N=32..512:', ' '.join(f'{v:.2e}' for v in e), '| orders', ' '.join(f'{v:.2f}' for v in o), '|', 'pass' if (o >= 1.9).all() else 'FAIL')
