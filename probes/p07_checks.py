"""P7. Sanity checks on the probe core, and the 'peak' test of Greenough & Rider (2004)."""
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
g = 1.4; x = (np.arange(200)+.5)/200; Z = P.cons(np.stack([1+.2*np.sin(2*np.pi*x), 1+.1*np.cos(2*np.pi*x), 1+0*x]), g)
print('PLM step, NumPy against JAX, max difference: %.1e' % np.max(abs(P.step_plm(Z, .2, g)-np.asarray(J.step_plm(jnp.asarray(Z), .2, g, jnp.array([2., 1.]))))))
L, R, T = (.1261192, 8.9047029, 782.92899), (6.591492, 2.2654207, 3.1544874), .0039
for N in (100, 200, 400, 800):
    x = (np.arange(N)+.5)/N; U = jnp.asarray(P.cons(np.where(x < .5, np.array(L)[:, None], np.array(R)[:, None]), g)); ex = P.sample(L, R, g, (x-.5)/T)[0]; o = []
    for k, c in (('plm', .9), ('weno', .6)): V, n, _ = J.march(U, 1/N, g, T, c, jnp.array([2., 1.]), kind=k); o.append('%.2f (%d steps)' % (np.mean(abs(np.asarray(V[0])-ex)/ex), n))
    print(f'peak N={N}: PLM {o[0]}  WENO5 {o[1]}')
print('published error tables label N=100/200/400 (text says 200/400/800): PLMDE 1.02/.86/.29, WENO .93/.86/.29')
print('published timing table steps at N=200/400/800: "PLMDE" 168/305/579, "WENO" 121/212/395')
pad = J.pad; J.pad = lambda U, n: jnp.pad(U, ((0, 0), (n, n)), mode='wrap'); e = []
for M in (20, 40, 80):
    X = np.arange(M)/M; f = lambda t: jnp.asarray(P.cons(np.stack([1+.2*np.sin(2*np.pi*(X-t)), np.ones(M), np.ones(M)]), g)); n = int(np.ceil(M**(5/3)/.3)); V = jax.jit(lambda U: jax.lax.scan(lambda W, _: (J.step_weno(W, 1/n, 1/M, g), None), U, None, length=n)[0])(f(0.)); e.append(float(jnp.mean(jnp.abs(V[0]-f(1.)[0]))))
print('WENO5 observed order on a smooth wave:', np.round(np.log2(np.array(e[:-1])/np.array(e[1:])), 2).tolist())
