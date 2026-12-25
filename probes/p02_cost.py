"""P2. Cost of WENO5+SSPRK3 relative to second-order Godunov in JAX on this CPU. Run alone: other load corrupts it.
'per unit time' multiplies the per-step ratio by the CFL ratio 0.9/0.6, as in Greenough & Rider (2004), who measured 4.1-6.4 on Sod."""
import time, jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp, numpy as np, core_np as P, core_jax as J
print('jax', jax.__version__, jax.devices())
for d in (jnp.float32, jnp.float64):
    th, g = jnp.asarray([2., 1.], d), jnp.asarray(1.4, d)
    for N in (256, 4096, 65536):
        x = (np.arange(N)+.5)/N; U = jnp.asarray(P.cons(np.where(x < .5, np.array([1, 0, 1.])[:, None], np.array([.125, 0, .1])[:, None]), 1.4), d); dx = jnp.asarray(1/N, d); out = []
        for cfl, step in ((.9, lambda U, dt: J.step_plm(U, dt/dx, g, th)), (.6, lambda U, dt: J.step_weno(U, dt, dx, g))):
            dt = jnp.asarray(cfl/2.2/N, d); M = max(20, min(400, 2_000_000//N)); f = jax.jit(lambda U: jax.lax.scan(lambda V, _: (step(V, dt), None), U, None, length=M)[0])
            t = time.perf_counter(); f(U).block_until_ready(); comp = time.perf_counter()-t; ts = []
            for _ in range(7): t = time.perf_counter(); f(U).block_until_ready(); ts.append((time.perf_counter()-t)/M/N*1e9)
            out.append((np.median(ts), max(ts)/min(ts), comp))
        a, b = out; print(f'{d.__name__} N={N:6d} PLM {a[0]:6.1f} ns/cell-step (max/min {a[1]:.2f}) WENO5 {b[0]:6.1f} ({b[1]:.2f}) | ratio per step {b[0]/a[0]:.2f}, per unit time {b[0]/a[0]*1.5:.2f} | compile {a[2]:.1f}s {b[2]:.1f}s', flush=True)
