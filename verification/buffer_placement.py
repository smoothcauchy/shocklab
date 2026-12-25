"""Does the place of its buffers in GPU memory change a scheme's speed? One process, one compiled program: only the placement changes, by holding extra
arrays of varying size. usage: buffer_placement.py N ROUNDS"""
import sys, time
import jax, jax.numpy as jnp, numpy as np
from shocklab import bench
from shocklab.problems import PROBLEMS
from shocklab.schemes import SCHEMES, default_params

n, rounds = int(sys.argv[1]), int(sys.argv[2]); p, s, rng = PROBLEMS["sod"], SCHEMES["weno5"], np.random.default_rng(0)
U = jnp.asarray(p.initial(p.faces(n)), jnp.float32); args = [jnp.asarray(v, jnp.float32) for v in (1/n, p.t_end, p.gamma, default_params(s), s.cfl)]
f = bench._block.lower(U, 1, *args, scheme=s, bc="outflow", steps=200).compile(); print("temporary buffer", f.memory_analysis().temp_size_in_bytes, "bytes"); f(U, 200, *args).block_until_ready(); out, held = [], []
for k in range(rounds):
    held = [jnp.zeros(int(m), jnp.uint8).block_until_ready() for m in rng.integers(256, 3e6, 12)] if k else []
    held = held[::2]; V = U + 0; f(V, 5, *args).block_until_ready(); t = []
    for _ in range(5): a = time.perf_counter(); r = f(V, 10, *args).block_until_ready(); t.append((time.perf_counter()-a)/2000*1e6)
    out.append(np.median(t)); print(f"round {k:2d}: {out[-1]:6.1f} us/step, max/min {max(t)/min(t):.2f}, input at {V.unsafe_buffer_pointer() % 2**24:#09x}, output at {r.unsafe_buffer_pointer() % 2**24:#09x}", flush=True)
print(f"N={n}: slowest over fastest placement {max(out)/min(out):.2f}")
