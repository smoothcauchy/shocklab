"""Catches a slow process and asks what makes it slow. Prints a hash of the compiled program and its speed. Then, with the same program, holds memory so that its
scratch buffer must move, and times it again. usage: slow_process.py LABEL N"""
import hashlib, re, sys, time
import jax, jax.numpy as jnp, numpy as np
from shocklab import bench
from shocklab.problems import PROBLEMS
from shocklab.schemes import SCHEMES, default_params

label, n = sys.argv[1], int(sys.argv[2]); p, s = PROBLEMS["sod"], SCHEMES["weno5"]
U = jnp.asarray(p.initial(p.faces(n)), jnp.float32); args = [jnp.asarray(v, jnp.float32) for v in (1/n, p.t_end, p.gamma, default_params(s), s.cfl)]
f = bench._block.lower(U, 1, *args, scheme=s, bc="outflow", steps=200).compile(); text = re.sub(r"metadata=\{[^}]*\}", "", f.as_text()); f(U, 60, *args).block_until_ready()
def speed():
    f(U, 5, *args).block_until_ready(); t = []
    for _ in range(5): a = time.perf_counter(); f(U, 10, *args).block_until_ready(); t.append((time.perf_counter()-a)/2000*1e6)
    return float(np.median(t))
first, held, moved = speed(), [], []
for _ in range(4):
    held += [jnp.zeros(1_300_000, jnp.uint8).block_until_ready() for _ in range(16)]; moved.append(speed())
print(label, f"N={n} program {hashlib.sha1(text.encode()).hexdigest()[:8]}, {text.count(' fusion(')} fusions: {first:.1f} us/step, after moving the scratch buffer", " ".join(f"{v:.1f}" for v in moved), "<-- slow" if first > 60 else "", flush=True)
