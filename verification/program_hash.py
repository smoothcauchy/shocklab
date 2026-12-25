"""Is the compiled program the same in every process? Prints a hash of what JAX hands to the compiler and of what the compiler returns. usage: program_hash.py LABEL N SCHEME DTYPE"""
import hashlib, re, sys
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from shocklab import bench
from shocklab.problems import PROBLEMS
from shocklab.schemes import SCHEMES, default_params

label, n = sys.argv[1], int(sys.argv[2]); p, s, d = PROBLEMS["sod"], SCHEMES[sys.argv[3]], sys.argv[4]
U = jnp.asarray(p.initial(p.faces(n)), d); args = [jnp.asarray(v, d) for v in (1/n, p.t_end, p.gamma, default_params(s), s.cfl)]
low = bench._block.lower(U, 1, *args, scheme=s, bc="outflow", steps=200); h = lambda t: hashlib.sha1(re.sub(r"metadata=\{[^}]*\}", "", t).encode()).hexdigest()[:8]
print(label, "from JAX", h(low.as_text()), "compiled", h(low.compile().as_text()))
