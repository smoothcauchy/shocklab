"""Gate 0 timing check. usage: gate0.py session out.jsonl N[,N..]. Run each session in its own process, one at a time, on an idle machine."""
import sys, jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from shocklab.bench import append_result, time_scheme
from shocklab.problems import PROBLEMS
from shocklab.schemes import SCHEMES

for dtype in ("float32", "float64"):
    for name in ("plm", "weno5"):
        for n in map(int, sys.argv[3].split(",")):
            r = time_scheme(PROBLEMS["sod"], SCHEMES[name], n, jnp.dtype(dtype)) | {"session": sys.argv[1]}
            append_result(r, sys.argv[2])
            print(sys.argv[1], r["platform"], dtype, name, n, f'{r["step_seconds"] * 1e6:.1f} us/step', f'max/min {r["max_over_min"]:.2f}', "ok" if r["ok"] else "FAILED", str(r["commit"])[:7], "dirty" if r["dirty"] else "clean", flush=True)
