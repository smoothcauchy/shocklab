"""Why do some whole sessions run slow? Times one case in blocks of about 0.2 s, recompiling between rounds, next to the GPU clocks.
usage: slow_sessions.py LABEL N ROUNDS. One line per round: time per step, spread, and what nvidia-smi showed meanwhile."""
import subprocess, sys, threading, time
import jax, jax.numpy as jnp, numpy as np
from shocklab import bench
from shocklab.problems import PROBLEMS
from shocklab.schemes import SCHEMES, default_params

label, n, rounds = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); p, s = PROBLEMS["sod"], SCHEMES["weno5"]; seen, stop = [], False
def watch():
    q = subprocess.Popen(["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=clocks.sm,clocks.mem,pstate,power.draw,temperature.gpu,utilization.gpu,memory.used", "--format=csv,noheader,nounits", "-lms", "250"], stdout=subprocess.PIPE, text=True)
    for line in q.stdout:
        seen.append(line.strip().split(", "))
        if stop: q.kill(); break
threading.Thread(target=watch, daemon=True).start()
U = jnp.asarray(p.initial(p.faces(n)), jnp.float32); args = [jnp.asarray(v, jnp.float32) for v in (1/n, p.t_end, p.gamma, default_params(s), s.cfl)]
for k in range(rounds):
    jax.clear_caches(); f = bench._block.lower(U, 1, *args, scheme=s, bc="outflow", steps=200).compile(); f(U, 1, *args).block_until_ready(); f(U, 100, *args).block_until_ready(); m = len(seen); t = []
    for _ in range(10): a = time.perf_counter(); f(U, 20, *args).block_until_ready(); t.append((time.perf_counter()-a)/4000*1e6)
    w = seen[m:] or [["?"]*7]; print(label, f"round {k}: {np.median(t):6.1f} us/step, max/min {max(t)/min(t):.2f} | SM MHz", *sorted({v[0] for v in w}), "| mem MHz", *sorted({v[1] for v in w}), "|", *sorted({v[2] for v in w}), "| W", w[-1][3], "| C", w[-1][4], "| util", w[-1][5], "| MiB", w[-1][6], flush=True)
stop = True
