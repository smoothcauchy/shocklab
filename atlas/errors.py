"""Errors of every scheme on every problem, grid and Courant number. usage: errors.py out.jsonl dtype [schemes or "all"] [grids or "all"] [Courant numbers]

All problems with the same boundary condition and all Courant numbers run as one batch. Every scheme starts from cell averages and is
compared with cell averages, as Greenough & Rider did, including the finite-difference schemes that evolve point values.
Failed runs are recorded with ok = false and no errors.
"""
import sys
import time

import common
from common import CLASSES, PROBLEMS, grids, references, write

import jax
import jax.numpy as jnp
import numpy as np

from shocklab.march import run
from shocklab.metrics import E1, E_GR, overshoot
from shocklab.schemes import SCHEMES, default_params

path, dtype = sys.argv[1], jnp.dtype(sys.argv[2])
names = list(SCHEMES) if len(sys.argv) < 4 or sys.argv[3] == "all" else sys.argv[3].split(",")
CFLS = common.CFLS if len(sys.argv) < 6 else tuple(map(float, sys.argv[5].split(",")))
only = None if len(sys.argv) < 5 or sys.argv[4] == "all" else set(map(int, sys.argv[4].split(",")))


def batch(scheme, problems, n):
    ps = [PROBLEMS[k] for k in problems for _ in CFLS]
    c = lambda v: jnp.asarray(np.array(v), dtype)
    dx = [(p.domain[1] - p.domain[0]) / n for p in ps]
    params = default_params(scheme).astype(dtype)
    go = jax.vmap(lambda U, dx, t, g, cfl: run(U, dx, t, g, scheme, params, bc=ps[0].bc, cfl=cfl))
    out = go(c([p.initial(p.faces(n)) for p in ps]), c(dx), c([p.t_end for p in ps]), c([p.gamma for p in ps]), c(CFLS * len(problems)))
    return jax.tree.map(np.asarray, out)


for name in names:
    groups = {}
    for k in (k for ks in CLASSES.values() for k in ks):
        for n in grids(k):
            if only is None or n in only:
                groups.setdefault((n, PROBLEMS[k].bc), []).append(k)
    for (n, _), problems in groups.items():
        start = time.perf_counter()
        out, rows = batch(SCHEMES[name], problems, n), []
        for i, k in enumerate(problems):
            refs = references(k, n)
            for j, cfl in enumerate(CFLS):
                m = i * len(CFLS) + j
                row = {"scheme": name, "problem": k, "n": n, "cfl": cfl, "dtype": dtype.name, "ok": bool(out.ok[m]), "steps": int(out.steps[m]), "t": float(out.t[m])}
                if row["ok"]:
                    rho = out.U[m, 0].astype(float)
                    row |= {"E1": [E1(rho, a) for a, _ in refs], "E_GR": [E_GR(rho, b) for _, b in refs], "overshoot": overshoot(rho, refs[0][0])}
                rows.append(row)
        write(rows, path)
        print(name, dtype.name, n, ",".join(problems), f"{time.perf_counter() - start:.1f} s, failed {sum(not r['ok'] for r in rows)} of {len(rows)}", flush=True)
