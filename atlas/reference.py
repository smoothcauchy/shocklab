"""Blast-wave reference: two scheme families on fine grids, averaged to 3200 cells. usage: reference.py CELLS_PLM CELLS_WENO [out.npz]"""
import sys
from pathlib import Path

from common import BLAST, GRIDS

import jax.numpy as jnp
import numpy as np

from shocklab.march import run
from shocklab.metrics import E1, E_GR
from shocklab.problems import PROBLEMS
from shocklab.schemes import SCHEMES

p, rho = PROBLEMS["blast"], {}
for key, name, n in (("plm", "plm_exact", int(sys.argv[1])), ("weno", "fv_weno5", int(sys.argv[2]))):
    out = run(jnp.asarray(p.initial(p.faces(n))), 1 / n, p.t_end, p.gamma, SCHEMES[name], bc=p.bc)
    assert out.ok, name
    rho[key] = np.asarray(out.U)[0].reshape(max(GRIDS), -1).mean(1)
    print(key, name, n, "steps", int(out.steps), "max density", rho[key].max(), flush=True)
for n in GRIDS:
    a, b = (v.reshape(n, -1).mean(1) for v in rho.values())
    print(f"N={n}: the two references differ by E1 {E1(a, b):.2e}, E_GR {E_GR(a, b):.2e}. Protocol: at most a fifth of the smallest error measured")
path = Path(sys.argv[3]) if len(sys.argv) > 3 else BLAST
if path.exists():
    sys.exit(f"{path.name} exists and results are append-only, so it was not replaced")
path.parent.mkdir(parents=True, exist_ok=True)
np.savez(path, **rho)
