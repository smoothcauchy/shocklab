"""One timing session of the atlas, on Sod, under docs/PROTOCOL.md section 3. usage: timing.py SESSION out.jsonl [schemes]
Run it through verification/quiet.py with timing_jobs.jsonl, which has one short job per scheme and session, so that a disturbance voids little.

Every scheme is timed as single runs on several grids, and as a batch of 512 runs of 1024 cells. In a small single run the GPU spends most
of its time launching work, so single runs measure how many pieces a scheme has. The batch measures its arithmetic.
Schemes that differ only in traced parameters run the same program, so one of them is timed.
"""
import sys

from common import PROBLEMS

import jax.numpy as jnp

from shocklab.bench import append_result, time_scheme
from shocklab.schemes import SCHEMES

SINGLE, BATCH = (100, 400, 1600, 3200), (1024, 512)

if __name__ == "__main__":
    for dtype in ("float32", "float64"):
        for name, scheme in SCHEMES.items():
            if scheme.params is not None or (len(sys.argv) > 3 and name not in sys.argv[3].split(",")):
                continue
            for n, batch in [(n, None) for n in SINGLE] + [BATCH]:
                r = time_scheme(PROBLEMS["sod"], scheme, n, jnp.dtype(dtype), batch=batch) | {"session": sys.argv[1]}
                append_result(r, sys.argv[2])
                print(sys.argv[1], r["platform"], dtype, name, n, batch or "single", f'{r["step_seconds"] * 1e6:.1f} us/step, {r["ns_per_cell_step"]:.2f} ns per cell, max/min {r["max_over_min"]:.2f}', "" if r["within_protocol"] else "OUTSIDE PROTOCOL", flush=True)
