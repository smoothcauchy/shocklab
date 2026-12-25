"""Shared pieces of the 1D atlas: which problems, grids and Courant numbers, reference solutions, and one-line-per-record output."""
import json
import os
from functools import lru_cache
from pathlib import Path

import jax
import numpy as np

jax.config.update("jax_enable_x64", True)

from shocklab import bench
from shocklab.problems import PROBLEMS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "atlas"

# Problems by class. The collapse and the boosted pulses need Stage 3's boundary conditions and tests, so they are not here.
CLASSES = {
    "shock tubes": ("sod", "lax", "strong_shock", "collision", "double_rarefaction"),
    "extreme": ("leblanc", "expansion_4", "expansion_6"),
    "structure": ("shu_osher", "blast"),
    "smooth": ("entropy_wave",),
}
GRIDS = (100, 200, 400, 800, 1600, 3200)
SMOOTH_GRIDS = (25, 50, 100, 200, 400, 800)  # the wave runs for 4 periods, and high order reaches round-off long before 3200
CFLS = tuple(round(0.1 * k, 1) for k in range(2, 21))  # 0.2 to 2.0
BLAST = Path(os.environ.get("BLAST_REFERENCE", OUT / "blast_reference.npz"))  # the variable is for trial runs


def grids(problem):
    return SMOOTH_GRIDS if problem in CLASSES["smooth"] else GRIDS


@lru_cache(maxsize=None)
def _fine(problem):
    data = np.load(ROOT / "tests" / "reference" / "shu_osher.npz" if problem == "shu_osher" else BLAST)
    return {k: data[k] for k in (("muscl", "weno") if problem == "shu_osher" else ("plm", "weno"))}


def references(problem, n):
    """List of (density averages, density for E_GR). One entry where an exact solution exists, otherwise two families."""
    p = PROBLEMS[problem]
    faces = p.faces(n)
    exact = p.exact(faces, p.t_end)
    if exact is not None:
        return [(exact[0], p.point(0.5 * (faces[1:] + faces[:-1]), p.t_end)[0])]
    return [(rho, rho) for rho in (v.reshape(n, -1).mean(1) for v in _fine(problem).values())]


def write(records, path):
    """Append records, with the commit and device on every line."""
    meta = bench._metadata()
    keep = {k: meta[k] for k in ("commit", "dirty", "jax", "platform")}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r | keep) + "\n" for r in records)


def read(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
