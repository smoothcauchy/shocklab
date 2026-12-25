"""Gate 1: the published density errors of Greenough & Rider (2004), JCP 196:259, within 10%.

Their measure is E_GR. On Sod the exact solution is sampled at cell centres. Shu-Osher has no exact solution, so the reference
is averaged onto the coarse cells and the runs start from cell averages, one convention for both schemes.
"""
from pathlib import Path

import numpy as np
import pytest
from solver_api import solve

from shocklab.metrics import E_GR
from shocklab.problems import PROBLEMS

SOD = {"plm": {100: 8.22e-3, 200: 4.48e-3, 400: 2.62e-3}, "weno5": {100: 1.58e-2, 200: 8.24e-3, 400: 4.47e-3}}
SHU_OSHER = {"plm": {200: 1.858e-2, 400: 1.837e-2, 800: 1.669e-2}, "weno5": {200: 2.104e-2, 400: 1.959e-2, 800: 1.626e-2}}
REFERENCE = np.load(Path(__file__).parent / "reference" / "shu_osher.npz")


def cases(table):
    return [(name, n, value) for name, row in table.items() for n, value in row.items()]


def on(reference, n):
    return REFERENCE[reference].reshape(n, -1).mean(1)


@pytest.mark.parametrize("name, n, published", cases(SOD))
def test_sod_errors(name, n, published):
    p = PROBLEMS["sod"]
    out, faces = solve(name, "sod", n)
    assert out.ok
    error = E_GR(np.asarray(out.U)[0], p.point(0.5 * (faces[1:] + faces[:-1]), p.t_end)[0])
    assert error == pytest.approx(published, rel=0.1)


@pytest.mark.slow
@pytest.mark.parametrize("reference", ["muscl", "weno"])
@pytest.mark.parametrize("name, n, published", cases(SHU_OSHER))
def test_shu_osher_errors(name, n, published, reference):
    out, _ = solve(name, "shu_osher", n)
    assert out.ok
    assert E_GR(np.asarray(out.U)[0], on(reference, n)) == pytest.approx(published, rel=0.1)
