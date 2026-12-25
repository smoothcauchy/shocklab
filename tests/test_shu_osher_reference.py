"""The cached Shu-Osher reference: two scheme families on 25,600 cells, built by reference/make_shu_osher.py."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from shocklab.metrics import E1, E_GR
from shocklab.problems import PROBLEMS

FOLDER = Path(__file__).parent / "reference"
REFERENCE = np.load(FOLDER / "shu_osher.npz")
# Smallest published error at each N (Greenough & Rider 2004), for either scheme.
SMALLEST_ERROR = {200: 1.858e-2, 400: 1.837e-2, 800: 1.626e-2, 1600: 4.001e-3, 3200: 1.358e-3}


@pytest.mark.parametrize("n", SMALLEST_ERROR)
def test_the_two_references_agree(n):
    """Protocol section 2: their difference is at least 5 times smaller than the smallest error being measured."""
    a, b = (REFERENCE[k].reshape(n, -1).mean(1) for k in ("muscl", "weno"))
    assert max(E_GR(a, b), E_GR(b, a), E1(a, b)) <= SMALLEST_ERROR[n] / 5


@pytest.mark.parametrize("scheme", ["muscl", "weno"])
def test_reference_mass_and_undisturbed_gas(scheme):
    """Mass grows only by what flows in on the left, and no wave has left the region it can reach."""
    p, rho = PROBLEMS["shu_osher"], REFERENCE[scheme]
    faces = p.faces(rho.size)
    start = p.initial(faces)[0]
    assert (rho.sum() - start.sum()) * 10 / rho.size == pytest.approx(3.857143 * 2.629369 * 1.8, rel=1e-10)
    # The shock starts at -4 with speed 3.549, and every wave behind it moves right at 0.69 or faster.
    centres = 0.5 * (faces[1:] + faces[:-1])
    np.testing.assert_allclose(rho[centres < -2.8], 3.857143, rtol=1e-5)
    np.testing.assert_allclose(rho[centres > 2.5], start[centres > 2.5], rtol=1e-5)


@pytest.mark.slow
@pytest.mark.parametrize("scheme, limit", [("muscl", 1.2e-2), ("weno", 6e-3)])
def test_script_still_produces_the_reference(scheme, limit):
    """The script on 1600 cells must land near the cached solution: errors were 1.04e-2 and 5.3e-3 when it was made."""
    spec = importlib.util.spec_from_file_location("make_shu_osher", FOLDER / "make_shu_osher.py")
    make = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make)
    rho = make.solve(*{"muscl": (make.muscl_step, 0.8), "weno": (make.weno_step, 0.6)}[scheme], 1600)[0]
    assert E_GR(rho, REFERENCE[scheme].reshape(1600, -1).mean(1)) <= limit
