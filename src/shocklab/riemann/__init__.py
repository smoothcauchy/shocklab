"""Riemann solvers. Each maps left and right primitive states (3, n) to the flux (3, n) through x/t = 0."""

from .godunov import exact
from .hll import hll, hllc, llf

RIEMANN = {"llf": llf, "hll": hll, "hllc": hllc, "exact": exact}
