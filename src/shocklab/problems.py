"""Test problems of docs/PROTOCOL.md, section 6. NumPy, float64, independent of the solver.

`initial(faces)` and `exact(faces, t)` return cell averages of (rho, m, E), shape (3, n). `exact` returns None where no exact
solution is known. `point(x, t)`, where present, returns exact primitive point values, which the metric E_GR needs.
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .exact import riemann

_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(16)


@dataclass(frozen=True)
class Problem:
    name: str
    gamma: float
    domain: tuple[float, float]
    t_end: float
    bc: str  # "outflow", "periodic", "reflect", or "exact" where ghost cells must come from `exact`
    initial: Callable  # (faces) -> U
    exact: Callable  # (faces, t) -> U or None
    point: Callable | None = None  # (x, t) -> W
    states: tuple | None = None  # (left, right, x0) for a Riemann problem

    def faces(self, n):
        return np.linspace(*self.domain, n + 1)


def average(faces, conserved, breaks=(), scale=np.inf):
    """Cell averages of `conserved(x)`, split at every point in `breaks`.

    Pieces are at most `scale` wide. The 16-point Gauss rule reaches round-off when `scale` resolves the function.
    """
    faces = np.asarray(faces, dtype=np.float64)
    fine = np.union1d(faces, [b for b in breaks if faces[0] < b < faces[-1]])
    if np.isfinite(scale):
        parts = [np.linspace(a, b, int(np.ceil((b - a) / scale)) + 1) for a, b in zip(fine[:-1], fine[1:])]
        fine = np.unique(np.concatenate(parts))
    a, b = fine[:-1], fine[1:]
    x = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * _NODES
    integral = (conserved(x) @ (0.5 * _WEIGHTS)) * (b - a)
    owner = np.searchsorted(faces, 0.5 * (a + b)) - 1
    out = np.zeros((3, faces.size - 1))
    np.add.at(out, (slice(None), owner), integral)
    return out / np.diff(faces)


def _conserved(rho, u, p, gamma):
    rho, u, p = np.broadcast_arrays(rho, u, p)
    return np.stack([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])


def _no_exact(faces, t):
    return None


def _riemann(name, left, right, t_end, gamma=1.4, domain=(0.0, 1.0), x0=0.5):
    return Problem(
        name, gamma, domain, t_end, "outflow",
        initial=lambda faces: riemann.cell_averages(left, right, gamma, faces, x0, 0.0),
        exact=lambda faces, t: riemann.cell_averages(left, right, gamma, faces, x0, t),
        point=lambda x, t: riemann.sample(left, right, gamma, (np.asarray(x) - x0) / t),
        states=(left, right, x0),
    )


def expansion(m):
    """Density and pressure both drop by 10^m. The shock travels a quarter of the domain."""
    left, right = (1.0, 0.0, 1.0), (10.0**-m, 0.0, 10.0**-m)
    return _riemann(f"expansion_{m}", left, right, 0.25 / riemann.waves(left, right, 1.4).right_head)


def _shu_osher():
    """Version of Greenough & Rider (2004), with a density wavelength of 0.4."""
    gamma, jump = 1.4, -4.0

    def conserved(x):
        ahead = x > jump
        return _conserved(
            np.where(ahead, 1 - 0.2 * np.sin(5 * np.pi * x), 3.857143),
            np.where(ahead, 0.0, 2.629369),
            np.where(ahead, 1.0, 10.33333), gamma)

    return Problem("shu_osher", gamma, (-5.0, 5.0), 1.8, "outflow", lambda f: average(f, conserved, (jump,), 0.1), _no_exact)


def _blast():
    """Interacting blast waves of Woodward & Colella (1984)."""
    gamma = 1.4

    def conserved(x):
        return _conserved(1.0, 0.0, np.where(x < 0.1, 1000.0, np.where(x > 0.9, 100.0, 0.01)), gamma)

    return Problem("blast", gamma, (0.0, 1.0), 0.038, "reflect", lambda f: average(f, conserved, (0.1, 0.9)), _no_exact)


def collapse(p0):
    """Uniform isentropic collapse. The velocity is not constant at the boundary, so ghost cells must be exact."""
    gamma = 5 / 3

    def point(x, t):
        x, a = np.asarray(x, dtype=np.float64), 1 / (1 - t)
        return np.stack([np.full_like(x, a), -x * a, np.full_like(x, p0 * a**gamma)])

    def exact(faces, t):
        return average(faces, lambda x: _conserved(*point(x, t), gamma))

    return Problem(f"collapse_{p0:.0e}".replace("e-0", "e-"), gamma, (0.0, 1.0), 0.9, "exact", lambda f: exact(f, 0.0), exact, point)


def boosted_pulse(mach):
    """Isentropic pulse carried at a given Mach number. No closed form, but p/rho^gamma stays exactly 1 until shocks form.

    The protocol gives no end time. This is the one used in planning (probes/p04_adiabat.py), long before shocks.
    """
    gamma = 1.4

    def conserved(x):
        rho = 1 + 0.2 * np.exp(-(((x - 0.5) / 0.08) ** 2))
        return _conserved(rho, mach * np.sqrt(gamma), rho**gamma, gamma)

    t_end = 0.05 / (mach * np.sqrt(gamma) + 2)
    return Problem(f"boosted_pulse_{mach}", gamma, (0.0, 1.0), t_end, "periodic", lambda f: average(f, conserved, (), 0.02), _no_exact)


def _entropy_wave():
    gamma = 1.4

    def point(x, t):
        x = np.asarray(x, dtype=np.float64)
        return np.stack([1 + 0.2 * np.sin(2 * np.pi * (x - t)), np.ones_like(x), np.ones_like(x)])

    def exact(faces, t):
        return average(faces, lambda x: _conserved(*point(x, t), gamma), (), 0.25)

    return Problem("entropy_wave", gamma, (0.0, 1.0), 4.0, "periodic", lambda f: exact(f, 0.0), exact, point)


PROBLEMS = {
    p.name: p
    for p in (
        _riemann("sod", (1.0, 0.0, 1.0), (0.125, 0.0, 0.1), 0.2),
        _riemann("lax", (0.445, 0.698, 3.528), (0.5, 0.0, 0.571), 0.14),
        _riemann("double_rarefaction", (1.0, -2.0, 0.4), (1.0, 2.0, 0.4), 0.15),
        _riemann("strong_shock", (1.0, 0.0, 1000.0), (1.0, 0.0, 0.01), 0.012),
        _riemann("collision", (5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095), 0.035, x0=0.4),
        _riemann("leblanc", (1.0, 0.0, 1 / 15), (1e-3, 0.0, 2 / 3 * 1e-10), 6.0, gamma=5 / 3, domain=(0.0, 9.0), x0=3.0),
        expansion(4),
        expansion(6),
        _shu_osher(),
        _blast(),
        collapse(1e-2),
        collapse(1e-4),
        collapse(1e-6),
        boosted_pulse(1),
        boosted_pulse(10),
        boosted_pulse(100),
        boosted_pulse(1000),
        _entropy_wave(),
    )
}


class WaveJump:
    """Scalar waves crossing a jump in wave speed (Zhao et al. 2019): u_t + (c u)_x = 0, c = 2 for x < 0 and 1 for x > 0.

    Not a gas, so it is kept out of PROBLEMS. `metrics.jump_transfer` measures its result.
    """

    domain = (-2.0, 2.0)
    speeds = (2.0, 1.0)
    splitting_speed = 2.0  # Lax-Friedrichs splitting. Pure upwinding makes the test nearly trivial.
    max_courant = 0.1
    period = 0.5
    periods, analysed_periods = 24, 4
    wavenumbers = (2 * np.pi, 4 * np.pi)
    downstream_reduced_wavenumbers = (0.2, 0.5, 0.8)

    @staticmethod
    def point(x, t):
        x = np.asarray(x, dtype=np.float64)
        return np.where(x < 0, 1 + 0.1 * np.sin(2 * np.pi * (x - 2 * t)), 2 + 0.2 * np.sin(4 * np.pi * (x - t)))

    @classmethod
    def average(cls, faces, t):
        """Exact cell averages, for finite-volume schemes. Finite-difference schemes start from `point`."""
        return average(faces, lambda x: np.broadcast_to(cls.point(x, t), (3, *x.shape)), (0.0,), 0.1)[0]
