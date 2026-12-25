"""Access to the solver through docs/INTERFACE.md only. Imports are delayed, so a missing solver fails each test by itself."""
from functools import lru_cache
from importlib import import_module

import jax
import jax.numpy as jnp
import numpy as np

from shocklab.problems import PROBLEMS

MIRROR = np.array([[1.0], [-1.0], [1.0]])


def solver(module):
    return import_module(f"shocklab.{module}")


@lru_cache(maxsize=None)
def compiled(name, bc="outflow", cfl=None, ramp=True):
    """run(...) for one scheme, compiled, as f(U0, dx, t_end, gamma, params)."""
    run, scheme = solver("march").run, solver("schemes").SCHEMES[name]
    return jax.jit(lambda U0, dx, t_end, gamma, params: run(U0, dx, t_end, gamma, scheme, params, bc, cfl, ramp))


def default_params(name, dtype=np.float64):
    schemes = solver("schemes")
    return jnp.asarray(schemes.default_params(schemes.SCHEMES[name]), dtype)


def march(name, U0, dx, t_end, gamma=1.4, params=None, dtype=np.float64, **options):
    """Run one scheme with every argument in one precision."""
    params = default_params(name, dtype) if params is None else jnp.asarray(params, dtype)
    c = lambda v: jnp.asarray(v, dtype)
    return compiled(name, **options)(c(U0), c(dx), c(t_end), c(gamma), params)


def solve(name, problem, n, t_end=None, **options):
    """Run a problem of the protocol on n cells. Returns (result, faces)."""
    problem = PROBLEMS[problem] if isinstance(problem, str) else problem
    faces = problem.faces(n)
    t_end = problem.t_end if t_end is None else t_end
    out = march(name, problem.initial(faces), faces[1] - faces[0], t_end, problem.gamma, bc=problem.bc, **options)
    return out, faces


def conserved(rho, u, p, gamma=1.4):
    rho, u, p = np.broadcast_arrays(*(np.asarray(v, dtype=float) for v in (rho, u, p)))
    return np.stack([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])


def is_physical(U, gamma=1.4):
    U = np.asarray(U, dtype=float)
    return bool(np.isfinite(U).all() and np.all(U[0] > 0) and np.all(U[2] - 0.5 * U[1] ** 2 / U[0] > 0))
