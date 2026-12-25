"""Boundary conditions, time integration and step control."""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from .euler import is_physical, max_speed, prim
from .schemes import default_params, face_flux, ghost_cells

MAX_STEPS = 2_000_000
RAMP_START, RAMP_GROWTH = 0.1, 1.05  # Greenough & Rider 2004, Sec. V.B.1

_PAD_MODE = {"outflow": "edge", "periodic": "wrap", "reflect": "symmetric"}


class Result(NamedTuple):
    """Final state of a run.

    ok is False if any value became non-finite, any density or pressure became zero or negative, or the run stopped
    before t_end. The run then stops at once: U is the offending state as computed, and t and steps say when.
    """

    U: jax.Array
    t: jax.Array
    steps: jax.Array
    ok: jax.Array


class State(NamedTuple):
    U: jax.Array
    t: jax.Array
    lost: jax.Array  # round-off lost in summing t (Kahan)
    steps: jax.Array
    ramp: jax.Array
    ok: jax.Array


def pad(U, ghost, bc):
    """Add ghost cells: "outflow" copies the end cell, "reflect" is a solid wall."""
    P = jnp.pad(U, ((0, 0), (ghost, ghost)), mode=_PAD_MODE[bc])
    if bc == "reflect":
        P = P.at[1, :ghost].multiply(-1).at[1, -ghost:].multiply(-1)
    return P


def step(scheme, U, dt, dx, gamma, params, bc):
    """Advance one time step of size dt."""
    dtdx = dt / dx

    def euler(V):
        F = face_flux(scheme, pad(V, ghost_cells(scheme), bc), dtdx, gamma, params)
        return V - dtdx * (F[:, 1:] - F[:, :-1])

    if scheme.integrator in ("trace", "hancock"):  # the face states are already centred in time
        return euler(U)
    if scheme.integrator == "ssprk2":  # Heun's method, with the mean written as an increment, as below
        return U + 0.5 * (euler(euler(U)) - U)
    if scheme.integrator != "ssprk3":
        raise ValueError(f"unknown integrator {scheme.integrator!r}")
    # SSPRK3: Shu 1997, ICASE 97-65, Eq. (4.11). The weighted means are written as increments so that a constant state
    # stays constant to the last bit. Rounding would otherwise drift the same way in every cell.
    U1 = euler(U)
    U2 = U + 0.25 * (euler(U1) - U)
    return U + 2 / 3 * (euler(U2) - U)


def initial_state(U0, gamma, ramp):
    zero = jnp.zeros((), U0.dtype)
    first = jnp.asarray(RAMP_START if ramp else 1, U0.dtype)
    return State(U0, zero, zero, jnp.zeros((), jnp.int32), first, is_physical(U0, gamma))


def advance(s, dx, t_end, gamma, params, cfl, scheme, bc):
    """One adaptive step. The last one lands exactly on t_end."""
    dt = s.ramp * cfl * dx / max_speed(prim(s.U, gamma), gamma)
    left = (t_end - s.t) + s.lost
    last = dt >= left
    dt = jnp.where(last, left, dt)
    U = step(scheme, s.U, dt, dx, gamma, params, bc)

    increment = dt - s.lost
    t = s.t + increment
    lost = (t - s.t) - increment
    t, lost = jnp.where(last, t_end, t), jnp.where(last, 0, lost)
    ok = is_physical(U, gamma) & (t > s.t)
    return State(U, t, lost, s.steps + 1, jnp.minimum(1, s.ramp * RAMP_GROWTH), ok)


@partial(jax.jit, static_argnames=("scheme", "bc", "ramp"))
def _run(U0, dx, t_end, gamma, params, cfl, scheme, bc, ramp):
    s = lax.while_loop(
        lambda s: s.ok & (s.t < t_end) & (s.steps < MAX_STEPS),
        lambda s: advance(s, dx, t_end, gamma, params, cfl, scheme, bc),
        initial_state(U0, gamma, ramp),
    )
    return Result(s.U, s.t, s.steps, s.ok & (s.t >= t_end))


def run(U0, dx, t_end, gamma, scheme, params=None, bc="outflow", cfl=None, ramp=True) -> Result:
    """March conserved data U0, shape (3, n), from t = 0 to t_end.

    U0 fixes the precision; every other number is cast to it. scheme, bc and ramp are static. All other arguments are
    traced, so one compilation serves any values of them, and jax.vmap over them works. With ramp, the first step is
    0.1 of the full one and steps grow by 5% until they reach it.

    Differentiable in forward mode. Reverse mode does not work through lax.while_loop.
    """
    if bc not in _PAD_MODE:
        raise ValueError(f"unknown boundary condition {bc!r}, expected one of {sorted(_PAD_MODE)}")
    U0 = jnp.asarray(U0)
    params = default_params(scheme) if params is None else params
    cfl = scheme.cfl if cfl is None else cfl
    dx, t_end, gamma, params, cfl = (jnp.asarray(v, U0.dtype) for v in (dx, t_end, gamma, params, cfl))
    return _run(U0, dx, t_end, gamma, params, cfl, scheme, bc, bool(ramp))
