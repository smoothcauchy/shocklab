"""One-dimensional Euler equations for an ideal gas.

Arrays are (3, n). Conserved U = (rho, m, E) with E the total energy per volume; primitive W = (rho, u, p).
Nothing here fixes a precision: results take the dtype of the inputs.
"""

import jax.numpy as jnp


def cons(W, gamma):
    rho, u, p = W
    return jnp.stack([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])


def prim(U, gamma):
    """Pressure is E minus kinetic energy, so its absolute error is about eps * E: poor at high Mach number."""
    rho, m, E = U
    u = m / rho
    return jnp.stack([rho, u, (gamma - 1) * (E - 0.5 * m * u)])


def flux(W, gamma):
    rho, u, p = W
    m = rho * u
    return jnp.stack([m, m * u + p, u * (gamma / (gamma - 1) * p + 0.5 * m * u)])


def sound_speed(W, gamma):
    return jnp.sqrt(gamma * W[2] / W[0])


def max_speed(W, gamma):
    """Largest |u| + c over all cells. Its derivative follows the cell that attains it."""
    return jnp.max(jnp.abs(W[1]) + sound_speed(W, gamma))


def is_physical(U, gamma):
    """True if every value is finite and density and pressure are positive everywhere."""
    W = prim(U, gamma)
    return jnp.isfinite(U).all() & (W[0] > 0).all() & (W[2] > 0).all()
