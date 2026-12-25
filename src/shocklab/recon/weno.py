"""Fifth-order finite-difference WENO of Jiang & Shu (1996), characteristic by characteristic.

Equation numbers refer to Shu's open lecture notes, ICASE Report 97-65: candidate stencils (2.51), linear weights
(2.54), nonlinear weights (2.58)-(2.59) with power 2, smoothness indicators (2.63), and Procedure 2.10 for systems.

Variants chosen:
  - Projection uses the arithmetic mean of (rho, u, p) of the two cells at the face (Greenough & Rider 2004, Sec. III).
  - Lax-Friedrichs splitting with a STENCIL-LOCAL speed for each characteristic field: the maximum of |u - c|, |u| or
    |u + c| over the six cells used. Procedure 2.10 uses the maximum over the whole grid instead, which does not
    reproduce the published Shu-Osher errors (docs/EVIDENCE.md, item 3).
  - The scheme evolves point values. It applies no conversion, so cell averages passed in are treated as point values.

Traced parameters (eps, boost):
    eps    regularises the nonlinear weights, 1e-6 as in Eq. (2.59). It is dimensional: the weights change if the flow
           is rescaled.
    boost  multiplies the splitting speed. 1 is standard and values below 1 lose the upwind property.
"""

import jax.numpy as jnp
from jax import lax

from ..euler import flux, prim, sound_speed
from .positivity import keep_positive

GHOST = 4  # three for the stencil and one for the positivity limiter
DEFAULTS = (1e-6, 1.0)


def weno5(a, b, c, d, e, eps):
    """Value at the right face of cell c, from cells a to e upwind to downwind. Smooth in its inputs, with no kinks."""
    q0 = (2 * a - 7 * b + 11 * c) / 6
    q1 = (-b + 5 * c + 2 * d) / 6
    q2 = (2 * c + 5 * d - e) / 6
    s0 = eps + 13 / 12 * (a - 2 * b + c) ** 2 + 0.25 * (a - 4 * b + 3 * c) ** 2
    s1 = eps + 13 / 12 * (b - 2 * c + d) ** 2 + 0.25 * (b - d) ** 2
    s2 = eps + 13 / 12 * (c - 2 * d + e) ** 2 + 0.25 * (3 * c - 4 * d + e) ** 2
    # Scaling by the smallest indicator cancels in the ratio. Without it, s^-2 and its derivatives overflow in float32.
    s_min = lax.stop_gradient(jnp.minimum(jnp.minimum(s0, s1), s2))
    w0, w1, w2 = (s_min / s0) ** 2, 6 * (s_min / s1) ** 2, 3 * (s_min / s2) ** 2
    return (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2)


def _characteristic(mean, gamma):
    """Maps to and from the characteristic variables of a mean primitive state, for conserved values and fluxes alike.

    The kinetic part is grouped so that both need few operations.
    """
    u, a = mean[1], sound_speed(mean, gamma)
    per_a = 1 / a
    per_heat = (gamma - 1) * per_a * per_a

    def project(V):
        momentum = per_a * (V[1] - u * V[0])
        energy = per_heat * (V[2] - u * V[1] + 0.5 * u * u * V[0])
        return jnp.stack([0.5 * (energy - momentum), V[0] - energy, 0.5 * (energy + momentum)])

    def assemble(g):
        mass = g[0] + g[1] + g[2]
        sound = a * (g[2] - g[0])
        heat = a * a / (gamma - 1) * (g[0] + g[2])
        return jnp.stack([mass, u * mass + sound, 0.5 * u * u * mass + u * sound + heat])

    return project, assemble


def _stencil(n):
    """Slices that pick the six cells around every face from n cells."""
    return [slice(k, k + n - 5) for k in range(6)]


def face_states(U, gamma, params, reconstruct=weno5):
    """Finite-volume form: primitive states on both sides of every face, from cell averages of the conserved variables.

    Same faces as `face_flux`. In one dimension no quadrature is needed: face values of conserved variables are point values.
    """
    W = prim(U, gamma)
    stencil = _stencil(U.shape[1])
    project, assemble = _characteristic(0.5 * (W[:, stencil[2]] + W[:, stencil[3]]), gamma)
    V = [project(U[:, s]) for s in stencil]
    left = prim(assemble(reconstruct(*V[:5], *params)), gamma)
    right = prim(assemble(reconstruct(*V[:0:-1], *params)), gamma)
    return keep_positive(left, W[:, stencil[2]]), keep_positive(right, W[:, stencil[3]])


def face_flux(U, gamma, params, reconstruct=weno5):
    """Numerical flux at every face whose six-cell stencil lies inside U, conserved values with ghost cells included.

    With 4 ghost cells per side that is the n + 1 faces of the interior and one more on each side. `reconstruct` may be any
    five-point formula with the interface of `weno5`. The last entry of params is boost, the ones before it go to `reconstruct`.
    """
    *shape, boost = params
    W = prim(U, gamma)
    F = flux(W, gamma)
    c = sound_speed(W, gamma)
    speeds = jnp.abs(jnp.stack([W[1] - c, W[1], W[1] + c]))

    stencil = _stencil(U.shape[1])
    speed = speeds[:, stencil[0]]
    for s in stencil[1:]:
        speed = jnp.maximum(speed, speeds[:, s])
    speed = boost * speed

    project, assemble = _characteristic(0.5 * (W[:, stencil[2]] + W[:, stencil[3]]), gamma)
    plus, minus = [], []
    for s in stencil:
        f, q = project(F[:, s]), speed * project(U[:, s])
        plus.append(0.5 * (f + q))
        minus.append(0.5 * (f - q))
    return assemble(reconstruct(*plus[:5], *shape) + reconstruct(*minus[:0:-1], *shape))
