"""Piecewise-linear reconstruction with fourth-order limited slopes and characteristic tracing.

Slopes: Colella 1985, "A direct Eulerian MUSCL scheme for gas dynamics", taken on (rho, u, p). In the open 1982
preprint (eScholarship 5bw563b0) they are Eqs. (2.5)-(2.6).

Time centring is NOT that paper's: Colella solved two Riemann problems per face. This is the later single-solve form
that Greenough & Rider 2004 (Sec. III) call PLMDE: trace each profile to the face at the half step, dropping waves that
move away from the face, then solve one Riemann problem. The formula is derived in `face_states`. As in that paper,
there is no shock flattening and no artificial viscosity.

Traced parameters (th, k4):
    th  how steep the limiter lets a slope be, as a multiple of the smaller one-sided difference. Colella: 2.
        th = 1 with k4 = 0 is minmod.
    k4  weight of the fourth-order slope against the plain central one. Colella: 1.
"""

import jax.numpy as jnp

from ..euler import sound_speed
from .positivity import keep_positive

GHOST = 3
DEFAULTS = (2.0, 1.0)


def limited_slopes(Q, params):
    """Undivided limited slopes along the last axis: (..., n) values give (..., n - 4) slopes.

    Kinks: where two arguments of a minimum tie, JAX averages their derivatives. At an extremum, or where a one-sided
    difference is exactly zero, the slope is zero and so is its derivative.
    """
    th, k4 = params
    jump = Q[..., 1:] - Q[..., :-1]
    left, right = jump[..., :-1], jump[..., 1:]
    central = 0.5 * (left + right)
    limit = jnp.where(left * right > 0, th * jnp.minimum(jnp.abs(left), jnp.abs(right)), 0)
    first = jnp.sign(central) * jnp.minimum(jnp.abs(central), limit)  # Eq. (2.5)

    central, limit = central[..., 1:-1], limit[..., 1:-1]
    fourth = 4 / 3 * central - (first[..., 2:] + first[..., :-2]) / 6
    steep = (1 - k4) * central + k4 * fourth
    return jnp.sign(central) * jnp.minimum(jnp.abs(steep), limit)  # Eq. (2.6)


def face_states(W, dtdx, gamma, params, upwind=True):
    """States on both sides of each face at the half step.

    W holds primitive values with 3 ghost cells per side. For n interior cells the n + 1 faces are returned, as
    (left state, right state). With dtdx = 0 there is no tracing, which is what a method-of-lines scheme needs.

    upwind = False keeps the waves that move away from the face too, which is the predictor of the MUSCL-Hancock scheme. LLF and
    HLL need it: dropping those waves makes the two states differ by O(dx) even in smooth flow. A solver that resolves every
    wave ignores that difference, but LLF and HLL turn it into first-order diffusion.

    With wave speeds l = (u - c, u, u + c), slope dW and its projection P_k dW on wave k, the average of the linear
    profile over the part of the cell that reaches the right face through wave k gives
        W_face = W + dW / 2 - (dt/dx) / 2 * sum over l_k > 0 of l_k P_k dW.
    Writing the sum relative to the fastest wave removes that wave's projection. The left face is the mirror image.
    """
    dW = limited_slopes(W, params)
    W = W[:, 2:-2]
    rho, u, p = W
    drho, du, dp = dW
    c = sound_speed(W, gamma)
    dp_c, c_rho = dp / c, c / rho
    h = 0.5 * dtdx
    if not upwind:
        change = h * jnp.stack([u * drho + rho * du, u * du + dp / rho, u * dp + rho * c * c * du])
        right_face, left_face = keep_positive(W - change + 0.5 * dW, W), keep_positive(W - change - 0.5 * dW, W)
        return right_face[:, :-1], left_face[:, 1:]

    # Projections of dW, scaled by the gap between that wave's speed and the fastest one: 2c (acoustic) or c (entropy).
    minus = dp_c - rho * du  # 2c * strength of the u - c wave
    plus = dp_c + rho * du  # 2c * strength of the u + c wave
    entropy = c * drho - dp_c  # c * strength of the entropy wave

    to_right = (0.5 - h * jnp.maximum(u + c, 0)) * dW
    a = h * jnp.where(u - c > 0, minus, 0)
    b = h * jnp.where(u > 0, entropy, 0)
    right_face = W + to_right + jnp.stack([a + b, -a * c_rho, a * c * c])

    to_left = (0.5 + h * jnp.minimum(u - c, 0)) * dW
    a = h * jnp.where(u + c < 0, plus, 0)
    b = h * jnp.where(u < 0, entropy, 0)
    left_face = W - to_left - jnp.stack([a + b, a * c_rho, a * c * c])

    right_face, left_face = keep_positive(right_face, W), keep_positive(left_face, W)
    return right_face[:, :-1], left_face[:, 1:]
