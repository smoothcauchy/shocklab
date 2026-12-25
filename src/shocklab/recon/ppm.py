"""Piecewise-parabolic reconstruction on (rho, u, p), with characteristic tracing or for a method of lines.

Two limiters:
    edges_1984  Colella & Woodward 1984, JCP 54:174, Eqs. (1.6)-(1.10). Flattens every extremum to first order.
    edges_2008  Colella & Sekora 2008, JCP 227:7069. Keeps smooth extrema. Its Eq. (19) is used with factor 1/6 instead of the
                printed 1/3 (a known misprint: with 1/3 the unlimited formula does not return the face value it started from).

Neither the contact steepening nor the shock flattening of the 1984 paper is included, to match the PLM here.

Traced parameter:
    1984  th: how steep the slopes may be, as a multiple of the smaller one-sided difference. 2 in the paper.
    2008  C: how much larger than its neighbours a second derivative may be. 1.25 in the paper.
"""

import jax.numpy as jnp

from ..euler import sound_speed
from .positivity import keep_positive

GHOST = 3
DEFAULTS_1984 = (2.0,)
DEFAULTS_2008 = (1.25,)


def edges_1984(Q, params):
    """Values at the left and right edge of each cell: (..., n) values give two arrays of (..., n - 4)."""
    (th,) = params
    jump = Q[..., 1:] - Q[..., :-1]
    left, right = jump[..., :-1], jump[..., 1:]
    central = 0.5 * (left + right)
    limit = jnp.where(left * right > 0, th * jnp.minimum(jnp.abs(left), jnp.abs(right)), 0)
    slope = jnp.sign(central) * jnp.minimum(jnp.abs(central), limit)  # Eq. (1.8)
    face = Q[..., 1:-2] + 0.5 * jump[..., 1:-1] - (slope[..., 1:] - slope[..., :-1]) / 6  # Eq. (1.6)

    q = Q[..., 2:-2]
    low, high = face[..., :-1], face[..., 1:]
    flat = (high - q) * (q - low) <= 0
    span, bend = high - low, 6 * (q - 0.5 * (low + high))
    # Eq. (1.10). At most one of the two corrections applies.
    new_low = jnp.where(span * bend > span * span, 3 * q - 2 * high, low)
    new_high = jnp.where(-span * span > span * bend, 3 * q - 2 * low, high)
    return jnp.where(flat, q, new_low), jnp.where(flat, q, new_high)


def _same_sign_minimum(*values):
    """Smallest magnitude, with the common sign. Zero if the signs differ."""
    sign, size = jnp.sign(values[0]), jnp.abs(values[0])
    same = True
    for v in values[1:]:
        same = same & (jnp.sign(v) == sign)
        size = jnp.minimum(size, jnp.abs(v))
    return jnp.where(same, sign * size, 0)


def edges_2008(Q, params):
    """Values at the left and right edge of each cell: (..., n) values give two arrays of (..., n - 4)."""
    (C,) = params
    second = Q[..., 2:] - 2 * Q[..., 1:-1] + Q[..., :-2]  # at cells 1 to n - 2

    # Fourth-order face value, limited where it lies outside its two neighbours.
    a, b = Q[..., 1:-2], Q[..., 2:-1]
    face = 7 / 12 * (a + b) - (Q[..., :-3] + Q[..., 3:]) / 12
    curve = 3 * (a - 2 * face + b)
    limited = 0.5 * (a + b) - _same_sign_minimum(curve, C * second[..., :-1], C * second[..., 1:]) / 6
    face = jnp.where((face - a) * (b - face) < 0, limited, face)

    q = Q[..., 2:-2]
    down, up = face[..., :-1] - q, face[..., 1:] - q
    # At an extremum, scale the parabola so that its curvature stays comparable to the curvature around it.
    extremum = (up * down >= 0) | ((Q[..., 3:-1] - q) * (q - Q[..., 1:-3]) <= 0)
    curve = 6 * (down + up)
    allowed = _same_sign_minimum(curve, C * second[..., :-2], C * second[..., 1:-1], C * second[..., 2:])
    # Round-off guard: a curvature this small is noise, and its ratio would be meaningless.
    noise = 1e2 * float(jnp.finfo(Q.dtype).eps) * jnp.max(jnp.abs(jnp.stack([Q[..., k : Q.shape[-1] - 4 + k] for k in range(5)])), axis=0)
    ratio = jnp.where(jnp.abs(curve) > noise, allowed / jnp.where(curve == 0, 1, curve), 0)
    # Elsewhere, the usual limit: neither edge may be more than twice as far from the average as the other.
    steep_down = jnp.where(jnp.abs(down) >= 2 * jnp.abs(up), -2 * up, down)
    steep_up = jnp.where(jnp.abs(up) >= 2 * jnp.abs(down), -2 * down, up)
    return q + jnp.where(extremum, ratio * down, steep_down), q + jnp.where(extremum, ratio * up, steep_up)


def face_states(W, dtdx, gamma, params, edges):
    """States on both sides of each face at the half step, from primitive values with 3 ghost cells per side.

    For n interior cells the n + 1 faces are returned, as (left state, right state). With dtdx = 0 there is no tracing.

    The parabola is averaged over the part of the cell that each wave sweeps in one step. The fastest wave gives the
    reference state, and the other waves correct it through their characteristic projection. Waves that move away from
    the face are dropped, as in `plm.face_states`.
    """
    low, high = edges(W, params)
    W = W[:, 2:-2]
    if isinstance(dtdx, int) and dtdx == 0:
        right_face, left_face = keep_positive(high, W), keep_positive(low, W)
        return right_face[:, :-1], left_face[:, 1:]

    rho, u, p = W
    c = sound_speed(W, gamma)
    span, bend = high - low, 6 * (W - 0.5 * (low + high))

    def swept_right(speed):
        """Average over the distance `speed` * dt next to the right face. Eq. (1.12) of the 1984 paper."""
        s = dtdx * jnp.maximum(speed, 0)
        return high - 0.5 * s * (span - (1 - 2 / 3 * s) * bend)

    def swept_left(speed):
        s = dtdx * jnp.maximum(-speed, 0)
        return low + 0.5 * s * (span + (1 - 2 / 3 * s) * bend)

    def correct(reference, slow, middle, sign):
        """Subtract the projections of (reference - average) on the slower waves. sign is +1 for the right face."""
        d_slow, d_mid = reference - slow, reference - middle
        acoustic = 0.5 * (d_slow[2] / (c * c) - sign * rho * d_slow[1] / c)  # density carried by the slow acoustic wave
        entropy = d_mid[0] - d_mid[2] / (c * c)
        return reference - jnp.stack([acoustic + entropy, -sign * acoustic * c / rho, acoustic * c * c])

    fast = swept_right(u + c)
    slow = jnp.where(u - c > 0, swept_right(u - c), fast)
    middle = jnp.where(u > 0, swept_right(u), fast)
    right_face = correct(fast, slow, middle, 1)

    fast = swept_left(u - c)
    slow = jnp.where(u + c < 0, swept_left(u + c), fast)
    middle = jnp.where(u < 0, swept_left(u), fast)
    left_face = correct(fast, slow, middle, -1)

    right_face, left_face = keep_positive(right_face, W), keep_positive(left_face, W)
    return right_face[:, :-1], left_face[:, 1:]
