"""Other fifth-order reconstructions on the five cells of WENO5: WENO-Z, TENO5, MP5 and MPWENO5.

Each function has the interface of `weno.weno5`: cells a to e run from upwind to downwind, and the result is the value at the
right face of cell c. All of them reduce to the same linear fifth-order formula where the flow is smooth, so they differ
only in how they leave it.

Sources
  WENO-Z   Borges, Carmona, Costa & Don 2008, JCP 227:3191. Global indicator tau = |b0 - b2| and power 2, the choice that keeps
           fifth order at critical points.
  TENO5    Fu, Hu & Adams 2016, JCP 305:333, in the form restated by Peng et al. 2020, arXiv 2003.09145, Eqs. (7)-(15): C = 1, power 6,
           eps = 1e-6, and a cutoff that "requires tuning for different cases, typically 1e-6". We do not tune it.
  MP5      Suresh & Huynh 1997, JCP 136:83, in the form restated in arXiv 2012.09905, Eqs. (8)-(23), alpha = 4. The linear value, limited
           to bounds that allow smooth extrema.
  MPWENO5  Balsara & Shu 2000, JCP 160:405. The WENO5 value, limited to the same bounds.

Every weight is computed from ratios that lie in [0, 1], so nothing over- or underflows in float32.
"""

import jax.numpy as jnp
from jax import lax

from .weno import weno5

Z_DEFAULTS = (1e-40,)  # eps
TENO_DEFAULTS = (1e-6, 1e-6)  # eps, cutoff
MP_DEFAULTS = (4.0,)  # alpha
MPWENO_DEFAULTS = (1e-6, 2.0)  # eps, alpha


def candidates(a, b, c, d, e):
    """The three third-order candidate values, with linear weights 1/10, 6/10 and 3/10."""
    return (2 * a - 7 * b + 11 * c) / 6, (-b + 5 * c + 2 * d) / 6, (2 * c + 5 * d - e) / 6


def smoothness(a, b, c, d, e):
    """Smoothness indicators of Jiang & Shu (1996)."""
    return (
        13 / 12 * (a - 2 * b + c) ** 2 + 0.25 * (a - 4 * b + 3 * c) ** 2,
        13 / 12 * (b - 2 * c + d) ** 2 + 0.25 * (b - d) ** 2,
        13 / 12 * (c - 2 * d + e) ** 2 + 0.25 * (3 * c - 4 * d + e) ** 2,
    )


def _indicators(a, b, c, d, e, eps):
    """Indicators plus eps, the smallest of them, and tau = |b0 - b2|. eps is at least the smallest normal number."""
    s = smoothness(a, b, c, d, e)
    tau = jnp.abs(s[0] - s[2])
    s = [v + jnp.maximum(eps, float(jnp.finfo(c.dtype).tiny)) for v in s]
    return s, jnp.minimum(jnp.minimum(s[0], s[1]), s[2]), tau


def weno5z(a, b, c, d, e, eps):
    """Weights d_k (1 + (tau / s_k)^2), multiplied by (s_min / (s_min + tau))^2, which cancels in the ratio."""
    s, s_min, tau = _indicators(a, b, c, d, e, eps)
    total = s_min + tau
    x, y = (s_min / total) ** 2, tau / total
    w = [k * (x + (y * (s_min / v)) ** 2) for k, v in zip((1, 6, 3), s)]
    q = candidates(a, b, c, d, e)
    return (w[0] * q[0] + w[1] * q[1] + w[2] * q[2]) / (w[0] + w[1] + w[2])


def teno5(a, b, c, d, e, eps, cutoff):
    """Stencils whose share of g_k = (1 + tau / s_k)^6 falls below the cutoff are dropped, the others keep linear weights.

    The result jumps when a stencil is dropped, so its derivative is that of the chosen stencils and misses the jump.
    """
    s, s_min, tau = _indicators(a, b, c, d, e, eps)
    x, y = s_min / (s_min + tau), tau / (s_min + tau)
    g = [(x + y * (s_min / v)) ** 6 for v in s]  # divided by the largest one
    total = g[0] + g[1] + g[2]
    w = [k * jnp.where(v < cutoff * total, 0, 1) for k, v in zip((1, 6, 3), g)]
    q = candidates(a, b, c, d, e)
    return (w[0] * q[0] + w[1] * q[1] + w[2] * q[2]) / (w[0] + w[1] + w[2])


def minmod(*values):
    """The value closest to zero if all have the same sign, otherwise zero."""
    small, large = values[0], values[0]
    for v in values[1:]:
        small, large = jnp.minimum(small, v), jnp.maximum(large, v)
    return jnp.where(small > 0, small, jnp.where(large < 0, large, 0))


def _bounded(value, a, b, c, d, e, alpha):
    """Move `value` into the monotonicity-preserving bounds of Suresh & Huynh, unless it already is monotone.

    With the curvature measure M4 and the factor 4/3 in the "large curvature" bound. Balsara & Shu use a wider curvature
    measure, M4X, which needs seven cells. We keep five, so our MPWENO5 differs from theirs there. The published test for
    "already monotone" compares with a tiny positive number (1e-10 or 1e-20). We use zero, which does not depend on units.
    """
    monotone = c + minmod(d - c, alpha * (c - b))
    here, left, right = b - 2 * c + d, a - 2 * b + c, c - 2 * d + e
    curve_right = minmod(4 * here - right, 4 * right - here, here, right)
    curve_left = minmod(4 * here - left, 4 * left - here, here, left)
    upper = c + alpha * (c - b)
    median = 0.5 * (c + d) - 0.5 * curve_right
    large = c + 0.5 * (c - b) + 4 / 3 * curve_left
    low = jnp.maximum(jnp.minimum(jnp.minimum(c, d), median), jnp.minimum(jnp.minimum(c, upper), large))
    high = jnp.minimum(jnp.maximum(jnp.maximum(c, d), median), jnp.maximum(jnp.maximum(c, upper), large))
    return jnp.where((value - c) * (value - monotone) <= 0, value, value + minmod(low - value, high - value))


def mp5(a, b, c, d, e, alpha):
    linear = (2 * a - 13 * b + 47 * c + 27 * d - 3 * e) / 60
    return _bounded(linear, a, b, c, d, e, alpha)


def mpweno5(a, b, c, d, e, eps, alpha):
    return _bounded(weno5(a, b, c, d, e, eps), a, b, c, d, e, alpha)
