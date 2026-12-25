"""Exact Riemann solver as a flux function (Godunov 1959), written for JAX in either precision.

This is the solver-side version. The reference solution used to measure errors lives in shocklab.exact and is
independent of this file.

The star pressure solves fL(p) + fR(p) + uR - uL = 0, where fK is the velocity change across wave K:
    rarefaction  2 cK / (gamma - 1) * ((p / pK)^z - 1),   z = (gamma - 1) / (2 gamma)
    shock        (p - pK) / sqrt(rhoK ((gamma + 1) p + (gamma - 1) pK) / 2)     (Rankine-Hugoniot)

Newton iteration runs on q = p^z instead of p. Rarefactions are then exactly linear and shocks grow like q^(1/2z), so
the iteration converges from above without safeguards. The start is the smallest of these upper bounds on p*:
  - the two-rarefaction root (an upper bound for gamma <= 5/3: Guermond & Popov 2016);
  - three bounds from fK(p) >= (p - a) / sqrt(p gamma rhoK) for any a >= pK, which follows from the shock formula.
    Solving "sum of these = D" is a quadratic in sqrt(p). Either use both waves with a = max(pL, pR) and D = uL - uR, or
    use one wave with a = pK and let the other expand fully into vacuum, D = uL - uR + 2 c_other / (gamma - 1).
The one-wave bounds matter when p* is far below both pressures. With them, five steps gave p* to 1e-8 or better on
400,000 random states for each of gamma = 1.1, 1.4 and 5/3, with pressure ratios up to 1e12 and Mach numbers up to 100.
"""

import jax.numpy as jnp

from ..euler import flux, sound_speed

NEWTON_STEPS = 5


def _wave(W, c, q, gamma):
    """Velocity change fK and its derivative with respect to q. The branches agree to second order at p = pK."""
    rho, _, pK = W
    z = (gamma - 1) / (2 * gamma)
    qK = pK**z
    a = 2 * c / (gamma - 1)
    p = q ** (1 / z)
    shock = p > pK
    # sqrt(...) is evaluated at p >= pK only, so it never vanishes, even when q = 0.
    ps = jnp.where(shock, p, pK)
    stiff = 0.5 * rho * ((gamma + 1) * ps + (gamma - 1) * pK)
    root = jnp.sqrt(stiff)
    f_shock = (ps - pK) / root
    slope = (1 - 0.25 * rho * (gamma + 1) * (ps - pK) / stiff) / root
    df_shock = slope * ps / (z * jnp.where(shock, q, qK))
    return jnp.where(shock, f_shock, a * (q / qK - 1)), jnp.where(shock, df_shock, a / qK)


def star_state(WL, WR, gamma):
    """Star pressure, and the gas velocity behind each wave. The two velocities differ only if a vacuum forms."""
    (rhoL, uL, pL), (rhoR, uR, pR) = WL, WR
    cL, cR = sound_speed(WL, gamma), sound_speed(WR, gamma)
    z = (gamma - 1) / (2 * gamma)
    du = uR - uL

    q_rarefactions = (cL + cR - 0.5 * (gamma - 1) * du) / (cL / pL**z + cR / pR**z)

    def bound(D, impedance, a):
        """Root p of (p - a) / sqrt(p) = D * impedance, with D clipped at zero."""
        half = 0.5 * impedance * jnp.maximum(D, 0)
        return (half + jnp.sqrt(half * half + a)) ** 2

    zL, zR = jnp.sqrt(gamma * rhoL), jnp.sqrt(gamma * rhoR)
    p_max = bound(-du, zL * zR / (zL + zR), jnp.maximum(pL, pR))
    p_max = jnp.minimum(p_max, bound(2 * cR / (gamma - 1) - du, zL, pL))
    p_max = jnp.minimum(p_max, bound(2 * cL / (gamma - 1) - du, zR, pR))
    q = jnp.maximum(jnp.minimum(q_rarefactions, p_max**z), 0)  # zero means vacuum

    for _ in range(NEWTON_STEPS):
        (fL, dL), (fR, dR) = _wave(WL, cL, q, gamma), _wave(WR, cR, q, gamma)
        q = jnp.maximum(q - (fL + fR + du) / (dL + dR), 0)
    fL, fR = _wave(WL, cL, q, gamma)[0], _wave(WR, cR, q, gamma)[0]
    return q ** (1 / z), uL - fL, uR + fR


def _sample_left(rho, u, p, p_star, u_star, gamma):
    """State at x/t = 0, given that x/t = 0 lies left of the contact. The right side is its mirror image."""
    c = jnp.sqrt(gamma * p / rho)
    ratio = p_star / p
    shock = ratio > 1
    beta = (gamma - 1) / (gamma + 1)

    z = (gamma - 1) / (2 * gamma)
    speed = u - c * jnp.sqrt((gamma + 1) / (2 * gamma) * jnp.where(shock, ratio, 1) + z)
    head, tail = u - c, u_star - c * ratio**z
    rho_star = jnp.where(shock, rho * (ratio + beta) / (beta * ratio + 1), rho * ratio ** (1 / gamma))

    c_fan = jnp.maximum(2 / (gamma + 1) * c + beta * u, 0)  # equals u inside a fan at x/t = 0
    x = c_fan / c
    fan = jnp.stack([rho * x ** (2 / (gamma - 1)), c_fan, p * x ** (2 * gamma / (gamma - 1))])

    ahead = jnp.where(shock, speed >= 0, head >= 0)
    in_fan = ~shock & (tail > 0)
    star = jnp.stack([rho_star, u_star, p_star])
    return jnp.where(ahead, jnp.stack([rho, u, p]), jnp.where(in_fan, fan, star))


def exact(WL, WR, gamma):
    """Godunov flux: the physical flux of the exact Riemann solution at x/t = 0. A vacuum there gives zero flux."""
    p_star, uL_star, uR_star = star_state(WL, WR, gamma)
    contact = 0.5 * (uL_star + uR_star)
    left = contact >= 0
    u_star = jnp.where(p_star > 0, contact, jnp.where(left, uL_star, uR_star))
    mirror = jnp.where(left, 1, -1)

    rho, u, p = jnp.where(left, WL, WR)
    rho, u, p = _sample_left(rho, mirror * u, p, p_star, mirror * u_star, gamma)
    return flux(jnp.stack([rho, mirror * u, p]), gamma)
