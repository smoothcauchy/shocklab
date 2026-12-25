"""Exact Riemann solver as a flux function (Godunov 1959), written for JAX in either precision.

This is the solver-side version. The reference solution used to measure errors lives in shocklab.exact and is
independent of this file.

The star pressure solves fL(p) + fR(p) + uR - uL = 0, where fK is the velocity change across wave K:
    rarefaction  2 cK / (gamma - 1) * ((p / pK)^z - 1),   z = (gamma - 1) / (2 gamma)
    shock        (p - pK) / sqrt(rhoK ((gamma + 1) p + (gamma - 1) pK) / 2)     (Rankine-Hugoniot)

Newton iteration runs on q = p^z instead of p. Rarefactions are then exactly linear and shocks grow like q^(1/2z), so
the iteration converges from above without safeguards. The start is the smaller of two upper bounds:
  - the two-rarefaction root (an upper bound for gamma <= 5/3: Guermond & Popov 2016);
  - a two-shock bound: for p above P = max(pL, pR) and p* > P, fK(p) >= (p - P) / sqrt(p gamma rhoK), and solving
    with equality is a quadratic in sqrt(p).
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
    half = 0.5 * jnp.maximum(-du, 0) / (1 / jnp.sqrt(gamma * rhoL) + 1 / jnp.sqrt(gamma * rhoR))
    p_shocks = (half + jnp.sqrt(half * half + jnp.maximum(pL, pR))) ** 2
    q = jnp.maximum(jnp.minimum(q_rarefactions, p_shocks**z), 0)  # zero means vacuum

    for _ in range(NEWTON_STEPS):
        (fL, dL), (fR, dR) = _wave(WL, cL, q, gamma), _wave(WR, cR, q, gamma)
        q = jnp.maximum(q - (fL + fR + du) / (dL + dR), 0)
    fL, fR = _wave(WL, cL, q, gamma)[0], _wave(WR, cR, q, gamma)[0]
    return q ** (1 / z), uL - fL, uR + fR


def _sample_left(rho, u, p, p_star, u_star, gamma):
    """State at x/t = 0, given that x/t = 0 lies left of the contact. The right side uses this with u negated."""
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
    vacuum = p_star <= 0
    left = _sample_left(*WL, p_star, jnp.where(vacuum, uL_star, contact), gamma)
    mirrored = _sample_left(WR[0], -WR[1], WR[2], p_star, -jnp.where(vacuum, uR_star, contact), gamma)
    right = jnp.stack([mirrored[0], -mirrored[1], mirrored[2]])
    return flux(jnp.where(contact >= 0, left, right), gamma)
