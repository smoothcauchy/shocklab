"""Approximate Riemann solvers: local Lax-Friedrichs, HLL and HLLC.

Sources: Rusanov 1961; Harten, Lax & van Leer 1983; Toro, Spruce & Speares 1994. The forms used were checked against
Toro's 2010 Malaga lecture slides "HLL/HLLC" (slide 11 for LLF, slide 21 for HLLC). Wave speeds: Batten, Clarke, Lambert & Causon 1997.
"""

import jax.numpy as jnp

from ..euler import cons, flux, sound_speed


def llf(WL, WR, gamma):
    """Local Lax-Friedrichs (Rusanov) flux with speed max(|u| + c) of the two states."""
    speed = jnp.maximum(
        jnp.abs(WL[1]) + sound_speed(WL, gamma), jnp.abs(WR[1]) + sound_speed(WR, gamma)
    )
    return 0.5 * (flux(WL, gamma) + flux(WR, gamma) - speed * (cons(WR, gamma) - cons(WL, gamma)))


def wave_speeds(WL, WR, gamma):
    """Outer wave speeds of Batten et al. 1997, Eq. (13): the slowest of u - c on the left and in the Roe average, and the mirror image.

    The left speed is always below both uL and the right speed, so the waves cannot cross. That is why these speeds are used: an
    estimate from a linearised star pressure, used here before, puts it far too low when two streams collide. From about
    Mach 1.8 each the waves crossed, and HLLC returned a one-sided flux for a symmetric collision. The Roe sound speed is written
    without the total enthalpy, which would lose digits in cold flow:
        c^2 = weighted mean of cL^2, cR^2 + (gamma - 1) / 2 * wL wR (uR - uL)^2,   weights sqrt(rho) / sum of sqrt(rho).
    """
    (rhoL, uL, _), (rhoR, uR, _) = WL, WR
    cL, cR = sound_speed(WL, gamma), sound_speed(WR, gamma)
    rootL, rootR = jnp.sqrt(rhoL), jnp.sqrt(rhoR)
    wL, wR = rootL / (rootL + rootR), rootR / (rootL + rootR)  # 1 - wL would lose digits when one side is much denser
    u = wL * uL + wR * uR
    c = jnp.sqrt(wL * cL * cL + wR * cR * cR + 0.5 * (gamma - 1) * wL * wR * (uR - uL) ** 2)
    return jnp.minimum(uL - cL, u - c), jnp.maximum(uR + cR, u + c)


def hll(WL, WR, gamma):
    """Two-wave flux. Clipping the speeds at zero covers both supersonic cases."""
    sL, sR = wave_speeds(WL, WR, gamma)
    sL, sR = jnp.minimum(sL, 0), jnp.maximum(sR, 0)
    jump = cons(WR, gamma) - cons(WL, gamma)
    return (sR * flux(WL, gamma) - sL * flux(WR, gamma) + sL * sR * jump) / (sR - sL)


def hllc(WL, WR, gamma):
    """Three-wave flux with the contact restored.

    Variant: the contact speed s is the one that gives equal pressure on its two sides (Batten et al. 1997), not the
    linearised velocity of slide 25. The star flux is written as s U* + p* (0, 1, s), which equals the slides'
    F + S (U* - U) but is exact for a contact at rest and loses fewer digits at high Mach number.
    """
    sL, sR = wave_speeds(WL, WR, gamma)
    (rhoL, uL, pL), (rhoR, uR, pR) = WL, WR
    mL, mR = rhoL * (sL - uL), rhoR * (sR - uR)  # mL < 0 < mR always, so the next division is safe
    s = (pR - pL + mL * uL - mR * uR) / (mL - mR)

    # Everything below is needed only on the side of the contact that contains x/t = 0.
    left = s >= 0
    W = jnp.where(left, WL, WR)
    rho, u, p = W
    speed, mass = jnp.where(left, sL, sR), jnp.where(left, mL, mR)
    supersonic = jnp.where(left, sL >= 0, sR <= 0)

    gap = speed - s
    scale = 1 / jnp.where(gap == 0, 1, gap)
    p_star = p + mass * (s - u)
    rho_star = mass * scale
    E_star = ((speed - u) * cons(W, gamma)[2] + (s - u) * (mass * s + p)) * scale
    star = jnp.stack([rho_star * s, rho_star * s * s + p_star, s * (E_star + p_star)])
    return jnp.where(supersonic, flux(W, gamma), star)
