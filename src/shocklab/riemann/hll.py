"""Approximate Riemann solvers: local Lax-Friedrichs, HLL and HLLC.

Sources: Rusanov 1961; Harten, Lax & van Leer 1983; Toro, Spruce & Speares 1994. The forms used were checked against
Toro's 2010 Malaga lecture slides "HLL/HLLC" (slide 11 for LLF, slides 21 and 23-25 for HLLC and the wave speeds).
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
    """Outer wave speeds from a linearised star pressure: slides 23-25, with p* floored at zero.

    At p* = pK the speed switches from sonic to shock. The derivative there is that of the sonic branch.
    """
    (rhoL, uL, pL), (rhoR, uR, pR) = WL, WR
    cL, cR = sound_speed(WL, gamma), sound_speed(WR, gamma)
    p_star = 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rhoL + rhoR) * (cL + cR)

    def factor(p):
        excess = p_star / p - 1
        shock = excess > 0
        return jnp.where(shock, jnp.sqrt(1 + (gamma + 1) / (2 * gamma) * jnp.where(shock, excess, 0)), 1)

    return uL - cL * factor(pL), uR + cR * factor(pR)


def hll(WL, WR, gamma):
    """Two-wave flux. Clipping the speeds at zero covers both supersonic cases."""
    sL, sR = wave_speeds(WL, WR, gamma)
    sL, sR = jnp.minimum(sL, 0), jnp.maximum(sR, 0)
    jump = cons(WR, gamma) - cons(WL, gamma)
    return (sR * flux(WL, gamma) - sL * flux(WR, gamma) + sL * sR * jump) / (sR - sL)


def hllc(WL, WR, gamma):
    """Three-wave flux with the contact restored.

    Variant: the contact speed is the one that gives equal pressure on its two sides (Batten et al. 1997), not the
    linearised velocity of slide 25. The star flux is written as s* U* + p* (0, 1, s*), which equals the slides'
    F + S (U* - U) but is exact for a contact at rest and loses fewer digits at high Mach number.
    """
    sL, sR = wave_speeds(WL, WR, gamma)
    (rhoL, uL, pL), (rhoR, uR, pR) = WL, WR
    mL, mR = rhoL * (sL - uL), rhoR * (sR - uR)  # mL < 0 < mR always, so the next division is safe
    s = (pR - pL + mL * uL - mR * uR) / (mL - mR)

    def star_flux(W, speed, mass):
        rho, u, p = W
        gap = speed - s
        rho_star = mass / jnp.where(gap == 0, 1, gap)
        p_star = p + mass * (s - u)
        E_star = rho_star * (p / ((gamma - 1) * rho) + 0.5 * u * u + (s - u) * (s + p / mass))
        return jnp.stack([rho_star * s, rho_star * s * s + p_star, s * (E_star + p_star)])

    left = jnp.where(sL >= 0, flux(WL, gamma), star_flux(WL, sL, mL))
    right = jnp.where(sR <= 0, flux(WR, gamma), star_flux(WR, sR, mR))
    return jnp.where(s >= 0, left, right)
