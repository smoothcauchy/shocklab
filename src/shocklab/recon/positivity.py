"""Positivity-preserving flux limiter after Hu, Adams & Shu 2013 (JCP 242:169, arXiv 1203.1540).

Their cut-off procedure (Sec. 2.2) blends the high-order flux F with a first-order Lax-Friedrichs flux F_LF, Eq. (12):
split the update of a cell into two half-updates, one per face; where a half-update has density or pressure below a
small floor, solve a linear equation for the blend that puts it on the floor; first density, then pressure; each face
takes the smaller of the two factors its neighbours ask for. Pressure is concave in U (Eq. 6), so this is sufficient.

Two deliberate differences from the paper:

1. The split. The paper uses U -+ 2 (dt/dx) F, Eq. (11), which is only safe for CFL <= 1/2, Eq. (13). Greenough & Rider run
   WENO5 at CFL 0.6. There, Eq. (11) gives a negative density even in uniform flow once the Mach number exceeds 5, so the
   limiter would switch on where nothing is wrong. We split around the first-order update instead:
       U_new = (U+ + U-) / 2,   U+- = U_LF -+ 2 (dt/dx) (F - F_LF)   at the right/left face,
   where U_LF is the cell after a pure Lax-Friedrichs step. It is positive for CFL <= 1. This is the constraint used by
   Xiong, Qiu & Xu 2016 (arXiv 1403.0594), but applied at every Runge-Kutta stage as Hu et al. do.
2. The floor. The paper uses min(1e-13, initial minimum). That is far below round-off in float32, and it depends on units.
   Here it is 8 machine epsilons times the density or total energy of U_LF, and never more than U_LF's own value.
"""

import jax.numpy as jnp

from ..euler import cons, flux, max_speed, prim


def _blend(value, safe, floor):
    """Largest t in [0, 1] with (1 - t) * safe + t * value >= floor. The derivative is zero where it is inactive."""
    low = value < floor
    return jnp.where(low, (safe - floor) / jnp.where(low, safe - value, 1), 1)


def limit(F, U, dtdx, gamma):
    """Limit the fluxes F at n + 1 faces. U holds conserved values with 3 ghost cells per side.

    Faces that need no limiting are returned bit for bit.
    """
    U = U[:, 1:-1]
    W = prim(U, gamma)
    physical = flux(W, gamma)
    speed = max_speed(W, gamma)
    F_low = 0.5 * (physical[:, 1:] + physical[:, :-1] - speed * (U[:, 1:] - U[:, :-1]))
    U_low = U[:, 1:-1] - dtdx * (F_low[:, 1:] - F_low[:, :-1])
    F_low = F_low[:, 1:-1]

    rho_low, p_low = U_low[0], prim(U_low, gamma)[2]
    tiny = 8 * float(jnp.finfo(U.dtype).eps)  # a NumPy scalar here would promote float32 to float64
    rho_floor = tiny * rho_low
    p_floor = jnp.minimum(tiny * U_low[2], p_low)

    left, right = slice(None, -1), slice(1, None)  # the cells on either side of each face
    change = 2 * dtdx * (F - F_low)

    def factor(pick, safe, floor, change):
        from_left = _blend(pick(U_low[:, left] - change), safe[left], floor[left])
        from_right = _blend(pick(U_low[:, right] + change), safe[right], floor[right])
        return jnp.minimum(from_left, from_right)

    t = factor(lambda V: V[0], rho_low, rho_floor, change)
    t = t * factor(lambda V: prim(V, gamma)[2], p_low, p_floor, t * change)
    return jnp.where(t < 1, F_low + t * (F - F_low), F)
