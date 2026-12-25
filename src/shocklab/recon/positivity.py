"""Positivity-preserving flux limiter after Hu, Adams & Shu 2013 (JCP 242:169, arXiv 1203.1540), called HAS below.

As in HAS Sec. 2.2, the high-order flux F is blended with a first-order Lax-Friedrichs flux F_LF that uses the largest
|u| + c on the grid, their Eq. (12). Where the blend would push a density or pressure below a small floor, a linear
equation gives the largest safe weight on F: density first, then pressure. Pressure is concave in U, their Eq. (6), so
the linear equation is on the safe side. Each face takes the smaller of the weights its two cells ask for. The limiter
acts at every Runge-Kutta stage.

Two deliberate differences from HAS:

1. The test for "would push below". HAS split a cell update into U -+ 2 (dt/dx) F, Eq. (11), and test both halves. That
   is only safe for CFL <= 1/2, Eq. (13), but Greenough & Rider run WENO5 at 0.6. There a half-update is negative even
   in uniform flow above Mach 5, so the limiter fires where nothing is wrong. We use the test of Xiong, Qiu & Xu 2016
   (arXiv 1403.0594), Eqs. (3.12)-(3.14), instead. Start from U_LF, the cell after a pure Lax-Friedrichs step, which is
   positive for CFL <= 1. Add the correction from the left face, from the right face, and from both. If all three states
   are above the floor, then so is any partial blend, and the cell asks for no limiting.
2. The floor. HAS use min(1e-13, initial minimum), which is far below round-off in float32 and depends on units. Here it
   is 2 machine epsilons times the density or total energy of U_LF, about the round-off in the density or pressure of
   the updated cell. For pressure it is also at most a tenth of the pressure of U_LF, so that cold flow, where round-off
   can exceed the pressure, does not switch the limiter on.
"""

import jax.numpy as jnp

from ..euler import flux, max_speed, prim


def keep_positive(face, W):
    """Fall back to the cell value where tracing gives a negative density or pressure. First order there, and the
    update itself is still checked by the time loop. A NaN passes through unchanged."""
    bad = (face[0] <= 0) | (face[2] <= 0)
    return jnp.where(bad, W, face)


def _weight(value, low, floor):
    """Largest t in [0, 1] with (1 - t) * low + t * value >= floor. Its derivative is zero where it is inactive."""
    bad = value < floor
    return jnp.where(bad, (low - floor) / jnp.where(bad, low - value, 1), 1)


def _face_weights(change, U_low, quantity, low, floor):
    """Largest weight per face that keeps quantity(U) above the floor in both neighbouring cells.

    change is dt/dx * (F - F_LF) at every face, and low is quantity(U_low). A smaller value never gives a larger weight,
    so the corner states can be compared before dividing.
    """
    from_left, from_right = change[:, :-1], -change[:, 1:]
    both = quantity(U_low + from_left + from_right)
    at_left = _weight(jnp.minimum(both, quantity(U_low + from_left)), low, floor)
    at_right = _weight(jnp.minimum(both, quantity(U_low + from_right)), low, floor)
    return jnp.concatenate([at_left[:1], jnp.minimum(at_right[:-1], at_left[1:]), at_right[-1:]])


def limit(F, U, dtdx, gamma):
    """Limit the fluxes F at n + 3 faces and return the n + 1 faces of the n interior cells.

    U holds conserved values with 4 ghost cells per side. One extra face per side is needed so that both cells next to a
    boundary face are tested, which keeps periodic runs conservative. Faces that need no limiting are returned bit for
    bit.

    The work is the same whether or not the limiter acts. Skipping it with lax.cond made WENO5 a little faster on the
    CPU but several times slower on a GPU with small grids.
    """
    W = prim(U, gamma)  # on the whole array, as in weno.face_flux, so that the compiler computes it only once
    speed = max_speed(W, gamma)
    physical, U = flux(W, gamma)[:, 2:-2], U[:, 2:-2]
    F_low = 0.5 * (physical[:, 1:] + physical[:, :-1] - speed * (U[:, 1:] - U[:, :-1]))
    U_low = U[:, 1:-1] - dtdx * (F_low[:, 1:] - F_low[:, :-1])  # interior cells and one ghost per side

    rho_low, p_low = U_low[0], prim(U_low, gamma)[2]
    tiny = 2 * float(jnp.finfo(U.dtype).eps)  # a NumPy scalar here would promote float32 to float64
    rho_floor = tiny * rho_low
    p_floor = jnp.minimum(tiny * U_low[2], 0.1 * p_low)
    p_floor = jnp.minimum(p_floor, p_low)  # if round-off makes p_low negative, use F_LF and let the time loop report it

    change = dtdx * (F - F_low)
    t = _face_weights(change, U_low, lambda V: V[0], rho_low, rho_floor)
    t = t * _face_weights(t * change, U_low, lambda V: prim(V, gamma)[2], p_low, p_floor)
    return jnp.where(t < 1, F_low + t * (F - F_low), F)[:, 1:-1]
