"""Exact solution of the Riemann problem for an ideal gas (Toro, "Riemann Solvers and Numerical Methods", chapter 4).

States are primitive triples (rho, u, p). Profiles are functions of xi = (x - x0)/t.
"""
from typing import NamedTuple

import numpy as np
from scipy.optimize import brentq

# Gauss-Legendre rule for cells inside a fan. There rho, m and E are powers of the sound speed, which is linear in xi, with
# exponents of at least 2/(gamma-1). For gamma 7/5 and 5/3 they are polynomials of degree 7 and 5, which 4 points integrate
# exactly. The other points cover non-integer powers when one cell holds a whole near-vacuum fan.
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(32)


class Waves(NamedTuple):
    """Wave speeds. A shock has head == tail; a fan has its outer edge at the head and its inner edge at the tail."""

    left_head: float
    left_tail: float
    contact: float
    right_tail: float
    right_head: float
    left_is_shock: bool
    right_is_shock: bool


def _state(state):
    rho, u, p = (float(v) for v in state)
    if not (np.isfinite([rho, u, p]).all() and rho > 0 and p > 0):
        raise ValueError(f"density and pressure must be positive and finite, got {state}")
    return rho, u, p


def _velocity_change(p, state, gamma):
    """|u* - u_K| across the wave that joins `state` to pressure p, signed positive for a shock."""
    rho, _, pk = state
    if p > pk:
        return (p - pk) * np.sqrt(2 / (rho * ((gamma + 1) * p + (gamma - 1) * pk)))
    a = np.sqrt(gamma * pk / rho)
    return 2 * a / (gamma - 1) * np.expm1((gamma - 1) / (2 * gamma) * np.log(p / pk))


def star_state(left, right, gamma):
    """Pressure and velocity between the two nonlinear waves. Raises ValueError if a vacuum forms."""
    left, right = _state(left), _state(right)
    (rl, ul, pl), (rr, ur, pr) = left, right
    al, ar = np.sqrt(gamma * pl / rl), np.sqrt(gamma * pr / rr)
    limit = 2 * (al + ar) / (gamma - 1)
    room = limit - (ur - ul)
    # Within round-off of the limit the sign of `room` means nothing, and neither would p*.
    if room <= 8 * np.finfo(float).eps * (limit + abs(ul) + abs(ur)):
        raise ValueError("the states separate fast enough to form a vacuum")
    # Two-rarefaction pressure. It is exact when both waves are fans and an upper bound otherwise, because a shock needs
    # more velocity change than an isentropic compression to reach the same pressure.
    z = (gamma - 1) / (2 * gamma)
    scale = max(pl, pr)
    log_two_fans = np.log(scale) + np.log(
        (gamma - 1) / 2 * room / (al * (scale / pl) ** z + ar * (scale / pr) ** z)
    ) / z
    if log_two_fans <= np.log(min(pl, pr)):
        p = float(np.exp(log_two_fans))
    else:
        def mismatch(log_p):
            q = np.exp(log_p)
            return _velocity_change(q, left, gamma) + _velocity_change(q, right, gamma) + (ur - ul)

        high = log_two_fans + 1e-9
        low = np.log(min(pl, pr)) - 1e-9
        p = float(np.exp(brentq(mismatch, low, high, xtol=1e-15, rtol=1e-15, maxiter=500)))
    u = 0.5 * (ul + ur) + 0.5 * (_velocity_change(p, right, gamma) - _velocity_change(p, left, gamma))
    return p, float(u)


def star_densities(left, right, gamma):
    """Densities on the left and right of the contact."""
    p, _ = star_state(left, right, gamma)
    return tuple(_star_density(p, _state(s), gamma) for s in (left, right))


def _star_density(p, state, gamma):
    rho, _, pk = state
    if p > pk:
        g = (gamma - 1) / (gamma + 1)
        return rho * (p / pk + g) / (g * p / pk + 1)
    return rho * (p / pk) ** (1 / gamma)


def waves(left, right, gamma):
    """Speeds of all waves, as a `Waves` tuple."""
    left, right = _state(left), _state(right)
    p, u = star_state(left, right, gamma)
    edges = []
    for state, sign in ((left, -1), (right, 1)):
        rho, uk, pk = state
        a = np.sqrt(gamma * pk / rho)
        if p > pk:
            head = tail = uk + sign * a * np.sqrt(1 + (gamma + 1) / (2 * gamma) * (p / pk - 1))
        else:
            head = uk + sign * a
            tail = u + sign * np.sqrt(gamma * p / _star_density(p, state, gamma))
        edges.append((float(head), float(tail), p > pk))
    (lh, lt, ls), (rh, rt, rs) = edges
    return Waves(lh, lt, u, rt, rh, ls, rs)


def _fan(state, sign, gamma, xi):
    """Primitive state inside the left (sign -1) or right (sign +1) fan."""
    rho, u, p = state
    a = np.sqrt(gamma * p / rho)
    c = np.maximum(2 * a / (gamma + 1) + sign * (gamma - 1) / (gamma + 1) * (xi - u), 0.0)
    ratio = c / a
    return np.stack([rho * ratio ** (2 / (gamma - 1)), xi - sign * c, p * ratio ** (2 * gamma / (gamma - 1))])


def sample(left, right, gamma, xi):
    """Primitive state at each xi = (x - x0)/t, shape (3, ...). A point exactly on a jump takes the state to its right."""
    left, right = _state(left), _state(right)
    xi = np.asarray(xi, dtype=np.float64)
    p, u = star_state(left, right, gamma)
    w = waves(left, right, gamma)
    full = lambda s: np.stack([np.full_like(xi, v) for v in s])
    out = full(right)
    out = np.where(xi < w.right_head, _fan(right, 1, gamma, xi), out)
    out = np.where(xi < w.right_tail, full((_star_density(p, right, gamma), u, p)), out)
    out = np.where(xi < w.contact, full((_star_density(p, left, gamma), u, p)), out)
    out = np.where(xi < w.left_tail, _fan(left, -1, gamma, xi), out)
    return np.where(xi < w.left_head, full(left), out)


def _conserved(w, gamma):
    rho, u, p = w
    return np.stack([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])


def cell_averages(left, right, gamma, faces, x0, t):
    """Exact averages of (rho, m, E) over the cells between `faces`, shape (3, n).

    Each cell is split at every wave edge, so no quadrature ever spans a jump or a kink.
    """
    if t < 0:
        raise ValueError("time must not be negative")
    left, right = _state(left), _state(right)
    faces = np.asarray(faces, dtype=np.float64)
    a, b = faces[:-1], faces[1:]
    if not np.all(b > a):
        raise ValueError("faces must increase")
    p, u = star_state(left, right, gamma)
    w = waves(left, right, gamma)
    edges = [-np.inf] + [x0 + s * t for s in w[:5]] + [np.inf]
    pieces = (left, (left, -1), (_star_density(p, left, gamma), u, p), (_star_density(p, right, gamma), u, p), (right, 1), right)
    total = np.zeros((3, a.size))
    for lo, hi, piece in zip(edges[:-1], edges[1:], pieces):
        start, stop = np.maximum(a, lo), np.minimum(b, hi)
        inside = stop > start
        if not inside.any():
            continue
        start, stop = start[inside], stop[inside]
        fraction = (stop - start) / (b - a)[inside]
        if len(piece) == 3:
            mean = _conserved(np.asarray(piece), gamma)[:, None]
        else:
            x = 0.5 * (start + stop)[:, None] + 0.5 * (stop - start)[:, None] * _NODES
            mean = _conserved(_fan(*piece, gamma, (x - x0) / t), gamma) @ (0.5 * _WEIGHTS)
        total[:, inside] += mean * fraction
    return total
