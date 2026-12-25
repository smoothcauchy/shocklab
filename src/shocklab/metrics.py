"""Error measures of docs/PROTOCOL.md, section 1. NumPy, float64. A NaN in the input gives a NaN error, never a dropped cell."""
import numpy as np

from .exact.riemann import waves
from .problems import WaveJump


def _pair(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} and {b.shape}")
    return a, b


def E1(rho, ref):
    """sum|rho - ref| / sum(ref), both as cell averages. The primary measure."""
    rho, ref = _pair(rho, ref)
    return float(np.sum(np.abs(rho - ref)) / np.sum(ref))


def E_GR(rho, exact_at_centres):
    """mean(|rho - exact| / exact), with the exact solution sampled at cell centres (Greenough & Rider 2004)."""
    rho, exact = _pair(rho, exact_at_centres)
    return float(np.mean(np.abs(rho - exact) / exact))


def shock_position(rho, faces, behind, ahead, direction=1):
    """Where density crosses the geometric mean of its two sides, log-interpolated between cell centres.

    `behind` and `ahead` are the exact densities on the two sides, `direction` is +1 for a shock that moves right. The crossing
    nearest the undisturbed gas counts, because a contact can cross the same density. Raises ValueError if there is no
    crossing, or if it lies within two cells of the boundary, where the measurement is invalid.
    """
    rho, faces = np.asarray(rho, dtype=np.float64), np.asarray(faces, dtype=np.float64)
    if rho.shape != (faces.size - 1,) or direction not in (1, -1):
        raise ValueError("need one density per cell, and direction +1 or -1")
    if not (np.isfinite(rho).all() and np.all(rho > 0)):
        raise ValueError("density is not finite and positive")
    if not behind > ahead > 0:
        raise ValueError("a shock compresses: need behind > ahead > 0")
    centres = 0.5 * (faces[1:] + faces[:-1])
    if direction < 0:
        rho, centres = rho[::-1], centres[::-1]
    middle = np.sqrt(behind * ahead)
    above = np.flatnonzero(rho > middle)
    if above.size == 0:
        raise ValueError("density never crosses the shock")
    i = above[-1]
    if i + 1 >= rho.size:
        raise ValueError("invalid: the shock has reached the boundary")
    part = np.log(rho[i] / middle) / np.log(rho[i] / rho[i + 1])
    x = centres[i] + part * (centres[i + 1] - centres[i])
    if x <= faces[2] or x >= faces[-3]:
        raise ValueError("invalid: the shock is within two cells of the boundary")
    return float(x)


def x_shock(rho, faces, left, right, gamma, x0, t, side="right"):
    """|shock-position error| / distance travelled, for a shock of the Riemann problem (left, right)."""
    w = waves(left, right, gamma)
    speed, is_shock, ahead, direction = {
        "right": (w.right_head, w.right_is_shock, right, 1),
        "left": (w.left_head, w.left_is_shock, left, -1),
    }[side]
    if not is_shock:
        raise ValueError(f"the {side} wave is not a shock")
    # Mass conservation across the shock gives the density behind it.
    behind = ahead[0] * (speed - ahead[1]) / (speed - w.contact)
    x = shock_position(rho, faces, behind, ahead[0], direction)
    return abs(x - x0 - speed * t) / abs(speed * t)


def region_windows(left, right, gamma):
    """Windows in xi = (x - x0)/t around every wave, as {name: (low, high)}.

    The half-width is 10% of the shock-to-contact distance. With two shocks, each uses its own distance and the contact uses
    the shorter one. Without a shock the protocol defines no width, so this raises ValueError.
    """
    w = waves(left, right, gamma)
    distance = {}
    if w.left_is_shock:
        distance["left"] = w.contact - w.left_head
    if w.right_is_shock:
        distance["right"] = w.right_head - w.contact
    if not distance:
        raise ValueError("no shock, so the protocol defines no window width")
    shortest = min(distance.values())
    out = {"contact": (w.contact - 0.1 * shortest, w.contact + 0.1 * shortest)}
    for side, head, tail in (("left", w.left_head, w.left_tail), ("right", w.right_head, w.right_tail)):
        half = 0.1 * distance.get(side, shortest)
        kind = "shock" if side in distance else "fan"
        out[f"{kind}_{side}"] = (min(head, tail) - half, max(head, tail) + half)
    return out


def E_region(rho, ref, faces, window, x0, t):
    """E1 inside a window fixed in (x - x0)/t. A cell cut by the window edge counts by the part of it that is inside."""
    rho, ref = _pair(rho, ref)
    faces = np.asarray(faces, dtype=np.float64)
    low, high = x0 + window[0] * t, x0 + window[1] * t
    inside = np.clip(np.minimum(faces[1:], high) - np.maximum(faces[:-1], low), 0, None)
    if not inside.any():
        raise ValueError("the window lies outside the domain")
    return float(np.sum(inside * np.abs(rho - ref)) / np.sum(inside * ref))


def overshoot(rho, exact):
    """Largest excess beyond the range of the exact solution, on either side, divided by that range."""
    rho, exact = np.asarray(rho, dtype=np.float64), np.asarray(exact, dtype=np.float64)
    low, high = exact.min(), exact.max()
    if not high > low:
        raise ValueError("the exact solution is constant, so its range is zero")
    # np.max of an array, unlike the builtin max, keeps a NaN.
    return float(np.max([0.0, rho.max() - high, low - rho.min()]) / (high - low))


def conservation_drift(start, end, dx, inflow=(0.0, 0.0, 0.0)):
    """Relative drift of total mass, momentum and energy, as an array of three.

    `inflow` is the time integral of (flux at the left boundary - flux at the right boundary). Total momentum can vanish, so
    its drift is relative to sqrt(2 * mass * energy), the largest momentum that much mass and energy can carry.
    """
    start, end = _pair(start, end)
    before, after = start.sum(axis=1) * dx, end.sum(axis=1) * dx
    scale = np.array([before[0], np.sqrt(2 * before[0] * before[2]), before[2]])
    return np.abs(after - before - np.asarray(inflow, dtype=np.float64)) / scale


def observed_order(errors, refinement=2.0):
    """Convergence rate on every refinement. A rate needs at least three grids."""
    errors = np.asarray(errors, dtype=np.float64)
    if errors.ndim != 1 or errors.size < 3:
        raise ValueError("a convergence rate needs at least three grids")
    return np.log(errors[:-1] / errors[1:]) / np.log(refinement)


def jump_transfer(dt, upstream, downstream, x_up, x_down, cell_width=0.0):
    """Amplitude, phase and total error of waves that crossed the jump of `problems.WaveJump`.

    `upstream` and `downstream` are the solution at x_up < 0 < x_down after every step of length dt, normally in the second
    cell on each side. The last 4 periods are Fourier-analysed and both waves extrapolated to the jump. For cell averages,
    pass the cell width: averaging damps the two waves differently, and that is not an error of the scheme.
    """
    omega = 2 * np.pi / WaveJump.period
    n = WaveJump.analysed_periods * WaveJump.period / dt
    count = round(n)
    if abs(n - count) > 1e-6 * n:
        raise ValueError("the analysed time must be a whole number of steps")
    series = np.stack([np.asarray(upstream, dtype=np.float64), np.asarray(downstream, dtype=np.float64)])
    if series.shape[1] < count:
        raise ValueError("the series is shorter than the analysed time")
    t = dt * (np.arange(series.shape[1] - count, series.shape[1]) + 1)
    at_cell = 2 * np.mean(series[:, -count:] * np.exp(1j * omega * t), axis=1)
    k = np.array(WaveJump.wavenumbers)
    at_jump = at_cell * np.exp(-1j * k * np.array([x_up, x_down])) / np.sinc(k * cell_width / (2 * np.pi))
    ratio = at_jump[1] / at_jump[0] / (WaveJump.speeds[0] / WaveJump.speeds[1])
    return {"amplitude": float(abs(ratio) - 1), "phase": float(np.angle(ratio)), "total": float(abs(ratio - 1))}
