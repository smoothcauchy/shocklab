"""A second, independent implementation of the two Stage 1 schemes: PLMDE and WENO5. NumPy and Numba, float64.

    PYTHONPATH=src python verification/second_implementation.py checks       # theory only, no published number is used
    PYTHONPATH=src python verification/second_implementation.py published    # comparison with Greenough & Rider (2004)

Written from the papers without reading the package solver, src/shocklab/{recon,riemann,march,schemes,euler}. From the
package it imports only exact solutions, problem definitions and error measures.

Sources
- GR04: Greenough & Rider, J. Comput. Phys. 196:259 (2004), read as the open report UCRL-JRNL-200857.
- Colella, SIAM J. Sci. Stat. Comput. 6:104 (1985): fourth-order limited slopes.
- Jiang & Shu, J. Comput. Phys. 126:202 (1996), and Shu, ICASE 97-65 (1997), procedure 2.10: characteristic WENO5.
- Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics, chapter 4: exact Riemann solver.

Choices the papers leave open, made before any comparison with published numbers
- PLMDE tracing: the reference state is the cell mean, and a wave that leaves the face contributes nothing.
- PLMDE flux: exact Riemann solver. GR04 used an approximate one, so this is a deliberate difference.
- WENO5 projection: arithmetic mean of (rho, u, p) on the two sides of the face, as GR04 say. eps = 1e-6.
- WENO5 splitting speed: per characteristic field, the largest |eigenvalue| over the six cells of the face's stencil.
- Both schemes start from the same cell averages. `published` also shows WENO5 started from point values.
- Time step: CFL * dx / max(|u| + c), times min(1, 0.1 * 1.05^step). The last step is shortened to end on time.

One row per cell, q[i] = (rho, m, E). Everything is an explicit loop over cells or faces.
"""
import sys
from math import sqrt
from pathlib import Path

import numpy as np
from numba import njit

from shocklab.exact import riemann as reference_riemann
from shocklab.metrics import E1, E_GR, conservation_drift, observed_order
from shocklab.problems import PROBLEMS

GHOST = 3
OUTFLOW, PERIODIC = 0, 1
PLMDE, WENO5 = 0, 1
CFL = {PLMDE: 0.9, WENO5: 0.6}
NAME = {PLMDE: "PLMDE", WENO5: "WENO5"}


# ---------------------------------------------------------------- gas

@njit
def primitive(rho, m, E, gamma):
    u = m / rho
    return rho, u, (gamma - 1.0) * (E - 0.5 * m * u)


@njit
def euler_flux(rho, u, p, gamma):
    m = rho * u
    return m, m * u + p, u * (gamma * p / (gamma - 1.0) + 0.5 * m * u)


# ---------------------------------------------------------------- exact Riemann solver

@njit
def pressure_function(p, rho, pk, ck, gamma):
    """Velocity change across the wave that takes pressure pk to p, and its derivative."""
    if p > pk:
        A, B = 2.0 / ((gamma + 1.0) * rho), (gamma - 1.0) / (gamma + 1.0) * pk
        root = sqrt(A / (p + B))
        return (p - pk) * root, root * (1.0 - 0.5 * (p - pk) / (p + B))
    ratio = (p / pk) ** ((gamma - 1.0) / (2.0 * gamma))
    return 2.0 * ck / (gamma - 1.0) * (ratio - 1.0), ratio * pk / (p * rho * ck)


@njit
def left_side_at_zero(rho, u, p, ps, us, gamma):
    """State on the ray x/t = 0, given that the contact moves right (us >= 0), so only the left wave matters."""
    c = sqrt(gamma * p / rho)
    ratio = ps / p
    if ps > p:
        if u - c * sqrt((gamma + 1.0) / (2.0 * gamma) * ratio + (gamma - 1.0) / (2.0 * gamma)) >= 0.0:
            return rho, u, p
        k = (gamma - 1.0) / (gamma + 1.0)
        return rho * (ratio + k) / (k * ratio + 1.0), us, ps
    if u - c >= 0.0:
        return rho, u, p
    if us - c * ratio ** ((gamma - 1.0) / (2.0 * gamma)) <= 0.0:
        return rho * ratio ** (1.0 / gamma), us, ps
    sonic = (2.0 * c + (gamma - 1.0) * u) / (gamma + 1.0)  # inside the fan u = c at x/t = 0
    return rho * (sonic / c) ** (2.0 / (gamma - 1.0)), sonic, p * (sonic / c) ** (2.0 * gamma / (gamma - 1.0))


@njit
def godunov_state(rl, ul, pl, rr, ur, pr, gamma):
    """Exact solution of the Riemann problem on x/t = 0. NaN if a vacuum forms or the input is not a gas."""
    if not (rl > 0.0 and rr > 0.0 and pl > 0.0 and pr > 0.0):
        return np.nan, np.nan, np.nan
    cl, cr = sqrt(gamma * pl / rl), sqrt(gamma * pr / rr)
    if 2.0 * (cl + cr) / (gamma - 1.0) <= ur - ul:
        return np.nan, np.nan, np.nan
    z = (gamma - 1.0) / (2.0 * gamma)
    p = ((cl + cr - 0.5 * (gamma - 1.0) * (ur - ul)) / (cl / pl**z + cr / pr**z)) ** (1.0 / z)  # two rarefactions
    for _ in range(60):
        fl, dl = pressure_function(p, rl, pl, cl, gamma)
        fr, dr = pressure_function(p, rr, pr, cr, gamma)
        new = p - (fl + fr + ur - ul) / (dl + dr)
        if new <= 0.0:
            new = 1e-3 * p
        done = abs(new - p) <= 1e-14 * p
        p = new
        if done:
            break
    fl, _ = pressure_function(p, rl, pl, cl, gamma)
    fr, _ = pressure_function(p, rr, pr, cr, gamma)
    us = 0.5 * (ul + ur) + 0.5 * (fr - fl)
    if us >= 0.0:
        return left_side_at_zero(rl, ul, pl, p, us, gamma)
    rho, u, p = left_side_at_zero(rr, -ur, pr, p, -us, gamma)
    return rho, -u, p


# ---------------------------------------------------------------- PLMDE

@njit
def limited_difference(minus, plus):
    """Second-order monotonized central difference."""
    if minus * plus <= 0.0:
        return 0.0
    size = min(0.5 * abs(minus + plus), 2.0 * abs(minus), 2.0 * abs(plus))
    return size if plus > 0.0 else -size


@njit
def colella_slope(a, b, c, d, e):
    """Fourth-order limited difference across the middle cell of five, Colella (1985)."""
    minus, plus = c - b, d - c
    if minus * plus <= 0.0:
        return 0.0
    fourth = (2.0 / 3.0) * (d - b - 0.25 * (limited_difference(b - a, minus) + limited_difference(plus, e - d)))
    size = min(abs(fourth), 2.0 * abs(minus), 2.0 * abs(plus))
    return size if plus > 0.0 else -size


@njit
def plmde_fluxes(q, n, dt_dx, gamma, F):
    """F[k] is the flux through the left face of interior cell k, for k = 0..n."""
    w = np.empty_like(q)
    for i in range(q.shape[0]):
        w[i, 0], w[i, 1], w[i, 2] = primitive(q[i, 0], q[i, 1], q[i, 2], gamma)
    right_edge = np.empty((n + 2, 3))  # state at the right face of cells -1..n, half a step later
    left_edge = np.empty((n + 2, 3))
    for k in range(n + 2):
        i = k + GHOST - 1
        rho, u, p = w[i, 0], w[i, 1], w[i, 2]
        c = sqrt(gamma * p / rho)
        d = [colella_slope(w[i - 2, v], w[i - 1, v], w[i, v], w[i + 1, v], w[i + 2, v]) for v in range(3)]
        # Strengths of the three waves, scaled so that each carries its own density change.
        strength = (
            0.5 * (d[2] / c - rho * d[1]) / c,
            d[0] - d[2] / (c * c),
            0.5 * (d[2] / c + rho * d[1]) / c,
        )
        for v in range(3):
            right_edge[k, v] = left_edge[k, v] = w[i, v]
        for wave in range(3):
            side = wave - 1.0
            speed = u + side * c
            # A standing wave touches both faces; any other wave counts only at the face it approaches.
            if speed >= 0.0:
                s = 0.5 * (1.0 - speed * dt_dx) * strength[wave]
                right_edge[k, 0] += s
                right_edge[k, 1] += s * side * c / rho
                right_edge[k, 2] += s * side * side * c * c
            if speed <= 0.0:
                s = -0.5 * (1.0 + speed * dt_dx) * strength[wave]
                left_edge[k, 0] += s
                left_edge[k, 1] += s * side * c / rho
                left_edge[k, 2] += s * side * side * c * c
    for k in range(n + 1):
        L, R = right_edge[k], left_edge[k + 1]
        rho, u, p = godunov_state(L[0], L[1], L[2], R[0], R[1], R[2], gamma)
        F[k, 0], F[k, 1], F[k, 2] = euler_flux(rho, u, p, gamma)


# ---------------------------------------------------------------- WENO5

@njit
def weno5(a, b, c, d, e):
    """Value at the right face of the middle cell of five, wind from the left. Jiang & Shu (1996) weights."""
    s0 = 13.0 / 12.0 * (a - 2 * b + c) ** 2 + 0.25 * (a - 4 * b + 3 * c) ** 2
    s1 = 13.0 / 12.0 * (b - 2 * c + d) ** 2 + 0.25 * (b - d) ** 2
    s2 = 13.0 / 12.0 * (c - 2 * d + e) ** 2 + 0.25 * (3 * c - 4 * d + e) ** 2
    w0, w1, w2 = 0.1 / (1e-6 + s0) ** 2, 0.6 / (1e-6 + s1) ** 2, 0.3 / (1e-6 + s2) ** 2
    q0, q1, q2 = 2 * a - 7 * b + 11 * c, -b + 5 * c + 2 * d, 2 * c + 5 * d - e
    return (w0 * q0 + w1 * q1 + w2 * q2) / (6.0 * (w0 + w1 + w2))


@njit
def eigenvectors(rho, u, p, gamma):
    """Rows of L and columns of R of the flux Jacobian in (rho, m, E), ordered u - c, u, u + c."""
    c = sqrt(gamma * p / rho)
    H = c * c / (gamma - 1.0) + 0.5 * u * u
    b = (gamma - 1.0) / (c * c)
    half = 0.5 * b * u * u
    L = np.array([
        [0.5 * (half + u / c), -0.5 * (b * u + 1.0 / c), 0.5 * b],
        [1.0 - half, b * u, -b],
        [0.5 * (half - u / c), -0.5 * (b * u - 1.0 / c), 0.5 * b],
    ])
    R = np.array([[1.0, 1.0, 1.0], [u - c, u, u + c], [H - u * c, 0.5 * u * u, H + u * c]])
    return L, R


@njit
def weno5_fluxes(q, n, gamma, F):
    cells = q.shape[0]
    f, w, lam = np.empty_like(q), np.empty_like(q), np.empty_like(q)
    for i in range(cells):
        rho, u, p = primitive(q[i, 0], q[i, 1], q[i, 2], gamma)
        c = sqrt(gamma * p / rho)
        w[i, 0], w[i, 1], w[i, 2] = rho, u, p
        f[i, 0], f[i, 1], f[i, 2] = euler_flux(rho, u, p, gamma)
        lam[i, 0], lam[i, 1], lam[i, 2] = abs(u - c), abs(u), abs(u + c)
    up, down = np.empty(6), np.empty(6)
    for k in range(n + 1):
        i = k + GHOST - 1  # the face lies between cells i and i + 1
        L, R = eigenvectors(
            0.5 * (w[i, 0] + w[i + 1, 0]), 0.5 * (w[i, 1] + w[i + 1, 1]), 0.5 * (w[i, 2] + w[i + 1, 2]), gamma)
        F[k, 0] = F[k, 1] = F[k, 2] = 0.0
        for field in range(3):
            alpha = 0.0
            for j in range(i - 2, i + 4):
                alpha = max(alpha, lam[j, field])
            for s in range(6):
                j = i - 2 + s
                state = L[field, 0] * q[j, 0] + L[field, 1] * q[j, 1] + L[field, 2] * q[j, 2]
                value = L[field, 0] * f[j, 0] + L[field, 1] * f[j, 1] + L[field, 2] * f[j, 2]
                up[s], down[s] = 0.5 * (value + alpha * state), 0.5 * (value - alpha * state)
            g = weno5(up[0], up[1], up[2], up[3], up[4]) + weno5(down[5], down[4], down[3], down[2], down[1])
            for v in range(3):
                F[k, v] += g * R[v, field]


# ---------------------------------------------------------------- time stepping

@njit
def fill_ghosts(q, n, bc):
    for g in range(GHOST):
        for v in range(3):
            if bc == PERIODIC:
                q[g, v] = q[g + n, v]
                q[GHOST + n + g, v] = q[GHOST + g, v]
            else:
                q[g, v] = q[GHOST, v]
                q[GHOST + n + g, v] = q[GHOST + n - 1, v]


@njit
def march(q0, dx, t_end, gamma, scheme, bc, cfl, ramp):
    """Returns the final state, the step count, the net boundary inflow, and whether the state stayed physical."""
    n = q0.shape[0]
    q = np.zeros((n + 2 * GHOST, 3))
    q[GHOST:GHOST + n] = q0
    F, inflow = np.empty((n + 1, 3)), np.zeros(3)
    stages = 1 if scheme == PLMDE else 3
    # SSPRK3: stage = (a * start + b * (previous + dt * rate)) / (a + b). Whole numbers keep the rounding unbiased.
    a, b = (0.0, 3.0, 1.0), (1.0, 1.0, 2.0)
    # The share of each stage's flux in the full step.
    share = (1.0, 0.0, 0.0) if stages == 1 else (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)
    t, steps, factor = 0.0, 0, 0.1 if ramp else 1.0
    while t < t_end:
        fastest = 0.0
        for i in range(GHOST, GHOST + n):
            rho, u, p = primitive(q[i, 0], q[i, 1], q[i, 2], gamma)
            if not (rho > 0.0 and p > 0.0):
                return q[GHOST:GHOST + n].copy(), steps, inflow, False
            fastest = max(fastest, abs(u) + sqrt(gamma * p / rho))
        dt = min(factor, 1.0) * cfl * dx / fastest
        last = t + dt >= t_end
        if last:
            dt = t_end - t
        start = q.copy()
        for stage in range(stages):
            fill_ghosts(q, n, bc)
            if scheme == PLMDE:
                plmde_fluxes(q, n, dt / dx, gamma, F)
            else:
                weno5_fluxes(q, n, gamma, F)
            for k in range(n):
                i = k + GHOST
                for v in range(3):
                    moved = q[i, v] - dt / dx * (F[k + 1, v] - F[k, v])
                    q[i, v] = (a[stage] * start[i, v] + b[stage] * moved) / (a[stage] + b[stage])
            for v in range(3):
                inflow[v] += share[stage] * dt * (F[0, v] - F[n, v])
        steps += 1
        factor *= 1.05
        if last:
            break
        t += dt
    return q[GHOST:GHOST + n].copy(), steps, inflow, True


def solve(problem, scheme, n, cfl=None, start=None, ramp=True):
    """Final state (3, n), step count and conservation drift of a named protocol problem."""
    p = PROBLEMS[problem]
    faces = p.faces(n)
    U0 = p.initial(faces) if start is None else start
    dx = (p.domain[1] - p.domain[0]) / n
    bc = {"outflow": OUTFLOW, "periodic": PERIODIC}[p.bc]
    q, steps, inflow, ok = march(
        np.ascontiguousarray(U0.T), dx, p.t_end, p.gamma, scheme, bc, CFL[scheme] if cfl is None else cfl, ramp)
    if not ok:
        raise FloatingPointError(f"{NAME[scheme]} on {problem}, N={n}: density or pressure not positive at step {steps}")
    return q.T, steps, conservation_drift(U0, q.T, dx, inflow)


def centres(problem, n):
    faces = PROBLEMS[problem].faces(n)
    return 0.5 * (faces[1:] + faces[:-1])


def conserved(W, gamma):
    rho, u, p = W
    return np.stack([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])


# ---------------------------------------------------------------- checks against theory

def check_riemann():
    """Our star-region sampling against the package's exact solution, on random states and mirrored copies of them."""
    rng = np.random.default_rng(0)
    worst, mirror, count = 0.0, 0.0, 0
    while count < 2000:
        rho, p = 10 ** rng.uniform(-2, 2, 2), 10 ** rng.uniform(-2, 2, 2)
        u = rng.uniform(-3, 3, 2)
        gamma = rng.choice([1.4, 5 / 3])
        if 2 / (gamma - 1) * np.sqrt(gamma * p / rho).sum() <= u[1] - u[0]:
            continue
        ours = np.array(godunov_state(rho[0], u[0], p[0], rho[1], u[1], p[1], gamma))
        exact = reference_riemann.sample((rho[0], u[0], p[0]), (rho[1], u[1], p[1]), gamma, np.zeros(1))[:, 0]
        scale = np.array([exact[0], np.sqrt(gamma * exact[2] / exact[0]), exact[2]])
        worst = max(worst, np.max(np.abs(ours - exact) / scale))
        back = np.array(godunov_state(rho[1], -u[1], p[1], rho[0], -u[0], p[0], gamma)) * [1, -1, 1]
        mirror = max(mirror, np.max(np.abs(ours - back) / scale))
        count += 1
    print(f"Exact Riemann solver, 2000 random problems: largest relative difference from shocklab.exact {worst:.1e}, "
          f"from its mirror image {mirror:.1e}")


def check_eigenvectors():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        rho, u, p, gamma = rng.uniform(0.1, 5), rng.uniform(-3, 3), rng.uniform(0.1, 5), 1.4
        L, R = eigenvectors(rho, u, p, gamma)
        c, H = np.sqrt(gamma * p / rho), gamma * p / (rho * (gamma - 1)) + 0.5 * u * u
        A = np.array([[0, 1, 0],
                      [0.5 * (gamma - 3) * u * u, (3 - gamma) * u, gamma - 1],
                      [u * (0.5 * (gamma - 1) * u * u - H), H - (gamma - 1) * u * u, gamma * u]])
        worst = max(worst, np.abs(L @ R - np.eye(3)).max(), np.abs(L @ A @ R - np.diag([u - c, u, u + c])).max())
    print(f"Eigenvectors, 200 random states: largest entry of L R - I and L A R - diag(speeds) {worst:.1e}")


def check_order():
    p = PROBLEMS["entropy_wave"]
    print("\nEntropy wave, 4 periods, E1 on density. PLMDE: cell averages, CFL 0.9. WENO5: point values, "
          "CFL 0.6 * (16/N)^(2/3), so dt ~ dx^(5/3)")
    print(f"{'scheme':8}{'N':>6}{'E1':>12}{'order':>8}{'steps':>8}   drift of mass, momentum, energy")
    for scheme, grids in ((PLMDE, (32, 64, 128, 256, 512)), (WENO5, (16, 32, 64, 128, 256))):
        errors, rows = [], []
        for n in grids:
            if scheme == PLMDE:
                U, steps, drift = solve("entropy_wave", scheme, n)
                exact = p.exact(p.faces(n), p.t_end)[0]
            else:
                x = centres("entropy_wave", n)
                start = conserved(p.point(x, 0.0), p.gamma)
                U, steps, drift = solve("entropy_wave", scheme, n, 0.6 * (16 / n) ** (2 / 3), start)
                exact = p.point(x, p.t_end)[0]
            errors.append(E1(U[0], exact))
            rows.append((n, steps, drift))
        for (n, steps, drift), error, order in zip(rows, errors, [np.nan, *observed_order(errors)]):
            print(f"{NAME[scheme]:8}{n:6d}{error:12.3e}{order:8.2f}{steps:8d}   {np.array2string(drift, precision=1)}")


def check_shocks():
    """Convergence to exact Riemann solutions in E1, which GR04 do not report. First order is the best possible here."""
    print("\nRiemann problems, E1 on density against exact cell averages")
    print(f"{'problem':20}{'scheme':8}" + "".join(f"{f'N={n}':>11}" for n in (100, 200, 400, 800)) + "   orders")
    for problem in ("sod", "lax", "double_rarefaction", "collision"):
        for scheme in (PLMDE, WENO5):
            errors = []
            p = PROBLEMS[problem]
            try:
                for n in (100, 200, 400, 800):
                    U, _, drift = solve(problem, scheme, n)
                    errors.append(E1(U[0], p.exact(p.faces(n), p.t_end)[0]))
            except FloatingPointError as failure:
                print(f"{problem:20}{NAME[scheme]:8}{failure}")
                continue
            print(f"{problem:20}{NAME[scheme]:8}" + "".join(f"{e:11.3e}" for e in errors)
                  + "   " + " ".join(f"{o:.2f}" for o in observed_order(errors)) + f"   drift at N=800 {drift.max():.1e}")


def check_mirror():
    """A mirrored Sod problem must give the mirrored answer."""
    faces = PROBLEMS["sod"].faces(200)
    start = PROBLEMS["sod"].initial(faces)
    flipped = start[:, ::-1].copy()
    flipped[1] *= -1
    for scheme in (PLMDE, WENO5):
        a, b = solve("sod", scheme, 200)[0], solve("sod", scheme, 200, start=flipped)[0]
        b = b[:, ::-1] * np.array([[1], [-1], [1]])
        print(f"Mirrored Sod, {NAME[scheme]}: largest difference {np.abs(a - b).max():.1e}")


# ---------------------------------------------------------------- comparison with GR04

SOD_N, SHU_N = (100, 200, 400), (200, 400, 800)
PUBLISHED = {
    ("sod", PLMDE): (8.22e-3, 4.48e-3, 2.62e-3), ("sod", WENO5): (1.58e-2, 8.24e-3, 4.47e-3),
    ("shu_osher", PLMDE): (1.858e-2, 1.837e-2, 1.669e-2), ("shu_osher", WENO5): (2.104e-2, 1.959e-2, 1.626e-2),
}


def shu_osher_references(n):
    file = np.load(Path(__file__).parents[1] / "tests" / "reference" / "shu_osher.npz")
    return {name: file[name].reshape(n, -1).mean(1) for name in ("muscl", "weno")}


def shu_osher_points(n):
    x = centres("shu_osher", n)
    ahead = x > -4
    W = np.stack([np.where(ahead, 1 - 0.2 * np.sin(5 * np.pi * x), 3.857143),
                  np.where(ahead, 0.0, 2.629369), np.where(ahead, 1.0, 10.33333)])
    return conserved(W, 1.4)


def sod_error(rho):
    p = PROBLEMS["sod"]
    return E_GR(rho, p.point(centres("sod", rho.size), p.t_end)[0])


def published():
    print("\nSod, E_GR on density: exact solution sampled at cell centres")
    print(f"{'scheme':8}{'N':>5}{'here':>12}{'published':>12}{'here/pub - 1':>14}{'steps':>7}   drift of mass, momentum, energy")
    for scheme in (PLMDE, WENO5):
        for n, target in zip(SOD_N, PUBLISHED["sod", scheme]):
            U, steps, drift = solve("sod", scheme, n)
            error = sod_error(U[0])
            print(f"{NAME[scheme]:8}{n:5d}{error:12.3e}{target:12.3e}{100 * (error / target - 1):+13.1f}%{steps:7d}   "
                  f"{np.array2string(drift, precision=1)}")

    print("\nShu-Osher, E_GR on density against cell averages of the two cached references (25,600 cells)")
    print(f"{'scheme':8}{'start':10}{'N':>5}{'vs muscl':>12}{'vs weno':>12}{'published':>12}{'muscl/pub - 1':>15}{'steps':>7}"
          "   drift of mass, momentum, energy")
    for scheme, starts in ((PLMDE, ("averages",)), (WENO5, ("averages", "points"))):
        for start in starts:
            for n, target in zip(SHU_N, PUBLISHED["shu_osher", scheme]):
                U, steps, drift = solve("shu_osher", scheme, n, start=shu_osher_points(n) if start == "points" else None)
                errors = {k: E_GR(U[0], ref) for k, ref in shu_osher_references(n).items()}
                print(f"{NAME[scheme]:8}{start:10}{n:5d}{errors['muscl']:12.3e}{errors['weno']:12.3e}{target:12.3e}"
                      f"{100 * (errors['muscl'] / target - 1):+14.1f}%{steps:7d}   {np.array2string(drift, precision=1)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="\n")
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "checks":
        check_riemann()
        check_eigenvectors()
        check_mirror()
        check_order()
        check_shocks()
    elif mode == "published":
        published()
    else:
        sys.exit(__doc__)
