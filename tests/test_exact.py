"""The exact Riemann solver, checked against published values, ExactPack, 50-digit arithmetic and conservation laws."""
import json
import math
from pathlib import Path

import mpmath
import numpy as np
import pytest

from shocklab.exact.riemann import cell_averages, sample, star_densities, star_state, waves
from shocklab.problems import PROBLEMS

EPS = np.finfo(float).eps
RIEMANN = {name: p for name, p in PROBLEMS.items() if p.states}
EXACTPACK = json.loads((Path(__file__).parent / "reference" / "exactpack_riemann.json").read_text())
FAN_FAN, SHOCK_SHOCK = ((1.0, -2.0, 0.4), (1.0, 2.0, 0.4)), ((1.0, 3.0, 1.0), (2.0, -3.0, 0.5))
SOD = ((1.0, 0.0, 1.0), (0.125, 0.0, 0.1))


def flux(W, gamma):
    rho, u, p = W
    return np.stack([rho * u, rho * u * u + p, u * (gamma / (gamma - 1) * p + 0.5 * rho * u * u)])


def conserved(W, gamma):
    rho, u, p = W
    return np.stack([rho, rho * u, p / (gamma - 1) + 0.5 * rho * u * u])


# Toro, "Riemann Solvers and Numerical Methods for Fluid Dynamics", table 4.3: p*, u*, rho*L, rho*R, as printed.
# His strong-shock and collision values are printed to six digits, the double rarefaction to three.
TORO = [
    ("sod", 0.30313, 0.92745, 0.42632, 0.26557, 1e-5),
    ("double_rarefaction", 0.00189, 0.0, 0.02185, 0.02185, 6e-6),
    ("strong_shock", 460.894, 19.5975, 0.57506, 5.99924, 1e-3),
    ("collision", 1691.64, 8.68975, 14.2823, 31.0426, 1e-2),
]


@pytest.mark.parametrize("name, p, u, rho_left, rho_right, tol", TORO)
def test_star_states_match_toro(name, p, u, rho_left, rho_right, tol):
    left, right, _ = PROBLEMS[name].states
    got = (*star_state(left, right, 1.4), *star_densities(left, right, 1.4))
    assert got == pytest.approx((p, u, rho_left, rho_right), abs=tol)


# docs/PROTOCOL.md, section 6. Gate 0 asks for five digits.
PROTOCOL = {
    "sod": (0.303130, 0.927453), "lax": (2.4661, 1.52872), "double_rarefaction": (0.00189387, 0.0),
    "strong_shock": (460.894, 19.5975), "collision": (1691.65, 8.68977), "leblanc": (5.15578e-4, 0.621839),
    "expansion_4": (1.70867e-3, 3.53541), "expansion_6": (2.74705e-5, 4.59648),
}


@pytest.mark.parametrize("name", PROTOCOL)
def test_star_states_match_protocol(name):
    problem = PROBLEMS[name]
    got = star_state(*problem.states[:2], problem.gamma)
    assert got == pytest.approx(PROTOCOL[name], rel=1e-5, abs=1e-12)


@pytest.mark.parametrize("name", ["sod", "lax", "leblanc"])
def test_agrees_with_exactpack(name):
    problem, ref = PROBLEMS[name], EXACTPACK[name]
    left, right, _ = problem.states
    # ExactPack bisects to an absolute 2e-12 in pressure. Relative to the smallest p* (LeBlanc, 5e-4) that is 4e-9.
    tol = 2 * 2e-12 / ref["p"] + 1e-11
    w = waves(left, right, problem.gamma)
    assert star_state(left, right, problem.gamma) == pytest.approx((ref["p"], ref["u"]), rel=tol)
    assert star_densities(left, right, problem.gamma) == pytest.approx((ref["rho_left"], ref["rho_right"]), rel=tol)
    assert w[:4] == pytest.approx(ref["speeds"], rel=tol, abs=1e-11)
    W = problem.point(np.array(ref["x"]), problem.t_end)
    for got, key in zip(W, ("rho_x", "u_x", "p_x")):
        np.testing.assert_allclose(got, ref[key], rtol=tol, atol=1e-15)


def star_50_digits(left, right, gamma):
    """The pressure equation solved from scratch in 50-digit arithmetic, so round-off in our solver cannot hide."""
    with mpmath.workdps(50):
        g = mpmath.mpf(gamma)
        (rl, ul, pl), (rr, ur, pr) = ([mpmath.mpf(v) for v in s] for s in (left, right))

        def branch(p, rho, pk):
            if p > pk:
                return (p - pk) * mpmath.sqrt(2 / rho / ((g + 1) * p + (g - 1) * pk))
            return 2 * mpmath.sqrt(g * pk / rho) / (g - 1) * ((p / pk) ** ((g - 1) / (2 * g)) - 1)

        total = lambda y: branch(mpmath.exp(y), rl, pl) + branch(mpmath.exp(y), rr, pr) + ur - ul
        lo, hi = mpmath.log(min(pl, pr)) - 200, mpmath.log(max(pl, pr)) + 50
        for _ in range(190):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if total(mid) < 0 else (lo, mid)
        p = mpmath.exp(lo)
        return float(p), float((ul + ur + branch(p, rr, pr) - branch(p, rl, pl)) / 2)


EXTREME = [((1.0, 0.0, 1.0), (10.0**-m, 0.0, 10.0**-m)) for m in range(1, 9)] + [
    ((1.0, 0.0, 1.0), (1e-8, 0.0, 1.0)),
    ((1.0, 0.0, 1.0), (1.0, 0.0, 1e-8)),
    ((1e-8, 0.0, 1.0), (1.0, 0.0, 1e-8)),
    ((1e-8, 0.0, 1e-8), (1.0, 0.0, 1.0)),
    ((1.0, 30.0, 1.0), (1e-8, -30.0, 1e-8)),
    ((1.0, -2.9, 0.4), (1.0, 2.9, 0.4)),
    FAN_FAN,
    SHOCK_SHOCK,
]


@pytest.mark.parametrize("gamma", [1.4, 5 / 3, 1.1])
@pytest.mark.parametrize("left, right", EXTREME)
def test_star_state_against_50_digits(left, right, gamma):
    try:
        got = star_state(left, right, gamma)
    except ValueError:
        # These states separate too fast for this gamma. Check that a vacuum really forms.
        sound = [np.sqrt(gamma * s[2] / s[0]) for s in (left, right)]
        assert right[1] - left[1] >= 2 * sum(sound) / (gamma - 1)
        return
    p, u = star_50_digits(left, right, gamma)
    # log p is resolved to a few ulp, but p* varies as the 1/z power of a velocity sum, z = (gamma-1)/(2 gamma), so
    # rounding there is amplified by up to 1/z = 22 (gamma 1.1), and more when the sum nearly cancels.
    assert got[0] == pytest.approx(p, rel=1e-12)
    assert got[1] == pytest.approx(u, abs=1e-13 * max(1, *(abs(s[1]) + np.sqrt(gamma * s[2] / s[0]) for s in (left, right))))


@pytest.mark.parametrize("name", RIEMANN)
def test_waves_satisfy_the_jump_conditions(name):
    """Rankine-Hugoniot across shocks and contacts, constant entropy and Riemann invariant through fans."""
    problem = RIEMANN[name]
    left, right, _ = problem.states
    g = problem.gamma
    w = waves(left, right, g)
    at = lambda s: sample(left, right, g, np.array([s]))[:, 0]
    gap = 1e-9 * (w.right_head - w.left_head)
    for speed, is_jump in ((w.left_head, w.left_is_shock), (w.contact, True), (w.right_head, w.right_is_shock)):
        if is_jump:
            a, b = at(speed - gap), at(speed + gap)
            terms = np.abs(flux(np.stack([a, b], 1), g)).max(1) + abs(speed) * np.abs(conserved(np.stack([a, b], 1), g)).max(1)
            balance = flux(b, g) - flux(a, g) - speed * (conserved(b, g) - conserved(a, g))
            assert np.all(np.abs(balance) <= 1e-13 * terms + 1e-300)
    for state, sign, head, tail, is_shock in (
        (left, 1, w.left_head, w.left_tail, w.left_is_shock),
        (right, -1, w.right_head, w.right_tail, w.right_is_shock),
    ):
        if not is_shock:
            rho, u, p = sample(left, right, g, np.linspace(head, tail, 52)[1:-1])
            c = np.sqrt(g * p / rho)
            np.testing.assert_allclose(p / rho**g, state[2] / state[0] ** g, rtol=1e-13)
            invariant = state[1] + sign * 2 / (g - 1) * np.sqrt(g * state[2] / state[0])
            np.testing.assert_allclose(u + sign * 2 / (g - 1) * c, invariant, rtol=1e-13)


CONSERVATION = [(p.states[0], p.states[1], p.gamma, p.domain, p.states[2], p.t_end) for p in RIEMANN.values()]
CONSERVATION += [(left, right, 1.4, (0.0, 1.0), 0.5, 0.01) for left, right in EXTREME[:8]]


@pytest.mark.parametrize("left, right, gamma, domain, x0, t", CONSERVATION)
@pytest.mark.parametrize("n", [1, 7, 100, 1601])
def test_averages_conserve(left, right, gamma, domain, x0, t, n):
    """Gate 0: total mass, momentum and energy to 1e-14, relative to the largest amount that was present or flowed in."""
    faces = np.linspace(*domain, n + 1)
    pieces = cell_averages(left, right, gamma, faces, x0, t) * np.diff(faces)
    # fsum, because adding 1601 nearly equal numbers one by one loses 2e-14 by itself.
    total = np.array([math.fsum(row) for row in pieces])
    before = (x0 - domain[0]) * conserved(left, gamma) + (domain[1] - x0) * conserved(right, gamma)
    inflow, outflow = t * flux(left, gamma), t * flux(right, gamma)
    scale = np.max(np.abs([before, inflow, outflow]), axis=0)
    # Momentum can be zero at both times while large opposing pieces cancel.
    scale[1] = max(scale[1], np.sqrt(2 * before[0] * before[2]))
    assert np.all(np.abs(total - before - inflow + outflow) <= 1e-14 * scale)


@pytest.mark.parametrize("left, right, gamma, domain, x0, t", CONSERVATION)
def test_each_average_matches_the_flux_identity(left, right, gamma, domain, x0, t):
    """For any self-similar solution, the integral of U over [a, b] in xi is [xi U - F(U)] from a to b, shocks included.

    This uses only point samples, so it checks the splitting and the quadrature separately from both.
    """
    faces = np.linspace(*domain, 38)
    xi = (faces - x0) / t
    W = sample(left, right, gamma, xi)
    potential = xi * conserved(W, gamma) - flux(W, gamma)
    expected = np.diff(potential) / np.diff(xi)
    # The identity subtracts nearly equal numbers, which limits it to round-off in the potential over the cell width.
    noise = 20 * EPS * np.maximum(np.abs(potential[:, 1:]), np.abs(potential[:, :-1])).max(1, keepdims=True) / np.diff(xi)
    got = cell_averages(left, right, gamma, faces, x0, t)
    assert np.all(np.abs(got - expected) <= noise + 1e-14 * np.abs(expected))


@pytest.mark.parametrize("gamma", [1.4, 5 / 3, 1.1, 3.0])
def test_quadrature_when_one_cell_holds_a_near_vacuum_fan(gamma):
    """The hardest cell for a Gauss rule: density falls through many decades with a non-integer power."""
    limit = 2 / (gamma - 1) * np.sqrt(gamma)
    left, right = (1.0, -0.999 * limit, 1.0), (1.0, 0.999 * limit, 1.0)
    faces, t = np.array([-1.0, 0.0, 1.0]), 0.5 / (limit + np.sqrt(gamma))
    U = cell_averages(left, right, gamma, faces, 0.0, t)
    before, change = conserved(left, gamma), t * (flux(left, gamma) - flux(sample(left, right, gamma, 0.0), gamma))
    assert np.all(np.abs(U[:, 0] - before - change) <= 1e-14 * (np.abs(before) + np.abs(change) + 1))


def test_uniform_state_is_untouched():
    state, faces = (0.7, -1.3, 2.1), np.linspace(0, 1, 38)
    assert star_state(state, state, 1.4) == pytest.approx((2.1, -1.3), rel=1e-15)
    U = cell_averages(state, state, 1.4, faces, 0.4, 0.1)
    np.testing.assert_allclose(U, np.repeat(conserved(state, 1.4)[:, None], 37, 1), rtol=4 * EPS)


def test_isolated_contact_moves_without_waves():
    left, right = (1.0, 0.5, 2.0), (1e-8, 0.5, 2.0)
    faces = np.linspace(0, 1, 11)
    assert star_state(left, right, 1.4) == pytest.approx((2.0, 0.5), rel=1e-14)
    rho = cell_averages(left, right, 1.4, faces, 0.5, 0.3)[0]
    np.testing.assert_allclose(rho, [1] * 6 + [0.5 + 0.5e-8] + [1e-8] * 3, rtol=1e-13)


def test_weak_waves_are_acoustic():
    """For small jumps p* = mean(p) - rho a du/2, with an error that is quadratic in the jump."""
    a, errors = np.sqrt(1.4), []
    for d in (1e-2, 1e-3, 1e-4):
        p, _ = star_state((1.0, 0.0, 1.0), (1.0, d, 1 + d), 1.4)
        errors.append(abs(p - (1 + d / 2 - a * d / 2)))
    rates = np.log10(np.array(errors[:-1]) / errors[1:])
    np.testing.assert_allclose(rates, 2, atol=0.05)


def test_averages_at_time_zero_are_the_initial_state():
    faces = np.array([0.0, 0.3, 0.6, 1.0])  # the jump at 0.5 cuts the middle cell in the ratio 2:1
    U = cell_averages(*SOD, 1.4, faces, 0.5, 0.0)
    l, r = (conserved(s, 1.4) for s in SOD)
    np.testing.assert_allclose(U, np.stack([l, (2 * l + r) / 3, r], 1), rtol=1e-15, atol=1e-16)


@pytest.mark.parametrize("left, right", [SOD, FAN_FAN, SHOCK_SHOCK, EXTREME[7]])
def test_mirror_symmetry(left, right):
    flip = lambda s: (s[0], -s[1], s[2])
    faces, sign = np.linspace(-1, 1, 41), np.array([[1], [-1], [1]])
    U = cell_averages(left, right, 1.4, faces, 0.0, 0.1)
    V = cell_averages(flip(right), flip(left), 1.4, faces, 0.0, 0.1)
    scale = np.abs(U).max(1, keepdims=True)
    assert np.all(np.abs(U - sign * V[:, ::-1]) <= 1e-14 * scale)
    xi = np.linspace(-5, 5, 1000)  # even count, so no point sits on the contact at xi = 0
    np.testing.assert_allclose(sample(left, right, 1.4, xi), sign * sample(flip(right), flip(left), 1.4, -xi), rtol=1e-12, atol=1e-13)


@pytest.mark.parametrize("left, right", [SOD, FAN_FAN, SHOCK_SHOCK])
def test_galilean_and_scale_invariance(left, right):
    p, u = star_state(left, right, 1.4)
    V, r, q = 3.7, 1e-5, 1e4  # boost, density factor, pressure factor
    boosted = star_state(*((s[0], s[1] + V, s[2]) for s in (left, right)), 1.4)
    assert boosted == pytest.approx((p, u + V), rel=1e-13)
    c = np.sqrt(q / r)
    scaled = star_state(*((s[0] * r, s[1] * c, s[2] * q) for s in (left, right)), 1.4)
    assert scaled == pytest.approx((p * q, u * c), rel=1e-13, abs=1e-13 * c)


def test_vacuum_and_bad_input_raise():
    limit = 5 * np.sqrt(1.4)  # 2a/(gamma-1) for rho = p = 1
    star_state((1.0, -0.999 * limit, 1.0), (1.0, 0.999 * limit, 1.0), 1.4)
    for speed in (limit, 2 * limit):
        with pytest.raises(ValueError, match="vacuum"):
            star_state((1.0, -speed, 1.0), (1.0, speed, 1.0), 1.4)
    for bad in ((0.0, 0.0, 1.0), (1.0, 0.0, -1.0), (1.0, np.nan, 1.0)):
        with pytest.raises(ValueError):
            star_state(bad, SOD[1], 1.4)
    with pytest.raises(ValueError):
        cell_averages(*SOD, 1.4, np.linspace(0, 1, 5), 0.5, -0.1)
    with pytest.raises(ValueError):
        cell_averages(*SOD, 1.4, np.linspace(1, 0, 5), 0.5, 0.1)
