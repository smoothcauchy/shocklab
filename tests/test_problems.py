"""Every problem of docs/PROTOCOL.md section 6: parameters, initial averages, and exact averages where they exist."""
import math

import numpy as np
import pytest
from scipy.special import erf

from shocklab.exact.riemann import waves
from shocklab.problems import PROBLEMS, WaveJump, expansion

NO_EXACT = {"shu_osher", "blast", "boosted_pulse_1", "boosted_pulse_10", "boosted_pulse_100", "boosted_pulse_1000"}


def total(U, faces):
    return np.array([math.fsum(row) for row in U * np.diff(faces)])


def flux(W, gamma):
    rho, u, p = W
    return np.stack([rho * u, rho * u * u + p, u * (gamma / (gamma - 1) * p + 0.5 * rho * u * u)])


def test_every_protocol_problem_exists():
    expected = NO_EXACT | {
        "sod", "lax", "double_rarefaction", "strong_shock", "collision", "leblanc", "expansion_4", "expansion_6",
        "collapse_1e-2", "collapse_1e-4", "collapse_1e-6", "entropy_wave",
    }
    assert set(PROBLEMS) == expected


# name: gamma, domain, end time, boundary, jump position, left, right. Typed again from the protocol table.
TABLE = {
    "sod": (1.4, (0, 1), 0.2, 0.5, (1, 0, 1), (0.125, 0, 0.1)),
    "lax": (1.4, (0, 1), 0.14, 0.5, (0.445, 0.698, 3.528), (0.5, 0, 0.571)),
    "double_rarefaction": (1.4, (0, 1), 0.15, 0.5, (1, -2, 0.4), (1, 2, 0.4)),
    "strong_shock": (1.4, (0, 1), 0.012, 0.5, (1, 0, 1000), (1, 0, 0.01)),
    "collision": (1.4, (0, 1), 0.035, 0.4, (5.99924, 19.5975, 460.894), (5.99242, -6.19633, 46.095)),
    "leblanc": (5 / 3, (0, 9), 6, 3, (1, 0, 1 / 15), (1e-3, 0, 2 / 3 * 1e-10)),
}


@pytest.mark.parametrize("name", TABLE)
def test_riemann_problems_match_the_table(name):
    gamma, domain, t_end, x0, left, right = TABLE[name]
    p = PROBLEMS[name]
    assert (p.gamma, p.domain, p.t_end, p.bc, p.states) == (gamma, domain, t_end, "outflow", (left, right, x0))
    U = p.initial(p.faces(2 if x0 == 0.5 else 10 if name == "collision" else 9))
    for column, (rho, u, q) in ((0, left), (-1, right)):
        np.testing.assert_allclose(U[:, column], [rho, rho * u, q / (gamma - 1) + 0.5 * rho * u**2], rtol=1e-15)


@pytest.mark.parametrize("m", [2, 4, 6, 8])
def test_expansion_stops_when_the_shock_has_travelled_a_quarter(m):
    p = expansion(m)
    left, right, x0 = p.states
    assert (left, right, x0) == ((1, 0, 1), (10.0**-m, 0, 10.0**-m), 0.5)
    speed = waves(left, right, 1.4).right_head
    assert speed * p.t_end == pytest.approx(0.25, rel=1e-15)
    faces = np.linspace(0, 1, 1001)
    rho = p.exact(faces, p.t_end)[0]
    assert rho[749] > 2 * 10.0**-m and rho[750] == pytest.approx(10.0**-m, rel=1e-12)


@pytest.mark.parametrize("name", PROBLEMS)
def test_averages_are_consistent_across_grids(name):
    """Averaging a fine grid down gives the coarse grid, including grids whose faces miss every jump."""
    p = PROBLEMS[name]
    for f in (p.initial, lambda x: p.exact(x, p.t_end)):
        coarse, fine = f(p.faces(13)), f(p.faces(13 * 8))
        if coarse is None:
            assert fine is None and name in NO_EXACT
            continue
        assert coarse.shape == (3, 13) and np.isfinite(coarse).all() and np.all(coarse[[0, 2]] > 0)
        internal = coarse[2] - 0.5 * coarse[1] ** 2 / coarse[0]
        assert np.all(internal > 0)
        scale = np.abs(fine).max(1, keepdims=True)
        assert np.all(np.abs(fine.reshape(3, 13, 8).mean(2) - coarse) <= 1e-14 * scale)
    assert (p.exact(p.faces(13), p.t_end) is None) == (name in NO_EXACT)


def test_shu_osher_totals():
    p = PROBLEMS["shu_osher"]
    assert (p.gamma, p.domain, p.t_end, p.bc) == (1.4, (-5, 5), 1.8, "outflow")
    # The integral of sin(5 pi x) over [-4, 5] is 2/(5 pi).
    mass = 3.857143 + 9 - 0.2 * 2 / (5 * np.pi)
    energy = 10.33333 / 0.4 + 0.5 * 3.857143 * 2.629369**2 + 9 / 0.4
    for n in (200, 137):
        np.testing.assert_allclose(total(p.initial(p.faces(n)), p.faces(n)), [mass, 3.857143 * 2.629369, energy], rtol=1e-14)


def test_blast_totals():
    p = PROBLEMS["blast"]
    assert (p.gamma, p.domain, p.t_end, p.bc) == (1.4, (0, 1), 0.038, "reflect")
    for n in (400, 137):
        np.testing.assert_allclose(total(p.initial(p.faces(n)), p.faces(n)), [1, 0, (100 + 10 + 0.008) / 0.4], rtol=1e-13)


@pytest.mark.parametrize("mach", [1, 10, 100, 1000])
def test_boosted_pulse(mach):
    p = PROBLEMS[f"boosted_pulse_{mach}"]
    assert (p.gamma, p.domain, p.bc) == (1.4, (0, 1), "periodic")
    mass = 1 + 0.2 * 0.08 * np.sqrt(np.pi) * erf(0.5 / 0.08)
    for n in (3, 400):
        M = total(p.initial(p.faces(n)), p.faces(n))
        np.testing.assert_allclose(M[:2], [mass, mass * mach * np.sqrt(1.4)], rtol=1e-14)
    # On fine cells the averages describe an isentropic gas, up to the kinetic energy and curvature inside a cell.
    U = p.initial(p.faces(4000))
    pressure = 0.4 * (U[2] - 0.5 * U[1] ** 2 / U[0])
    # Round-off grows with the ratio of kinetic to internal energy, here 0.28 mach^2.
    np.testing.assert_allclose(pressure / U[0] ** 1.4, 1, atol=1e-6 + 1e-15 * mach**2)


def test_entropy_wave():
    p = PROBLEMS["entropy_wave"]
    assert (p.domain, p.t_end, p.bc) == ((0, 1), 4, "periodic")
    faces = p.faces(16)
    for t in (0.0, 0.3, 4.0):
        phase = 2 * np.pi * (faces - t)
        rho = 1 + 0.2 * (np.cos(phase[:-1]) - np.cos(phase[1:])) / (2 * np.pi / 16)
        np.testing.assert_allclose(p.exact(faces, t), [rho, rho, 2.5 + 0.5 * rho], rtol=2e-15)


@pytest.mark.parametrize("p0", [1e-2, 1e-4, 1e-6])
def test_collapse(p0):
    p = PROBLEMS[f"collapse_{p0:.0e}".replace("e-0", "e-")]
    assert (p.gamma, p.domain, p.t_end, p.bc) == (5 / 3, (0, 1), 0.9, "exact")
    faces = p.faces(10)
    a, b, s = faces[:-1], faces[1:], 1 / (1 - 0.9)
    U = p.exact(faces, 0.9)
    square = (a * a + a * b + b * b) / 3
    np.testing.assert_allclose(U, [np.full(10, s), -s * s * (a + b) / 2, 1.5 * p0 * s ** (5 / 3) + 0.5 * s**3 * square], rtol=1e-14)


@pytest.mark.parametrize("name", [n for n in PROBLEMS if n not in NO_EXACT])
def test_exact_averages_obey_the_conservation_law(name):
    """The change of every cell average equals the time integral of the flux through its faces.

    Between two times at which no wave edge crosses a face the fluxes are smooth, so a Gauss rule in time is exact.
    """
    p = PROBLEMS[name]
    faces = p.faces(10)
    t0, t1 = 0.5 * p.t_end, 0.5 * p.t_end * (1 + 1e-3)
    if p.states:
        w, x0 = waves(*p.states[:2], p.gamma), p.states[2]
        for s in w[:5]:
            assert not np.any((x0 + s * t0 - faces) * (x0 + s * t1 - faces) < 0), "choose times without a crossing"
    nodes, weights = np.polynomial.legendre.leggauss(8)
    times = 0.5 * (t0 + t1) + 0.5 * (t1 - t0) * nodes
    F = sum(0.5 * (t1 - t0) * w * flux(p.point(faces, t), p.gamma) for w, t in zip(weights, times))
    U0, U1 = p.exact(faces, t0), p.exact(faces, t1)
    change = (F[:, :-1] - F[:, 1:]) / np.diff(faces)
    scale = np.abs(U1).max(1, keepdims=True) + np.abs(F).max(1, keepdims=True) / np.diff(faces)
    assert np.all(np.abs(U1 - U0 - change) <= 2e-14 * scale)


def test_wave_jump_solves_its_equation():
    """u_t + c u_x = 0 on each side, and c u is continuous across the jump. Zhao et al. (2019)."""
    t = np.linspace(0, 1, 50)
    flux_left, flux_right = 2 * WaveJump.point(-1e-300, t), WaveJump.point(0.0, t)
    np.testing.assert_allclose(flux_left, flux_right, rtol=1e-14)
    for c, x in ((2.0, np.linspace(-2, -0.5, 7)), (1.0, np.linspace(0.5, 1.9, 7))):
        np.testing.assert_allclose(WaveJump.point(x, 0.2), WaveJump.point(x - 0.05 * c, 0.15), rtol=1e-14)
    faces = np.linspace(-2, 2, 41)
    fine = WaveJump.average(np.linspace(-2, 2, 401), 0.13)
    np.testing.assert_allclose(fine.reshape(40, 10).mean(1), WaveJump.average(faces, 0.13), rtol=1e-14)
