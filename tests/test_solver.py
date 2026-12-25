"""Solver tests written from docs/INTERFACE.md and docs/PROTOCOL.md, without reading the solver."""
import json
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from solver_api import MIRROR, conserved, default_params, is_physical, march, solve, solver

from shocklab import metrics
from shocklab.exact.riemann import sample
from shocklab.problems import PROBLEMS

BOTH = pytest.mark.parametrize("name", ["plm", "weno5"])
RIEMANN = [p for p in PROBLEMS.values() if p.states]
EPS = {np.float64: np.finfo(np.float64).eps, np.float32: np.finfo(np.float32).eps}


def flux(W, gamma):
    rho, u, p = W
    return np.stack([rho * u, rho * u * u + p, u * (gamma / (gamma - 1) * p + 0.5 * rho * u * u)])


def random_states(n, seed=0):
    """Density and pressure over eight decades, Mach numbers up to about 3."""
    r = np.random.default_rng(seed)
    rho, p = 10 ** r.uniform(-4, 4, (2, n))
    return np.stack([rho, r.normal(size=n) * np.sqrt(1.4 * p / rho), p])


# ---------------------------------------------------------------- pointwise functions


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_state_conversions_and_flux(dtype):
    euler, W = solver("euler"), random_states(200)
    w = jnp.asarray(W, dtype)
    U = euler.cons(w, 1.4)
    assert U.dtype == dtype
    # Pressure is a difference of energies, so its round-off grows with kinetic over internal energy, up to 0.28 * 3.5^2.
    tol = 40 * EPS[dtype]
    np.testing.assert_allclose(U, conserved(*W), rtol=tol)
    np.testing.assert_allclose(euler.prim(U, 1.4), W, rtol=tol)
    np.testing.assert_allclose(euler.flux(w, 1.4), flux(W, 1.4), rtol=tol)
    np.testing.assert_allclose(euler.max_speed(w, 1.4), np.max(np.abs(W[1]) + np.sqrt(1.4 * W[2] / W[0])), rtol=tol)


FLUXES = pytest.mark.parametrize("kind", ["llf", "hll", "hllc", "exact"])


@FLUXES
def test_riemann_flux_is_consistent(kind):
    """Equal states on both sides give the physical flux."""
    W = random_states(200)
    F = solver("riemann").RIEMANN[kind](jnp.asarray(W), jnp.asarray(W), 1.4)
    rho, u, p = W
    size = flux((rho, np.abs(u) + np.sqrt(1.4 * p / rho), p), 1.4)  # round-off scale, nonzero even where the flux vanishes
    assert np.all(np.abs(np.asarray(F) - flux(W, 1.4)) <= 1e-13 * size)


@FLUXES
def test_riemann_flux_is_mirror_symmetric(kind):
    f, L, R = solver("riemann").RIEMANN[kind], random_states(200, 1), random_states(200, 2)
    F = np.asarray(f(jnp.asarray(L), jnp.asarray(R), 1.4))
    G = np.asarray(f(jnp.asarray(MIRROR * R), jnp.asarray(MIRROR * L), 1.4))
    assert np.isfinite(F).all()
    size = sum(flux((W[0], np.abs(W[1]) + np.sqrt(1.4 * W[2] / W[0]), W[2]), 1.4) for W in (L, R))
    assert np.all(np.abs(F + MIRROR * G) <= 1e-12 * size)


@pytest.mark.parametrize("kind", ["hll", "hllc", "exact"])
def test_supersonic_flow_is_fully_upwind(kind):
    L, R = np.array([[1.0], [5.0], [1.0]]), np.array([[0.9], [5.2], [0.8]])
    f = solver("riemann").RIEMANN[kind]
    np.testing.assert_allclose(f(jnp.asarray(L), jnp.asarray(R), 1.4), flux(L, 1.4), rtol=1e-13)
    np.testing.assert_allclose(f(jnp.asarray(MIRROR * R), jnp.asarray(MIRROR * L), 1.4), flux(MIRROR * L, 1.4), rtol=1e-13)


@pytest.mark.parametrize("kind", ["hllc", "exact"])
def test_resting_contact_is_exact(kind):
    L, R = np.array([[1.0], [0.0], [1.0]]), np.array([[1e-6], [0.0], [1.0]])
    F = solver("riemann").RIEMANN[kind](jnp.asarray(L), jnp.asarray(R), 1.4)
    np.testing.assert_allclose(F, [[0], [1], [0]], atol=1e-13)


def test_exact_flux_matches_the_reference_solver():
    """Against shocklab.exact, which is itself checked in 50-digit arithmetic."""
    f = solver("riemann").RIEMANN["exact"]
    for p in RIEMANN:
        left, right, _ = p.states
        W = sample(left, right, p.gamma, np.array([0.0]))
        column = lambda s: jnp.asarray(s, dtype=float)[:, None]
        size = np.abs(flux((W[0], np.abs(W[1]) + np.sqrt(p.gamma * W[2] / W[0]), W[2]), p.gamma))
        F = np.asarray(f(column(left), column(right), p.gamma))
        assert np.all(np.abs(F - flux(W, p.gamma)) <= 1e-10 * size), p.name


# ---------------------------------------------------------------- exact properties of a run


@BOTH
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("state, bc", [((1.0, 0.3, 1.0), "outflow"), ((1e-3, -2.0, 1e-3), "periodic"), ((2.0, 5.0, 0.7), "periodic"), ((3.0, 0.0, 0.2), "reflect")])
def test_free_stream_is_preserved(name, dtype, state, bc):
    U0 = np.repeat(conserved(*state)[:, None], 50, 1)
    out = march(name, U0, 0.02, 0.2, dtype=dtype, bc=bc)
    # Every face has the same flux, so only the last bits may move, once per step at most.
    size = np.array([1, abs(state[1]) + np.sqrt(1.4 * state[2] / state[0]), 1])[:, None] * np.array([state[0], state[0], U0[2, 0]])[:, None]
    assert out.ok and int(out.steps) > 5
    assert np.all(np.abs(np.asarray(out.U, dtype=float) - U0) <= 4 * EPS[dtype] * int(out.steps) * size)


@BOTH
@pytest.mark.parametrize("problem", ["sod", "lax", "collision"])
def test_mirror_symmetry(name, problem):
    p = PROBLEMS[problem]
    faces = p.faces(100)
    U0 = p.initial(faces)
    a = march(name, U0, 0.01, p.t_end)
    b = march(name, MIRROR * U0[:, ::-1], 0.01, p.t_end)
    assert int(a.steps) == int(b.steps)
    U, V = np.asarray(a.U), MIRROR * np.asarray(b.U)[:, ::-1]
    # About 100 steps of round-off, each amplified by limiter branches near shocks.
    assert np.all(np.abs(U - V) <= 1e-12 * np.abs(U).max(1, keepdims=True))


@BOTH
def test_translation_invariance_in_a_periodic_box(name):
    x = (np.arange(64) + 0.5) / 64
    U0 = conserved(1 + 0.3 * np.sin(2 * np.pi * x), 0.5 * np.cos(2 * np.pi * x), np.where(x < 0.5, 1.0, 0.4))
    a = march(name, U0, 1 / 64, 0.2, bc="periodic")
    b = march(name, np.roll(U0, 17, axis=1), 1 / 64, 0.2, bc="periodic")
    np.testing.assert_allclose(np.roll(np.asarray(a.U), 17, axis=1), b.U, rtol=0, atol=1e-12)


@BOTH
def test_reflecting_wall_equals_a_mirrored_domain(name):
    """Gas thrown at the wall at x = 0. The far wall stays in resting uniform gas."""
    n, dx = 120, 1 / 60  # long enough that even the scheme's round-off-sized numerical tails do not reach the far end
    x = (np.arange(n) + 0.5) * dx
    U0 = conserved(np.where(x < 0.4, 1.0, 0.5), np.where(x < 0.4, -0.8, 0.0), np.where(x < 0.4, 1.0, 0.6))
    wall = march(name, U0, dx, 0.15, bc="reflect")
    twin = march(name, np.concatenate([MIRROR * U0[:, ::-1], U0], 1), dx, 0.15, bc="outflow")
    assert np.max(np.abs(np.asarray(wall.U) - U0)[:, :5]) > 0.1, "the wall must have done something"
    # Changing the input by one bit moves the result by 5e-15.
    np.testing.assert_allclose(wall.U, np.asarray(twin.U)[:, n:], rtol=0, atol=1e-13)


CONSERVATION_LIMIT = {np.float64: 1e-12, np.float32: 1e-4}  # Gate 1; and about 200 steps of float32 round-off


@BOTH
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_conservation_with_open_ends(name, dtype):
    p = PROBLEMS["sod"]
    out, faces = solve(name, "sod", 200, dtype=dtype)
    left, right, _ = p.states
    inflow = p.t_end * (flux(np.array(left), 1.4) - flux(np.array(right), 1.4))  # no wave reaches either end
    drift = metrics.conservation_drift(p.initial(faces), out.U, 1 / 200, inflow)
    assert np.all(drift <= CONSERVATION_LIMIT[dtype])


@BOTH
def test_conservation_in_a_periodic_box_with_shocks(name):
    x = (np.arange(200) + 0.5) / 200
    U0 = conserved(1 + 0.5 * np.sin(2 * np.pi * x), np.where(x < 0.5, 1.0, -1.0), np.where(x < 0.3, 5.0, 0.2))
    out = march(name, U0, 1 / 200, 0.5, bc="periodic")
    assert out.ok
    assert np.all(metrics.conservation_drift(U0, out.U, 1 / 200) <= 1e-12)


@BOTH
def test_blast_wave_survives_and_conserves(name):
    """Walls exchange momentum but neither mass nor energy."""
    out, faces = solve(name, "blast", 400)
    assert out.ok and is_physical(out.U)
    drift = metrics.conservation_drift(PROBLEMS["blast"].initial(faces), out.U, 1 / 400)
    assert np.all(drift[[0, 2]] <= 1e-12)


# ---------------------------------------------------------------- time stepping


@BOTH
def test_time_steps_follow_the_cfl_number_and_the_ramp(name):
    """In uniform flow the wave speed is constant, so the interface fixes the number of steps."""
    a, u, dx, t_end = np.sqrt(1.4), 0.5, 0.01, 0.3
    U0 = np.repeat(conserved(1.0, u, 1.0)[:, None], 100, 1)
    scheme = solver("schemes").SCHEMES[name]
    for cfl in (None, 0.31):
        needed = t_end * (u + a) / ((cfl or scheme.cfl) * dx)
        size = np.minimum(1, 0.1 * 1.05 ** np.arange(10_000))
        for ramp, sizes in ((False, np.ones(10_000)), (True, size)):
            out = march(name, U0, dx, t_end, bc="periodic", cfl=cfl, ramp=ramp)
            expected = np.searchsorted(np.cumsum(sizes), needed * (1 - 1e-12)) + 1
            assert abs(int(out.steps) - expected) <= 1
            assert float(out.t) == pytest.approx(t_end, rel=1e-12)


# ---------------------------------------------------------------- accuracy


def entropy_wave_errors(name, sizes, params=None, cfl=lambda n: None):
    errors = []
    for n in sizes:
        out, faces = solve(name, "entropy_wave", n, params=params, cfl=cfl(n))
        assert out.ok
        errors.append(metrics.E1(np.asarray(out.U)[0], PROBLEMS["entropy_wave"].exact(faces, 4.0)[0]))
    return errors


@pytest.mark.slow
def test_plm_convergence_guard():
    """Protocol section 5: the entropy wave at N = 32 to 512, order at least 1.9 on every refinement."""
    orders = metrics.observed_order(entropy_wave_errors("plm", (32, 64, 128, 256, 512)))
    assert np.all(orders >= 1.9), orders


@pytest.mark.slow
def test_weno5_observed_order():
    """Gate 1: at least 4.8. The time step shrinks as dx^(5/3), or the third-order time integrator would set the rate."""
    orders = metrics.observed_order(entropy_wave_errors("weno5", (32, 64, 128, 256), cfl=lambda n: 0.6 * (32 / n) ** (2 / 3)))
    assert np.all(orders >= 4.8), orders


def growth_rates(params):
    """Imaginary part of the modified wavenumber of PLM, following protocol section 5 (Zhao et al. 2019).

    A density wave at constant velocity and pressure obeys rho_t + rho_x = 0 exactly, so one step of the gas solver applies the
    scheme to a scalar wave. A single-step scheme has a flux linear in the Courant number c, because it averages the
    reconstruction over the distance c dx; extrapolating to c = 0 leaves the space discretisation. Linearity is checked.
    """
    n, phases = 256, 64
    k = np.arange(1, n // 2)
    phi = 2 * np.pi * k / n
    shift = np.linspace(0, 2 * np.pi, phases, endpoint=False)
    wave = np.sin(phi[:, None, None] * np.arange(n) + shift[None, :, None]).reshape(-1, n)
    U0 = np.stack([conserved(2 + w, 1.0, 1.0) for w in wave])
    rate = {}
    for c in (0.1, 0.2, 0.3):
        step = jax.jit(jax.vmap(lambda U: march("plm", U, 1.0, c, params=params, bc="periodic", ramp=False)))
        out = step(jnp.asarray(U0))
        assert np.all(np.asarray(out.steps) == 1)
        rate[c] = (np.asarray(out.U)[:, 0] - U0[:, 0]) / c
    curvature = np.abs(rate[0.1] - 2 * rate[0.2] + rate[0.3]).max()
    assert curvature <= 1e-12, f"flux is not linear in the Courant number ({curvature:.1e}), so this measurement is invalid"
    at_zero = 2 * rate[0.1] - rate[0.2]
    mode = np.exp(-1j * np.repeat(phi, phases)[:, None] * np.arange(n))
    growth = (at_zero * mode).sum(1) / (wave * mode).sum(1)
    return phi, growth.reshape(-1, phases).mean(1).real


def test_plm_dispersion_guard():
    """No single wave may grow: the imaginary part stays at or below 1e-12 at every resolvable wavenumber."""
    phi, growth = growth_rates(None)
    assert np.all(growth <= 1e-12), (phi[np.argmax(growth)], growth.max())
    assert growth.min() < -0.1, "a limited scheme must damp the shortest waves"


def test_dispersion_guard_catches_an_over_sharpened_limiter():
    """Positive control, from docs/EVIDENCE.md item 11: with (th, k4) = (2.6, 1.6) long waves grow, for phi below about 0.32."""
    phi, growth = growth_rates([2.6, 1.6])
    assert growth.max() > 1e-12
    assert phi[growth > 1e-12].max() < 0.5


@BOTH
@pytest.mark.parametrize("problem", ["lax", "strong_shock", "collision", "double_rarefaction", "leblanc"])
def test_errors_fall_on_shock_tubes(name, problem):
    """Beyond Gate 1: the other Riemann problems must converge to the exact solution, on every refinement."""
    errors = []
    for n in (100, 200, 400):
        out, faces = solve(name, problem, n)
        assert out.ok
        p = PROBLEMS[problem]
        errors.append(metrics.E1(np.asarray(out.U)[0], p.exact(faces, p.t_end)[0]))
    assert errors[0] > errors[1] > errors[2], errors


# ---------------------------------------------------------------- precision and batching


@BOTH
def test_float32_stays_float32_and_agrees_with_float64(name):
    p = PROBLEMS["sod"]
    U0, run = p.initial(p.faces(200)), solver("march").run
    scheme = solver("schemes").SCHEMES[name]
    single = run(jnp.asarray(U0, jnp.float32), 1 / 200, p.t_end, 1.4, scheme)  # plain Python numbers, default parameters
    double = run(jnp.asarray(U0, jnp.float64), 1 / 200, p.t_end, 1.4, scheme)
    assert single.U.dtype == jnp.float32 and double.U.dtype == jnp.float64
    assert single.ok and double.ok
    # About 150 steps, each with a few float32 round-offs of 6e-8.
    assert np.max(np.abs(np.asarray(single.U, float) - np.asarray(double.U))) <= 2e-4
    assert metrics.E1(np.asarray(single.U)[0], np.asarray(double.U)[0]) <= 1e-5


def test_package_never_enables_x64():
    code = (
        "import jax, jax.numpy as jnp\n"
        "from shocklab import bench, euler, march, riemann, schemes\n"
        "for name in ('plm', 'weno5'):\n"
        "    U = jnp.where(jnp.arange(100) < 50, jnp.array([1., 0., 2.5])[:, None], jnp.array([.125, 0., .25])[:, None])\n"
        "    out = march.run(U, 0.01, 0.2, 1.4, schemes.SCHEMES[name])\n"
        "    assert out.ok and out.U.dtype == jnp.float32\n"
        "assert not jax.config.jax_enable_x64\n"
    )
    done = subprocess.run([sys.executable, "-W", "error::UserWarning", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]


@BOTH
def test_batched_runs_equal_single_runs(name):
    """Members need different numbers of steps, so finished ones must wait without changing."""
    problems = [PROBLEMS[n] for n in ("sod", "lax", "strong_shock", "collision")]
    U0 = np.stack([p.initial(p.faces(100)) for p in problems])
    times = np.array([p.t_end for p in problems])
    batch = jax.vmap(lambda U, t: march(name, U, 0.01, t))(jnp.asarray(U0), jnp.asarray(times))
    assert np.all(np.asarray(batch.ok))
    for i, p in enumerate(problems):
        one = march(name, U0[i], 0.01, p.t_end)
        assert int(one.steps) == int(batch.steps[i]) and float(one.t) == float(batch.t[i])
        scale = np.abs(np.asarray(one.U)).max(1, keepdims=True)
        assert np.all(np.abs(np.asarray(one.U) - np.asarray(batch.U[i])) <= 1e-12 * scale)


def test_batched_parameters_equal_single_runs():
    params = np.array([[1.0, 0.0], [2.0, 1.0], [1.5, 0.5]])
    U0 = PROBLEMS["sod"].initial(np.linspace(0, 1, 101))
    batch = jax.vmap(lambda q: march("plm", U0, 0.01, 0.2, params=q).U)(jnp.asarray(params))
    for i, q in enumerate(params):
        np.testing.assert_allclose(march("plm", U0, 0.01, 0.2, params=q).U, batch[i], rtol=0, atol=1e-12)
    assert np.max(np.abs(batch[0] - batch[1])) > 1e-3, "the parameters must matter"


# ---------------------------------------------------------------- derivatives


def tube(q):
    """A Riemann problem on 100 cells whose left pressure, left density and right velocity are q."""
    left = jnp.arange(100) < 50
    rho, u, p = jnp.where(left, q[1], 0.125), jnp.where(left, 0.0, q[2]), jnp.where(left, q[0], 0.1)
    return jnp.stack([rho, rho * u, p / 0.4 + 0.5 * rho * u * u])


WEIGHT = jnp.asarray(np.sin(np.arange(300.0)).reshape(3, 100))


STEP, NOISE = 1e-7, 1e-6  # the results carry round-off near 1e-13, which a difference quotient divides by the step


def one_sided(f, q, e):
    q = jnp.asarray(q, dtype=float)
    exact = float(jax.jvp(f, (q,), (jnp.asarray(e),))[1])
    here, ahead, behind = float(f(q)), float(f(q + STEP * e)), float(f(q - STEP * e))
    return exact, (here - behind) / STEP, (ahead - here) / STEP


def assert_matches_central_difference(f, q):
    """The step is small because a limiter that changes branch inside it adds an error proportional to the step."""
    for e in np.eye(len(q)):
        exact, behind, ahead = one_sided(f, q, e)
        assert exact == pytest.approx(0.5 * (behind + ahead), rel=1e-6, abs=NOISE)


@BOTH
def test_derivative_with_respect_to_the_initial_state(name):
    assert_matches_central_difference(lambda q: jnp.sum(WEIGHT * march(name, tube(q), 0.01, 0.15).U), [1.03, 0.97, -0.11])


@BOTH
def test_derivative_with_respect_to_a_velocity_at_rest(name):
    """At rest |u| has a kink, so the two one-sided derivatives may differ. The solver must return a value between them."""
    f = lambda q: jnp.sum(WEIGHT * march(name, tube(jnp.array([1.0, 1.0, 0.0]) + q * jnp.array([0.0, 0.0, 1.0])), 0.01, 0.15).U)
    exact, behind, ahead = one_sided(lambda q: f(q[0]), [0.0], np.array([1.0]))
    assert min(behind, ahead) - NOISE <= exact <= max(behind, ahead) + NOISE
    assert ahead == pytest.approx(behind, rel=1e-3), "the kink itself is weak, so the bracket is a real constraint"


@pytest.mark.parametrize("params", [[1.7, 0.8], [2.0, 1.0]])
def test_derivative_with_respect_to_plm_parameters(params):
    U0 = tube(jnp.array([1.0, 1.0, 0.0]))
    assert_matches_central_difference(lambda q: jnp.sum(WEIGHT * march("plm", U0, 0.01, 0.15, params=q).U), params)


@BOTH
def test_derivative_with_respect_to_gamma(name):
    U0 = tube(jnp.array([1.0, 1.0, 0.0]))
    assert_matches_central_difference(lambda q: jnp.sum(WEIGHT * march(name, U0, 0.01, 0.15, gamma=q[0]).U), [1.4])


@BOTH
def test_derivative_on_a_symmetry_kink(name):
    """Two streams collide head on. Symmetry holds the middle face on the kink of |u| and of the contact choice throughout."""
    def f(q):
        x = jnp.arange(100) - 49.5
        u, one = -q[0] * jnp.sign(x), jnp.ones(100)
        U = march(name, jnp.stack([one, u, one / 0.4 + 0.5 * u * u]), 0.01, 0.1).U
        return jnp.sum(WEIGHT * U)

    assert_matches_central_difference(f, [0.7])


@BOTH
def test_derivative_in_uniform_flow_is_finite_and_consistent(name):
    """Every slope and every smoothness indicator is exactly zero here, so an unguarded division would give NaN."""
    def f(q):
        one = jnp.ones(50)
        U = march(name, jnp.stack([q[0] * one, q[0] * q[1] * one, (q[2] / 0.4 + 0.5 * q[0] * q[1] ** 2) * one]), 0.02, 0.1, bc="periodic").U
        return jnp.sum(U * jnp.array([[1.0], [2.0], [3.0]]))

    assert_matches_central_difference(f, [1.3, 0.4, 0.9])


def test_plm_derivative_at_a_limiter_kink_is_a_valid_choice():
    """Perturb uniform flow by a density bump, one step. All slopes sit on the kink of the limiter.

    With Courant number c, the new density is r[j] - c (r[j] - r[j-1]) + c (1-c)/2 (s[j-1] - s[j]), where s are the limited
    slopes. A limiter bounded by th times the one-sided differences has generalised derivatives s in the hull of 0, th*left
    and th*right, th = 2. The derivative that the solver picks must lie in that range, for every cell.
    """
    r, c = np.array([0, 0, 0, 0, 1, 2, 3, 0, 0, 0, 0, 0, -1, 1, 0, 0, 0, 0, 0, 0], float), 0.1
    direction = jnp.asarray(np.stack([r, r, 0.5 * r]))  # at velocity 1 and constant pressure
    U0 = jnp.asarray(np.repeat(conserved(1.0, 1.0, 1.0)[:, None], r.size, 1))
    f = lambda U: march("plm", U, 1.0, c, bc="periodic", ramp=False).U[0]
    got = np.asarray(jax.jvp(f, (U0,), (direction,))[1])
    before, after = r - np.roll(r, 1), np.roll(r, -1) - r
    corners = np.stack([0 * r, 2 * before, 2 * after])
    low, high = corners.min(0), corners.max(0)
    first_order, half = r - c * before, 0.5 * c * (1 - c)
    assert np.all(got >= first_order + half * (np.roll(low, 1) - high) - 1e-12)
    assert np.all(got <= first_order + half * (np.roll(high, 1) - low) + 1e-12)
    # Along this line the true one-sided derivatives agree, and they respect the same bounds.
    step = 1e-4
    ahead, behind = ((np.asarray(f(U0 + s * direction)) - 1) / s for s in (step, -step))
    np.testing.assert_allclose(ahead, behind, atol=20 * step)
    assert np.all(ahead >= first_order + half * (np.roll(low, 1) - high) - 20 * step)


# ---------------------------------------------------------------- failure reporting


@BOTH
def test_unphysical_input_is_reported(name):
    good = PROBLEMS["sod"].initial(np.linspace(0, 1, 101))
    assert march(name, good, 0.01, 0.2).ok
    for row, value in ((0, np.nan), (2, np.nan), (0, -1.0), (2, -0.1)):  # NaNs, negative density, negative pressure
        bad = good.copy()
        bad[row, 30] = value
        assert not march(name, bad, 0.01, 0.2).ok, (row, value)


@BOTH
def test_blow_up_is_reported(name):
    """Ten times the stable time step must fail, and the run must still end."""
    out = march(name, PROBLEMS["strong_shock"].initial(np.linspace(0, 1, 101)), 0.01, 0.012, cfl=10.0, ramp=False)
    assert not out.ok


@BOTH
def test_ok_means_physical_and_finished(name):
    """Streams that separate faster than the vacuum limit. A scheme may survive or fail, but it must say which."""
    x = (np.arange(100) + 0.5) / 100
    out = march(name, conserved(1.0, np.where(x < 0.5, -10.0, 10.0), 0.4), 0.01, 0.02)
    if out.ok:
        assert is_physical(out.U) and float(out.t) == pytest.approx(0.02)


@BOTH
def test_a_failed_member_does_not_spoil_its_batch(name):
    good = PROBLEMS["sod"].initial(np.linspace(0, 1, 101))
    bad = good.copy()
    bad[0, 30] = np.nan
    batch = jax.vmap(lambda U: march(name, U, 0.01, 0.2))(jnp.asarray(np.stack([good, bad, good])))
    assert np.asarray(batch.ok).tolist() == [True, False, True]
    np.testing.assert_allclose(batch.U[2], march(name, good, 0.01, 0.2).U, rtol=0, atol=1e-12)


# ---------------------------------------------------------------- bookkeeping


def test_schemes_are_static_and_named():
    schemes = solver("schemes")
    assert {"plm", "weno5"} <= set(schemes.SCHEMES)
    assert {"llf", "hll", "hllc", "exact"} <= set(solver("riemann").RIEMANN)
    for name, scheme in schemes.SCHEMES.items():
        assert scheme.name == name and hash(scheme) == hash(schemes.SCHEMES[name]) and 0 < scheme.cfl <= 1
        with pytest.raises(Exception):
            scheme.cfl = 0.5
        assert jnp.issubdtype(default_params(name).dtype, jnp.floating)


def test_results_are_appended(tmp_path):
    append, path = solver("bench").append_result, tmp_path / "out.jsonl"
    append({"a": 1}, path)
    append({"b": 2.5}, path)
    assert [json.loads(line) for line in path.read_text().splitlines()] == [{"a": 1}, {"b": 2.5}]


def test_timing_record_can_be_stored(tmp_path):
    """The interface fixes no field names, so this checks only that a record exists and survives storage unchanged."""
    bench, path = solver("bench"), tmp_path / "out.jsonl"
    record = bench.time_scheme(PROBLEMS["sod"], solver("schemes").SCHEMES["plm"], 64, jnp.float32, repeats=7)
    bench.append_result(record, path)
    assert record and json.loads(path.read_text()) == record
