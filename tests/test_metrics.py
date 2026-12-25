"""Error measures of docs/PROTOCOL.md section 1, on data whose error is known by construction."""
import numpy as np
import pytest

from shocklab import metrics
from shocklab.exact.riemann import sample, waves
from shocklab.problems import PROBLEMS, WaveJump, expansion

SOD = PROBLEMS["sod"]
LEFT, RIGHT, X0 = SOD.states


def test_E1_and_E_GR_by_hand():
    rho, ref = np.array([1.0, 2.0, 5.0]), np.array([2.0, 2.0, 4.0])
    assert metrics.E1(rho, ref) == pytest.approx(2 / 8)
    assert metrics.E_GR(rho, ref) == pytest.approx((1 / 2 + 0 + 1 / 4) / 3)


def test_only_E_GR_sees_the_thin_gas():
    """The reason the protocol has both: a 100% error in gas of density 1e-6 is invisible to E1."""
    ref = np.array([1.0, 1.0, 1e-6, 1e-6])
    rho = ref * [1, 1, 2, 2]
    assert metrics.E1(rho, ref) < 2e-6 and metrics.E_GR(rho, ref) == pytest.approx(0.5)


def test_failed_runs_are_not_hidden():
    bad, ref = np.array([1.0, np.nan, 1.0]), np.ones(3)
    assert np.isnan(metrics.E1(bad, ref)) and np.isnan(metrics.E_GR(bad, ref))
    assert np.isnan(metrics.overshoot(bad, np.array([1.0, 2.0, 1.0])))
    assert np.isnan(metrics.E_region(bad, ref, np.linspace(0, 1, 4), (-1, 1), 0.5, 1.0))
    with pytest.raises(ValueError):
        metrics.shock_position(bad, np.linspace(0, 1, 4), 2.0, 1.0)
    with pytest.raises(ValueError):
        metrics.E1(np.ones(3), np.ones(4))


@pytest.mark.parametrize("problem", [PROBLEMS[n] for n in ("sod", "lax", "strong_shock", "leblanc", "expansion_4", "expansion_6")] + [expansion(8)])
@pytest.mark.parametrize("n", [100, 101, 1600])
def test_shock_position_of_the_exact_solution(problem, n):
    """The exact averages hold the shock inside one cell, so the measured position is right to one cell width."""
    left, right, x0 = problem.states
    faces, t = problem.faces(n), problem.t_end
    rho = problem.exact(faces, t)[0]
    travelled = waves(left, right, problem.gamma).right_head * t
    assert metrics.x_shock(rho, faces, left, right, problem.gamma, x0, t) <= (faces[1] - faces[0]) / travelled
    flip = lambda s: (s[0], -s[1], s[2])
    mirrored = metrics.x_shock(rho[::-1], -faces[::-1], flip(right), flip(left), problem.gamma, -x0, t, side="left")
    assert mirrored == pytest.approx(metrics.x_shock(rho, faces, left, right, problem.gamma, x0, t), abs=1e-12)


def test_x_shock_measures_a_known_displacement():
    """The solution at 1.1 t has its shock 10% too far along."""
    faces, t = np.linspace(0, 1, 2001), SOD.t_end
    travelled = waves(LEFT, RIGHT, 1.4).right_head * t
    late = metrics.x_shock(SOD.exact(faces, 1.1 * t)[0], faces, LEFT, RIGHT, 1.4, X0, t)
    assert late == pytest.approx(0.1, abs=(1 / 2000) / travelled)


def test_shock_position_is_invalid_near_a_boundary():
    faces = np.linspace(0, 1, 11)
    step = lambda i: np.where(np.arange(10) < i, 4.0, 1.0)  # density crosses at face i
    for i in (3, 5, 7):
        assert metrics.shock_position(step(i), faces, 4.0, 1.0) == pytest.approx(i / 10)
        assert metrics.shock_position(step(10 - i)[::-1], faces, 4.0, 1.0, -1) == pytest.approx(i / 10)
    for i in (1, 2, 8, 9, 10):  # within two cells of either end, or gone
        with pytest.raises(ValueError, match="invalid"):
            metrics.shock_position(step(i), faces, 4.0, 1.0)
        with pytest.raises(ValueError, match="invalid"):
            metrics.shock_position(step(i)[::-1], faces, 4.0, 1.0, -1)
    with pytest.raises(ValueError, match="never"):
        metrics.shock_position(np.ones(10), faces, 4.0, 1.0)


def test_region_windows_follow_the_protocol():
    w, windows = waves(LEFT, RIGHT, 1.4), metrics.region_windows(LEFT, RIGHT, 1.4)
    half = 0.1 * (w.right_head - w.contact)
    assert windows == {
        "contact": pytest.approx((w.contact - half, w.contact + half)),
        "fan_left": pytest.approx((w.left_head - half, w.left_tail + half)),
        "shock_right": pytest.approx((w.right_head - half, w.right_head + half)),
    }
    assert set(metrics.region_windows(*PROBLEMS["collision"].states[:2], 1.4)) == {"contact", "shock_left", "shock_right"}
    with pytest.raises(ValueError):
        metrics.region_windows(*PROBLEMS["double_rarefaction"].states[:2], 1.4)


def test_region_error():
    t = SOD.t_end
    windows = metrics.region_windows(LEFT, RIGHT, 1.4)
    shock = windows["shock_right"]
    for n in (100, 1000):
        faces = np.linspace(0, 1, n + 1)
        ref = SOD.exact(faces, t)[0]
        # A window over the whole domain gives E1 itself, and a uniform 3% error reads 3% in every window.
        assert metrics.E_region(1.1 * ref, ref, faces, (-9, 9), X0, t) == pytest.approx(metrics.E1(1.1 * ref, ref))
        assert metrics.E_region(1.03 * ref, ref, faces, shock, X0, t) == pytest.approx(0.03)
        # An error confined to the fan is not blamed on the shock.
        wrong = np.where(faces[1:] < 0.5, 1.5 * ref, ref)
        assert metrics.E_region(wrong, ref, faces, shock, X0, t) == 0
        # The window has a fixed physical width, so an error spread evenly over it does not depend on the grid.
        assert metrics.E_region(ref + 0.01, ref, faces, windows["contact"], X0, t) == pytest.approx(
            0.01 * 2 / (0.42632 + 0.26557), rel=1e-4)
    with pytest.raises(ValueError):
        metrics.E_region(ref, ref, faces, (50, 60), X0, t)


def test_overshoot():
    exact = np.array([1.0, 3.0, 2.0])
    assert metrics.overshoot([1.2, 2.9, 2.0], exact) == 0
    assert metrics.overshoot([1.0, 3.5, 2.0], exact) == pytest.approx(0.25)
    assert metrics.overshoot([0.6, 3.5, 2.0], exact) == pytest.approx(0.25)
    assert metrics.overshoot([0.2, 3.5, 2.0], exact) == pytest.approx(0.4)


def test_conservation_drift():
    faces = np.linspace(0, 1, 101)
    start, end = SOD.initial(faces), SOD.exact(faces, SOD.t_end)
    inflow = SOD.t_end * np.array([0, 1.0 - 0.1, 0])  # only pressure acts on the ends
    assert np.all(metrics.conservation_drift(start, end, 0.01, inflow) <= 1e-15)
    assert metrics.conservation_drift(start, end, 0.01)[1] > 0.1  # forgetting the boundary flux is visible
    leak = end * np.array([[1 - 1e-9], [1], [1 + 2e-9]])
    drift = metrics.conservation_drift(start, leak, 0.01, inflow)
    assert drift == pytest.approx([1e-9, 0, 2e-9], rel=1e-5, abs=1e-15)


def test_observed_order():
    n = np.array([50, 100, 200, 400])
    np.testing.assert_allclose(metrics.observed_order(3.0 * n**-1.7), 1.7)
    np.testing.assert_allclose(metrics.observed_order([9.0, 1.0, 1 / 9], refinement=3), 2)
    with pytest.raises(ValueError, match="three"):
        metrics.observed_order([1.0, 0.25])


def test_jump_transfer_reads_known_errors():
    dt, x_up, x_down = WaveJump.period / 200, -0.06, 0.06
    t = dt * (np.arange(1200) + 1)
    up = WaveJump.point(x_up, t)
    exact = metrics.jump_transfer(dt, up, WaveJump.point(x_down, t), x_up, x_down)
    assert exact == pytest.approx({"amplitude": 0, "phase": 0, "total": 0}, abs=1e-13)
    # A wave 20% too weak that arrives 0.1 rad late, with a harmonic that the Fourier analysis must ignore.
    down = 2 + 0.16 * np.sin(4 * np.pi * (x_down - t) + 0.1) + 0.05 * np.sin(8 * np.pi * t)
    got = metrics.jump_transfer(dt, up, down, x_up, x_down)
    assert got == pytest.approx({"amplitude": -0.2, "phase": 0.1, "total": abs(0.8 * np.exp(0.1j) - 1)}, abs=1e-13)
    # Exact cell averages carry no error once their width is given.
    h = 0.04
    means = [np.array([WaveJump.average([x - h / 2, x + h / 2], s)[0] for s in t]) for x in (x_up, x_down)]
    averaged = metrics.jump_transfer(dt, *means, x_up, x_down, cell_width=h)
    assert averaged["total"] == pytest.approx(0, abs=1e-13)
    with pytest.raises(ValueError):
        metrics.jump_transfer(0.013, up, down, x_up, x_down)


def limited(kind):
    def slope(v):
        a, b = v[1:-1] - v[:-2], v[2:] - v[1:-1]
        pick = lambda x, y: np.where(x * y > 0, np.sign(x) * np.minimum(np.abs(x), np.abs(y)), 0)
        if kind == "upwind":
            return 0 * a
        if kind == "minmod":
            return pick(a, b)
        s, t = pick(2 * a, b), pick(a, 2 * b)
        return np.where(np.abs(s) > np.abs(t), s, t)  # superbee

    return slope


@pytest.mark.slow
@pytest.mark.parametrize("kind, total", [("upwind", 0.40), ("minmod", 0.23), ("superbee", 0.39)])
def test_jump_metric_reproduces_zhao_et_al(kind, total):
    """The protocol's own check: known total errors at downstream reduced wavenumber 0.5, read off Zhao et al. Fig. 6."""
    slope = limited(kind)
    half = round(2 / (0.5 / WaveJump.wavenumbers[1]))
    n, h = 2 * half, 2 / half
    steps = int(np.ceil(WaveJump.period * WaveJump.splitting_speed / (WaveJump.max_courant * h)))
    dt = WaveJump.period / steps
    x = -2 + (np.arange(-2, n + 2) + 0.5) * h
    c = np.where(x < 0, *WaveJump.speeds)

    def rhs(u, t):
        full = np.concatenate([WaveJump.point(x[:2], t), u, u[-1:], u[-1:]])
        right, left = 0.5 * (c + 2) * full, 0.5 * (c - 2) * full  # Lax-Friedrichs splitting with speed 2
        F = (right[1:-1] + 0.5 * slope(right))[:-1] + (left[1:-1] - 0.5 * slope(left))[1:]
        return -(F[1:] - F[:-1]) / h

    u, series = WaveJump.point(x[2:-2], 0.0), []
    for k in range(WaveJump.periods * steps):
        t = k * dt
        a = u + dt * rhs(u, t)
        b = 0.75 * u + 0.25 * (a + dt * rhs(a, t + dt))
        u = u / 3 + 2 / 3 * (b + dt * rhs(b, t + 0.5 * dt))
        series.append((u[half - 2], u[half + 1]))
    up, down = np.array(series).T
    got = metrics.jump_transfer(dt, up, down, -1.5 * h, 1.5 * h)
    assert got["total"] == pytest.approx(total, abs=0.01)  # the figure can be read to about two digits
