"""Stage 2 schemes, checked against a second implementation in plain NumPy and against properties proved in the papers.

Written from docs/INTERFACE.md, docs/PROTOCOL.md and the papers, before reading the solver. Sources of the formulas:
Colella & Woodward 1984 (CW84), Colella & Sekora 2008 (CS08, restated in arXiv 0903.4200 and 2402.16706), Suresh & Huynh 1997
(SH97, restated in arXiv 2012.09905), Jiang & Shu 1996, Borges et al. 2008, Fu, Hu & Adams 2016 (restated in arXiv 2003.09145).

Most of the time goes into compiling. Every run of a scheme shares one program per boundary condition, see `tube` and `box`, so to
split this file over processes, split it by scheme name (-k), not by test.
"""
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from solver_api import MIRROR, conserved, default_params, is_physical, solve, solver

from shocklab import metrics
from shocklab.problems import PROBLEMS, WaveJump

EPS = {np.float64: np.finfo(np.float64).eps, np.float32: np.finfo(np.float32).eps}
WINDOW = np.lib.stride_tricks.sliding_window_view

# ---------------------------------------------------------------- the papers' formulas, on stencils Q[..., 5] = a, b, c, d, e
#                                                                  around cell c, returning the value at the edge between c and d


def same_sign_min(first, *others):
    """sign(first) * min(|first|, |others|...) if all have one sign, else 0. This is minmod, and also CS08 Eqs. (18), (22)."""
    v = np.stack(np.broadcast_arrays(first, *others))
    same = np.all(v > 0, 0) | np.all(v < 0, 0)
    return np.where(same, np.sign(first) * np.abs(v).min(0), 0 * first)


def plm(Q, th, k4):
    """Fourth-order monotonised slopes of Colella 1985. (th, k4) = (1, 0) is minmod and (2, 0) is monotonised central."""
    a, b, c, d, e = np.moveaxis(Q, -1, 0)
    limited = lambda l, m, r: same_sign_min((r - l) / 2, th * (m - l), th * (r - m))
    central = (d - b) / 2
    wide = central + k4 * (2 * central - limited(a, b, c) - limited(c, d, e)) / 6
    room = same_sign_min(th * (c - b), th * (d - c))
    return c + np.sign(room) * np.minimum(np.maximum(np.sign(room) * wide, 0), np.abs(room)) / 2


def cw84_monotone(c, left, right):
    """CW84 Eq. (1.10): the parabola through (left, right) with mean c may have no extremum inside the cell."""
    gap, off = right - left, c - (left + right) / 2
    new_left = np.where(gap * off > gap**2 / 6, 3 * c - 2 * right, left)
    new_right = np.where(-(gap**2) / 6 > gap * off, 3 * c - 2 * left, right)
    flat = (right - c) * (c - left) <= 0
    return np.where(flat, c, new_left), np.where(flat, c, new_right)


def ppm84(Q, th=2.0):
    a, b, c, d, e = np.moveaxis(Q, -1, 0)
    slope = lambda l, m, r: same_sign_min((r - l) / 2, th * (m - l), th * (r - m))  # Eq. (1.8)
    face = lambda ll, l, r, rr: l + (r - l) / 2 - (slope(l, r, rr) - slope(ll, l, r)) / 6  # Eq. (1.6)
    return cw84_monotone(c, face(a, b, c, d), face(b, c, d, e))[1]


def ppm08(Q, C=1.25, factor=1 / 6, either=True):
    """`factor` belongs to Eq. (19), `either` is the "or" of Eq. (20). Away from extrema this uses CW84 Eq. (1.10), the "standard
    geometric limiter" of the abstract. CS08 also offers a looser bound there, their Eq. (26), which is not this scheme."""
    a, b, c, d, e = np.moveaxis(Q, -1, 0)

    def face(ll, l, r, rr):
        f = 7 * (l + r) / 12 - (ll + rr) / 12  # Eq. (16)
        lim = same_sign_min(3 * (l - 2 * f + r), C * (ll - 2 * l + r), C * (l - 2 * r + rr))  # Eqs. (17), (18)
        inside = (np.minimum(l, r) <= f) & (f <= np.maximum(l, r))  # Eq. (13)
        return np.where(inside, f, (l + r) / 2 - factor * lim)  # Eq. (19)

    left, right = face(a, b, c, d), face(b, c, d, e)
    tests = (right - c) * (c - left) <= 0, (d - c) * (c - b) <= 0
    extremum = tests[0] | tests[1] if either else tests[0] & tests[1]
    curve = 6 * (left - 2 * c + right)  # Eq. (21)
    lim = same_sign_min(curve, C * (a - 2 * b + c), C * (b - 2 * c + d), C * (c - 2 * d + e))  # Eq. (22)
    at_extremum = c + (right - c) * lim / np.where(curve == 0, 1, curve)  # Eq. (23)
    return np.where(extremum, at_extremum, cw84_monotone(c, left, right)[1])


def candidates(Q):
    """The three third-order values, their smoothness indicators, and the linear weights (Jiang & Shu 1996)."""
    a, b, c, d, e = np.moveaxis(Q, -1, 0)
    q = np.stack([(2 * a - 7 * b + 11 * c) / 6, (-b + 5 * c + 2 * d) / 6, (2 * c + 5 * d - e) / 6])
    beta = np.stack([
        13 * (a - 2 * b + c) ** 2 / 12 + (a - 4 * b + 3 * c) ** 2 / 4,
        13 * (b - 2 * c + d) ** 2 / 12 + (b - d) ** 2 / 4,
        13 * (c - 2 * d + e) ** 2 / 12 + (3 * c - 4 * d + e) ** 2 / 4])
    tenth = np.asarray(1, Q.dtype) / 10
    return q, beta, np.stack([tenth, 6 * tenth, 3 * tenth]).reshape(3, *[1] * (Q.ndim - 1))


def blend(weights, q):
    return (weights * q).sum(0) / weights.sum(0)


def weno_js(Q, eps=1e-6):
    q, beta, d = candidates(Q)
    return blend(d / (eps + beta) ** 2, q)


def weno_z(Q, eps=1e-40, power=2):
    q, beta, d = candidates(Q)
    return blend(d * (1 + (np.abs(beta[0] - beta[2]) / (beta + eps)) ** power), q)


def teno(Q, eps=1e-6, cut=1e-6, power=6):
    q, beta, d = candidates(Q)
    gamma = (1 + np.abs(beta[0] - beta[2]) / (beta + eps)) ** power
    return blend(d * (gamma / gamma.sum(0) >= cut), q)


def linear5(Q):
    a, b, c, d, e = np.moveaxis(Q, -1, 0)
    return (2 * a - 13 * b + 47 * c + 27 * d - 3 * e) / 60


def mp_limit(Q, value, alpha):
    """SH97, Eqs. (9)-(23) of arXiv 2012.09905."""
    a, b, c, d, e = np.moveaxis(Q, -1, 0)
    bend = [a - 2 * b + c, b - 2 * c + d, c - 2 * d + e]
    m4 = lambda x, y: same_sign_min(4 * x - y, 4 * y - x, x, y)
    middle = (c + d) / 2 - m4(bend[1], bend[2]) / 2
    upper = c + alpha * (c - b)
    curved = c + (c - b) / 2 + 4 * m4(bend[1], bend[0]) / 3
    low = np.maximum(np.minimum(np.minimum(c, d), middle), np.minimum(np.minimum(c, upper), curved))
    high = np.minimum(np.maximum(np.maximum(c, d), middle), np.maximum(np.maximum(c, upper), curved))
    simple = c + same_sign_min(d - c, alpha * (c - b))
    return np.where((value - c) * (value - simple) <= 0, value, value + same_sign_min(low - value, high - value))


def mp5(Q, alpha=4.0):
    return mp_limit(Q, linear5(Q), alpha)


def mpweno5(Q, alpha=2.0, eps=1e-6):
    return mp_limit(Q, weno_js(Q, eps), alpha)


PLM = lambda Q: plm(Q, 2.0, 1.0)
FORMULA = {
    "plm_minmod": lambda Q: Q[..., 2] + same_sign_min(Q[..., 2] - Q[..., 1], Q[..., 3] - Q[..., 2]) / 2,
    "plm_mc": lambda Q: Q[..., 2] + same_sign_min(Q[..., 3] - Q[..., 1], 4 * (Q[..., 2] - Q[..., 1]), 4 * (Q[..., 3] - Q[..., 2])) / 4,
    "plm_rk2": PLM, "plm_rk3": PLM, "plm_llf": PLM, "plm_hll": PLM, "plm_exact": PLM,
    "ppm84": ppm84, "ppm08": ppm08, "ppm08_rk3": ppm08,
    "weno5z": weno_z, "teno5": teno, "mp5": mp5, "mpweno5": mpweno5, "fv_weno5": weno_js, "fv_weno5z": weno_z,
}  # fmt: skip
NEW = pytest.mark.parametrize("name", FORMULA)
RECON = ["plm_minmod", "plm_mc", "ppm84", "ppm08", "weno5z", "teno5", "mp5", "mpweno5", "fv_weno5", "fv_weno5z"]  # one of each
EACH = pytest.mark.parametrize("name", RECON)


@lru_cache(maxsize=None)
def edge_function(name):
    schemes = solver("schemes")
    return jax.jit(lambda Q, params: schemes.scalar_edge(schemes.SCHEMES[name], Q, params))


def edge(name, Q):
    """The solver's edge values, with its default parameters in the precision of Q."""
    return np.asarray(edge_function(name)(jnp.asarray(Q), default_params(name, Q.dtype)))


def on_windows(formula, Q):
    return formula(WINDOW(Q, 5, axis=-1))


# ---------------------------------------------------------------- 1. the solver against the formulas


def stencils():
    """Families of 5-cell stencils. Mean 1, or no mean, and amplitudes over ten decades each way where eps matters."""
    r, m, j = np.random.default_rng(5), 20_000, np.arange(5) - 2.0
    column = lambda low, high: r.uniform(low, high, (m, 1))
    side = np.where(j < r.integers(-1, 3, (m, 1)), 0.0, 1.0)
    noise = r.normal(size=(m, 5))
    smooth = np.sin(column(0, 2 * np.pi) + 10 ** column(-2, 0) * j)
    jump = side * column(-1, 1) + 10 ** column(-10, 0) * noise
    bump = 10 ** column(-4, 0) * ((j - column(-2, 2)) ** 2 + 10 ** column(-6, 0) * noise)
    ramp = np.cumsum(10 ** r.uniform(-4, 0, (m, 5)), axis=1) * r.choice([-1, 1], (m, 1))
    return {
        "smooth": 1 + 0.5 * smooth, "near_jump": jump, "extremum": 1 + bump, "monotone": ramp, "rough": noise,
        "scales": 10 ** column(-10, 10) * np.concatenate([smooth[: m // 4], jump[: m // 4], bump[: m // 4], noise[: m // 4]]),
        "constant": np.repeat(10 ** column(-10, 10), 5, 1), "linear": column(-1, 1) + column(-1, 1) * j,
    }  # fmt: skip


STENCILS = stencils()
# The edge value is a sum of about ten products, and round-off in a smoothness indicator enters through the weights, up to
# twelve times for the sixth power in TENO5. test_round_off_of_the_formulas shows that the formulas themselves need half of it.
ULPS = 64


@lru_cache(maxsize=None)
def edges_of_stencils(name):
    """The solver's values for all families, from one call."""
    return dict(zip(STENCILS, np.split(edge(name, np.concatenate(list(STENCILS.values())))[:, 0], len(STENCILS))))


def differs(got, expected, Q, ulps=ULPS, dtype=np.float64):
    return np.abs(got - expected) > ulps * EPS[dtype] * np.abs(Q).max(-1)


def worst(got, expected, Q):
    i = np.argmax(np.abs(got - expected) / np.abs(Q).max(-1))
    return f"stencil {Q[i].tolist()}: solver {got[i]!r}, paper {expected[i]!r}"


@EACH
def test_round_off_of_the_formulas(name):
    """Fixes the tolerance without the solver: float64 against 80-bit arithmetic, both in NumPy."""
    if np.finfo(np.longdouble).eps > 1e-18:
        pytest.skip("needs extended precision")
    for family, Q in STENCILS.items():
        exact = FORMULA[name](Q.astype(np.longdouble))
        assert not differs(FORMULA[name](Q), exact, Q, ULPS / 2).any(), family


@NEW
@pytest.mark.parametrize("family", STENCILS)
def test_edge_value_equals_the_formula(name, family):
    Q = STENCILS[family]
    got, expected = edges_of_stencils(name)[family], FORMULA[name](Q)
    wrong = differs(got, expected, Q)
    assert not wrong.any(), f"{wrong.sum()} of {len(Q)} differ. Worst, {worst(got, expected, Q)}"


@EACH
def test_edges_belong_to_the_right_cells(name):
    """Longer rows, with batch dimensions: entry i is the edge between cells i + 2 and i + 3."""
    Q = np.random.default_rng(1).normal(size=(2, 3, 12)).cumsum(-1)
    got = edge(name, Q)
    assert got.shape == (2, 3, 8)
    np.testing.assert_allclose(got, on_windows(FORMULA[name], Q), rtol=0, atol=ULPS * EPS[np.float64] * np.abs(Q).max())


WRONG = {
    "ppm08: 1/3 as misprinted in Eq. (19)": ("ppm08", lambda Q: ppm08(Q, factor=1 / 3)),
    "ppm08: 'and' in Eq. (20)": ("ppm08", lambda Q: ppm08(Q, either=False)),
    "ppm08: C = 1.2": ("ppm08", lambda Q: ppm08(Q, C=1.2)),
    "ppm84: slope bound 1.9": ("ppm84", lambda Q: ppm84(Q, 1.9)),
    "weno5z: first power": ("weno5z", lambda Q: weno_z(Q, power=1)),
    "weno5z: eps 1e-6": ("weno5z", lambda Q: weno_z(Q, eps=1e-6)),
    "teno5: cutoff 1e-5": ("teno5", lambda Q: teno(Q, cut=1e-5)),
    "mp5: alpha = 2": ("mp5", lambda Q: mp5(Q, 2.0)),
    "mpweno5: alpha = 4": ("mpweno5", lambda Q: mpweno5(Q, 4.0)),
}


@pytest.mark.parametrize("case", WRONG)
def test_a_wrong_constant_is_detected(case):
    """Positive control: the comparison above must fail for each of these near misses."""
    name, formula = WRONG[case]
    assert any(differs(edges_of_stencils(name)[family], formula(Q), Q).any() for family, Q in STENCILS.items())


PLATEAU = np.array([2.0, 1.0, 1.0, 2.0, 2.0])  # two equal cells between two jumps, as in the middle of any symmetric collision


def test_cs08_is_discontinuous_on_a_plateau_of_two_cells():
    """Lowering the second cell by one bit moves the CS08 edge value by a third of the jump. This is Eq. (20), not the code.

    By hand: the faces are 5/6 and 3/2, so only the second test, (d - c)(c - b) <= 0, can call the cell an extremum. With b = c it
    does; the second differences 1, 1, -1 disagree in sign, so the cell is flattened to 1. With b one bit lower the data are
    monotone, and CW84 Eq. (1.10) gives 3 * 1 - 2 * 5/6 = 4/3. With "and" in Eq. (20) both give 4/3.
    """
    lower = PLATEAU.copy()
    lower[1] = np.nextafter(1.0, 0.0)
    pair = np.stack([PLATEAU, lower])
    np.testing.assert_allclose(ppm08(pair), [1, 4 / 3], rtol=1e-15)
    np.testing.assert_allclose(edge("ppm08", pair)[:, 0], [1, 4 / 3], rtol=1e-15)
    np.testing.assert_allclose(ppm08(pair, either=False), [4 / 3, 4 / 3], rtol=1e-15)
    for name in ("plm_minmod", "plm_mc", "ppm84", "teno5", "mp5", "mpweno5", "fv_weno5"):
        assert np.ptp(edge(name, pair)) <= ULPS * EPS[np.float64], name


HOMOGENEOUS = pytest.mark.parametrize("name", ["plm_minmod", "plm_mc", "ppm84", "ppm08", "mp5"])


@HOMOGENEOUS
@pytest.mark.parametrize("power", [-60, 60])
def test_scaling_by_a_power_of_two_is_exact(name, power):
    """These formulas hold no dimensional constant, and such a scaling makes no round-off, so every bit must agree."""
    Q = np.concatenate([STENCILS[f] for f in ("smooth", "near_jump", "extremum", "rough")])
    np.testing.assert_array_equal(edge(name, 2.0**power * Q), 2.0**power * edge(name, Q))


@HOMOGENEOUS
def test_shift_and_sign(name):
    Q = np.concatenate([STENCILS[f] for f in ("smooth", "extremum", "monotone", "rough")])
    got = edge(name, Q)[:, 0]
    assert not differs(edge(name, Q + 1.5)[:, 0], got + 1.5, np.abs(Q) + 1.5).any()
    np.testing.assert_array_equal(edge(name, -Q)[:, 0], -got)


@pytest.mark.parametrize("name", ["weno5z", "teno5", "mpweno5", "fv_weno5", "fv_weno5z"])
def test_sign(name):
    Q = np.concatenate([STENCILS[f] for f in ("smooth", "extremum", "monotone", "rough")])
    np.testing.assert_array_equal(edge(name, -Q), -edge(name, Q))


# ---------------------------------------------------------------- 2. exactness and order


def polynomial(coefficients, centre):
    """Averages over five unit cells of a polynomial, and its value at the right edge of the middle one. `centre` is its x."""
    p = np.polynomial.Polynomial(coefficients)
    P, faces = p.integ(), np.asarray(centre)[..., None] + np.arange(6) - 2.5
    return P(faces[..., 1:]) - P(faces[..., :-1]), p(faces[..., 3])


COEFFICIENTS = (1.0, 0.3, 0.01, 1e-3, 1e-4)
EXACT_DEGREE = {name: 4 if name in ("teno5", "mp5") else 3 if "ppm" in name else 1 if "plm" in name else 2 for name in FORMULA}


@pytest.mark.parametrize("name, degree", [(name, d) for name, top in EXACT_DEGREE.items() for d in range(1, top + 1)])
def test_exact_on_polynomials(name, degree):
    """On gently curved monotone data every limiter is inactive. Exact degree: PLM 1, WENO 2 (each candidate is exact, so any
    weights work), PPM 3 (its face value is fourth order), and 4 where the linear fifth-order value is used unchanged."""
    coefficients = COEFFICIENTS[: degree + 1]
    Q, value = polynomial(coefficients, np.linspace(0, 1, 11))
    np.testing.assert_allclose(edge(name, Q)[:, 0], value, rtol=ULPS * EPS[np.float64])


@pytest.mark.parametrize("name", ["ppm08", "ppm08_rk3", "weno5z", "teno5", "mp5", "fv_weno5", "fv_weno5z", "mpweno5"])
def test_a_parabola_is_exact_through_its_extremum(name):
    """The claim of CS08 and SH97. For a parabola all second differences agree, so with C > 1 nothing is limited, and the MP
    interval contains the exact value at every offset. The offsets avoid +-1/2, where two cell averages are equal."""
    offset = np.linspace(-2.03, 2.03, 41)
    Q, value = polynomial((1.0, 0.0, 0.1), offset)
    np.testing.assert_allclose(edge(name, Q)[:, 0], value, rtol=ULPS * EPS[np.float64])


@pytest.mark.parametrize("name", ["plm_minmod", "plm_mc", "ppm84"])
def test_older_limiters_clip_extrema(name):
    """CW84 Eq. (1.10), first case, and any TVD slope: the profile is flat in a cell that is a local extremum."""
    Q, _ = polynomial((1.0, 0.0, 0.1), np.linspace(-0.45, 0.45, 10))
    np.testing.assert_allclose(edge(name, Q)[:, 0], Q[:, 2], rtol=4 * EPS[np.float64])


WAVES = ((1.0, 1.0, 0.0), (0.4, 2.0, 1.1))  # amplitude, wavenumber, phase. No symmetry about its extrema


def smooth_profile(x, derivative=0):
    return sum(a * k**derivative * np.sin(k * x + p + derivative * np.pi / 2) for a, k, p in WAVES)


def smooth_stencil(x, h):
    """Cell averages around the cells centred at x, free of cancellation, and the edge value at x + h/2."""
    centres = np.asarray(x)[..., None] + h * (np.arange(5) - 2)
    return sum(a * np.sinc(k * h / 2 / np.pi) * np.sin(k * centres + p) for a, k, p in WAVES), smooth_profile(np.asarray(x) + h / 2)


def critical_point():
    x = 0.8
    for _ in range(50):
        x -= smooth_profile(x, 1) / smooth_profile(x, 2)
    assert abs(smooth_profile(x, 1)) < 1e-14 and abs(smooth_profile(x, 2)) > 0.5 and abs(smooth_profile(x, 3)) > 0.5
    return x


# Order of the edge value on monotone smooth data and next to a critical point, where f' = 0 and f'' is not.
# PLM: a linear profile is second order; it clips at extrema. PPM: fourth-order face values, which CS08 keeps at extrema.
# WENO5-JS: weights off by O(h^2), and by O(h) at a critical point, times candidates off by O(h^3): 5 and 4 (Henrick et al. 2005,
# Borges et al. 2008; the derivative loses two orders there because errors no longer cancel between faces). WENO-Z with the
# square: O(h^2) at a critical point, so 5. TENO5 and MP5 claim the linear fifth-order value everywhere.
ORDERS = {
    "plm_minmod": (2, None), "plm_mc": (2, None), "ppm84": (4, None), "ppm08": (4, 4), "weno5z": (5, 5), "fv_weno5z": (5, 5),
    "teno5": (5, 5), "mp5": (5, 5), "fv_weno5": (5, 4), "mpweno5": (5, 4),
}  # fmt: skip


def edge_orders(name, points, amplitude=1e3):
    """Largest error over a few points. The amplitude lifts the smoothness indicators far above eps = 1e-6."""
    errors = []
    for h in (0.08, 0.04, 0.02, 0.01):
        Q, exact = smooth_stencil(points(h), h)
        errors.append(np.abs(edge(name, amplitude * Q)[:, 0] / amplitude - exact).max())
    return metrics.observed_order(errors)


@EACH
def test_order_of_the_edge_value(name):
    orders = edge_orders(name, lambda h: np.linspace(-0.3, 0.3, 7))
    assert np.all(orders >= ORDERS[name][0] - 0.2), orders


@pytest.mark.parametrize("name", [n for n in RECON if ORDERS[n][1]])
def test_order_of_the_edge_value_at_a_critical_point(name):
    """Cells whose centre lies at fixed offsets from the critical point, in units of the cell."""
    x = critical_point()
    orders = edge_orders(name, lambda h: x + h * np.array([-1.3, -1.0, -0.3, -0.1, 0.1, 0.3, 1.0, 1.3]))
    assert np.all(orders >= ORDERS[name][1] - 0.2), orders


def linear4(Q):
    return (7 * (Q[..., 2] + Q[..., 3]) - Q[..., 1] - Q[..., 4]) / 12


@pytest.mark.parametrize("name, unlimited", [("teno5", linear5), ("mp5", linear5), ("ppm08", linear4)])
def test_limiter_is_inactive_on_smooth_data(name, unlimited):
    """Stronger than an order: on resolved data the value is the unlimited one, extrema included."""
    for h in (0.08, 0.04, 0.02):
        x = np.concatenate([np.linspace(-0.3, 0.3, 50), critical_point() + h * np.array([-1.3, -1.0, -0.3, -0.1, 0.1, 0.3, 1.0, 1.3])])
        Q = 1e3 * smooth_stencil(x, h)[0]
        assert not differs(edge(name, Q)[:, 0], unlimited(Q), Q).any()


# ---------------------------------------------------------------- 3. bounds and single precision


@pytest.mark.parametrize("name", ["plm_minmod", "plm_mc", "ppm84"])
@pytest.mark.parametrize("family", STENCILS)
def test_edge_lies_between_its_neighbours(name, family):
    """Holds for any data: the slope at most doubles the smaller difference, and CW84 only moves face values towards the mean."""
    Q = STENCILS[family]
    got, slack = edges_of_stencils(name)[family], 4 * EPS[np.float64] * np.abs(Q).max(1)
    assert np.all(got >= np.minimum(Q[:, 2], Q[:, 3]) - slack) and np.all(got <= np.maximum(Q[:, 2], Q[:, 3]) + slack)


@pytest.mark.parametrize("name", ["plm_minmod", "plm_mc", "ppm84", "ppm08", "mp5", "mpweno5"])
def test_monotone_data_stays_monotone(name):
    """For MP5, monotone data make |M4| at most the difference d - c, so the interval of SH97 shrinks to [c, d]. For CS08, the
    face stays within C/6 < 1/2 of the middle, and the cell limiter then only moves it towards the mean."""
    Q = np.concatenate([STENCILS["monotone"], np.sort(STENCILS["rough"], 1), np.sort(STENCILS["near_jump"], 1)])
    got, slack = edge(name, Q)[:, 0], 8 * EPS[np.float64] * np.abs(Q).max(1)
    assert np.all(got >= np.minimum(Q[:, 2], Q[:, 3]) - slack) and np.all(got <= np.maximum(Q[:, 2], Q[:, 3]) + slack)


def hard_rows():
    """Rows that overflow or underflow float32 when squared twice: jumps of 1e10, tiny values, zeros, constants."""
    steps = [np.where(np.arange(5) < k, 0.0, 1.0) for k in range(1, 5)]
    spikes = list(np.eye(5))
    mixed = [np.array([1.0, -1.0, 1.0, -1.0, 1.0]), np.array([0.0, 1e-20, 1.0, 1e-10, 0.5]), np.arange(5.0)]
    shapes = steps + [1 - s for s in steps] + spikes + mixed
    constants = [np.full(5, v) for v in (0.0, 1e10, 1.0, -1.0, 1e-20)]
    return np.array([s * size for s in shapes for size in (1e10, -1e10, 1.0, 1e-10, 1e-20)] + constants)


def test_float32_in_gives_float32_out():
    """With the default parameters, as `run` already guarantees."""
    schemes, Q = solver("schemes"), jnp.ones((1, 5), jnp.float32)
    promoted = [name for name in FORMULA if schemes.scalar_edge(schemes.SCHEMES[name], Q).dtype != jnp.float32]
    assert not promoted


@NEW
def test_float32_on_hard_data(name):
    Q = hard_rows().astype(np.float32)
    got = edge(name, Q)
    assert got.dtype == np.float32
    assert np.isfinite(got).all(), Q[~np.isfinite(got[:, 0])]
    # Tiny values: squares of 1e-20 underflow, so a limiter may stop working there, but no weighting exceeds 11/3 of the data.
    size = np.abs(Q).max(1)
    assert np.all(np.abs(got[:, 0]) <= 4 * size)
    np.testing.assert_allclose(got[-5:, 0], Q[-5:, 0], rtol=8 * EPS[np.float32])
    # Elsewhere the answer must also be right, not only finite.
    normal = size >= 1e-9
    expected = FORMULA[name](Q.astype(np.float64))
    wrong = differs(got[:, 0], expected, Q, dtype=np.float32) & normal
    assert not wrong.any(), worst(got[normal, 0], expected[normal], Q[normal])


# ---------------------------------------------------------------- 4. full solver

CELLS, WIDE, BOX = 100, 400, 256


@lru_cache(maxsize=None)
def compiled(name, bc):
    """One program per scheme and boundary condition. The Courant number is traced, so that it does not need another one."""
    run, scheme = solver("march").run, solver("schemes").SCHEMES[name]
    return jax.jit(lambda U0, dx, t_end, gamma, params, cfl: run(U0, dx, t_end, gamma, scheme, params, bc, cfl))


def start(name, bc, U0, dx, t_end, gamma, params, cfl):
    params = default_params(name) if params is None else params
    cfl = solver("schemes").SCHEMES[name].cfl if cfl is None else cfl
    return compiled(name, bc)(*(jnp.asarray(v, float) for v in (U0, dx, t_end, gamma, params, cfl)))


def tube(name, U0, dx, t_end, gamma=1.4, params=None, cfl=None):
    """A run with open ends, in the middle of a wider domain that continues both end states, so that one array size serves every
    grid. No wave of these problems reaches an end, so the cells returned are those of the narrow domain."""
    n = U0.shape[1]
    pad = (WIDE - n) // 2
    out = start(name, "outflow", np.pad(U0, ((0, 0), (pad, pad)), "edge"), dx, t_end, gamma, params, cfl)
    return out._replace(U=np.asarray(out.U)[:, pad : pad + n])


def box(name, U0, dx, t_end, params=None, cfl=None):
    """A run in a periodic box of 256 cells. A shorter period is repeated to fill it, which changes nothing in exact arithmetic."""
    n = U0.shape[1]
    out = start(name, "periodic", np.tile(U0, BOX // n), dx, t_end, 1.4, params, cfl)
    return out._replace(U=np.asarray(out.U)[:, :n])


def tube_problem(name, problem, n):
    p = PROBLEMS[problem]
    faces = p.faces(n)
    out = tube(name, p.initial(faces), faces[1] - faces[0], p.t_end, p.gamma)
    return out, metrics.E1(out.U[0], p.exact(faces, p.t_end)[0])


@NEW
@pytest.mark.parametrize("state", [(1.0, 0.3, 1.0), (1e-3, -2.0, 1e-3), (2.0, 5.0, 0.7)])
def test_free_stream_is_preserved(name, state):
    rho, u, p = state
    U0 = np.repeat(conserved(*state)[:, None], BOX, 1)
    out = box(name, U0, 0.01, 0.05)
    size = np.array([1, abs(u) + np.sqrt(1.4 * p / rho), 1])[:, None] * np.array([rho, rho, U0[2, 0]])[:, None]
    assert out.ok and int(out.steps) > 5
    # Every face has the same flux, so only the last bits may move, once per step at most.
    assert np.all(np.abs(np.asarray(out.U) - U0) <= 4 * EPS[np.float64] * int(out.steps) * size)


def mirror_asymmetry(name, U0, t_end, params=None):
    a = tube(name, U0, 1 / CELLS, t_end, params=params)
    b = tube(name, MIRROR * U0[:, ::-1], 1 / CELLS, t_end, params=params)
    if not (a.ok and b.ok):
        pytest.fail("the run failed")  # not an AssertionError, so that no expected asymmetry can hide it
    assert int(a.steps) == int(b.steps)
    return np.max(np.abs(a.U - MIRROR * b.U[:, ::-1]) / np.abs(a.U).max(1, keepdims=True))


@NEW
@pytest.mark.parametrize("problem", ["sod", "collision"])
def test_mirror_symmetry(name, problem):
    """About 100 steps of round-off, each amplified by limiter branches near shocks: 1e-12.

    WENO-Z with eps = 1e-40 has no floor, so in the faint tail ahead of a rarefaction its weights depend on the last bits, and the
    tail then grows into the wave. test_weno_z_amplifies_round_off shows this without the solver: 5e-9 after 150 steps. With
    eps = 1e-6 the same code must reach 1e-12.
    """
    p = PROBLEMS[problem]
    U0 = p.initial(p.faces(CELLS))
    if name.endswith("5z"):
        assert mirror_asymmetry(name, U0, p.t_end) <= 1e-8
        params = default_params(name).at[0].set(1e-6)
        assert mirror_asymmetry(name, U0, p.t_end, params) <= 1e-12
    else:
        assert mirror_asymmetry(name, U0, p.t_end) <= 1e-12


def test_weno_z_amplifies_round_off():
    """The reason for the looser bound above, in NumPy only: Burgers' equation, a rarefaction from 1 to 2, SSPRK3."""
    def march_burgers(u, formula):
        def change(u):
            flux = formula(WINDOW(np.concatenate([np.full(3, u[0]), u, np.full(2, u[-1])]) ** 2 / 2, 5))
            return 0.25 * (flux[:-1] - flux[1:])

        for _ in range(150):
            one = u + change(u)
            two = (3 * u + one + change(one)) / 4
            u = (u + 2 * (two + change(two))) / 3
        return u

    u = np.where(np.arange(200) < 40, 1.0, 2.0)
    bits = 1 + EPS[np.float64] * np.random.default_rng(0).integers(-1, 2, 200)
    growth = lambda formula: np.abs(march_burgers(u, formula) - march_burgers(u * bits, formula)).max()
    assert 1e-12 < growth(weno_z) <= 1e-8
    assert growth(lambda Q: weno_z(Q, eps=1e-6)) <= 1e-13


@pytest.mark.parametrize("kind", ["llf", "hll", "hllc", "exact"])
@pytest.mark.parametrize("mach", [1.0, 2.0, 5.0])
def test_head_on_collision_flux(kind, mach):
    """Equal streams that meet head on. By symmetry no mass or energy crosses the face, and both shocks move away from it,
    so the momentum flux is a pressure above the one in front of the shocks."""
    c = np.sqrt(1.4)
    left, right = (jnp.asarray([[1.0], [v], [1.0]]) for v in (mach * c, -mach * c))
    mass, momentum, energy = np.asarray(solver("riemann").RIEMANN[kind](left, right, 1.4)).ravel()
    assert abs(mass) <= 1e-12 and abs(energy) <= 1e-12 and momentum > 1, (mass, momentum, energy)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("ratio", [1.0, 1e-3, 0.5, 2.0, 1e3])
def test_head_on_wave_speeds_never_cross(ratio, dtype):
    """Regression: a linearised star pressure let the left speed pass the right one above Mach 1.77, for equal streams. HLL then
    divided by zero, and HLLC sent mass through a plane of symmetry. Here Mach 1 to 1e6, with density `ratio` on the right.

    With equal streams the left shock moves at S = u - c (k + sqrt(k^2 + 1)), k = (gamma + 1) u / (4 c), from the jump conditions
    with gas at rest behind it. The estimate must lie outside it, or the flux would ignore part of the wave.
    """
    c, one = np.sqrt(1.4), np.ones(61)
    u = c * 10 ** np.linspace(0, 6, 61)
    left, right = (jnp.asarray(np.stack(W), dtype) for W in ((one, u, one), (ratio * one, -u, one)))
    slow, fast = (np.asarray(s) for s in solver("riemann.hll").wave_speeds(left, right, 1.4))
    assert np.all(slow < fast)
    for kind in ("hll", "hllc"):
        F = np.asarray(solver("riemann").RIEMANN[kind](left, right, 1.4))
        assert F.dtype == dtype and np.isfinite(F).all() and np.all(F[1] > 0), kind
        if ratio == 1:
            assert np.all(np.abs(F[0]) <= 64 * EPS[dtype] * u), kind
    if ratio == 1:
        k = 0.6 * u / c
        shock = u - c * (k + np.sqrt(k * k + 1))
        assert np.all(slow <= shock) and np.all(fast >= -shock)


@pytest.mark.parametrize("riemann, integrator", [("llf", "trace"), ("hll", "trace"), ("hllc", "euler"), ("llf", "euler")])
def test_unsuitable_integrators_are_refused(riemann, integrator):
    """Tracing drops the waves that leave a face. Fluxes that diffuse every jump then see one of order dx, which costs an order."""
    with pytest.raises(ValueError):
        solver("schemes").Scheme("trial", "plm", riemann, integrator, 0.5)


def head_on_asymmetry(name, params=None):
    """Equal streams at Mach 1.9. The initial state equals its own mirror image."""
    x = (np.arange(CELLS) + 0.5) / CELLS
    U0 = conserved(1.0, np.where(x < 0.5, 1.0, -1.0), 0.2)
    out = tube(name, U0, 1 / CELLS, 0.2, params=params)
    if not out.ok:
        pytest.fail("the run failed")
    return np.abs(out.U - MIRROR * out.U[:, ::-1]).max() / np.abs(out.U).max()


CS08_FLIPS = pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
    "The middle two cells are equal up to round-off, where the CS08 limiter is discontinuous: "
    "see test_cs08_is_discontinuous_on_a_plateau_of_two_cells"))  # fmt: skip


@pytest.mark.parametrize("name", [pytest.param(n, marks=CS08_FLIPS) if n in ("ppm08", "ppm08_rk3") else n for n in FORMULA])
def test_head_on_collision_stays_symmetric(name):
    """As in test_mirror_symmetry. There is no rarefaction here for WENO-Z to amplify round-off in."""
    assert head_on_asymmetry(name) <= 1e-12


@pytest.mark.parametrize("name", ["ppm08", "ppm08_rk3"])
def test_cs08_collision_is_symmetric_without_the_discontinuity(name):
    """With C = 0 the limiter flattens every extremum. Both branches then agree on the plateau, and nothing else in the scheme may
    break the symmetry. So the expected failure above can only come from the limiter."""
    np.testing.assert_allclose(ppm08(np.stack([PLATEAU, PLATEAU - [0, 2e-16, 0, 0, 0]]), C=0.0), 1, rtol=1e-15)
    assert head_on_asymmetry(name, [0.0]) <= 1e-12


@NEW
def test_conservation_in_a_periodic_box_with_shocks(name):
    x = (np.arange(BOX) + 0.5) / BOX
    U0 = conserved(1 + 0.5 * np.sin(2 * np.pi * x), np.where(x < 0.5, 1.0, -1.0), np.where(x < 0.3, 5.0, 0.2))
    out = box(name, U0, 1 / BOX, 0.5)
    assert out.ok
    assert np.all(metrics.conservation_drift(U0, out.U, 1 / BOX) <= 1e-12)


@NEW
@pytest.mark.parametrize("problem", ["leblanc", "double_rarefaction"])
def test_survives_near_vacuum(name, problem):
    out, _ = tube_problem(name, problem, CELLS)
    assert out.ok and is_physical(out.U)


SAME_RECONSTRUCTION = ("plm_rk3", "plm_llf", "plm_hll", "plm_exact")


@pytest.mark.parametrize("name", [pytest.param(n, marks=pytest.mark.slow) if n in SAME_RECONSTRUCTION else n for n in FORMULA])
def test_float32_agrees_with_float64(name):
    """Round-off must not matter: it may add at most 1% of the error that the scheme itself makes. The float32 run also leaves the
    Courant number to the solver, and has no wider domain around it."""
    single, _ = solve(name, "sod", CELLS, dtype=np.float32)
    double, error = tube_problem(name, "sod", CELLS)
    assert single.ok and double.ok and single.U.dtype == jnp.float32 and double.U.dtype == np.float64
    assert int(single.steps) == pytest.approx(int(double.steps), abs=1)
    assert metrics.E1(np.asarray(single.U)[0], double.U[0]) <= 0.01 * error


SCALAR = {
    "plm_minmod": "trace", "plm_mc": "trace", "plm_exact": "trace", "ppm84": "trace", "ppm08": "trace",
    "plm_rk2": "ssprk2", "plm_rk3": "ssprk3", "ppm08_rk3": "ssprk3", "fv_weno5z": "ssprk3",
}  # fmt: skip


def scalar_step(name, q, c):
    """One step of q_t + q_x = 0 at Courant number c in a periodic box: the edge formulas above, and either Runge-Kutta, or the
    average of the parabola over the distance that the gas travels, CW84 Eq. (1.12)."""
    def change(q, travelled):
        around = WINDOW(np.concatenate([q[-2:], q, q[:2]]), 5)
        left, right = FORMULA[name](around[:, ::-1]), FORMULA[name](around)
        behind = right - travelled / 2 * (right - left - (1 - 2 * travelled / 3) * 6 * (q - (left + right) / 2))
        return c * (np.roll(behind, 1) - behind)

    if SCALAR[name] == "trace":
        return q + change(q, c)
    one = q + change(q, 0)
    if SCALAR[name] == "ssprk2":
        return (q + one + change(one, 0)) / 2
    two = (3 * q + one + change(one, 0)) / 4
    return (q + 2 * (two + change(two, 0))) / 3


SCALAR_NAMES = pytest.mark.parametrize("name", SCALAR)


@SCALAR_NAMES
def test_one_step_on_a_density_wave_equals_the_scalar_scheme(name):
    """At constant u > 0 and p, density obeys rho_t + u rho_x = 0, and a solver that resolves contacts must reduce to the scalar
    scheme. This tests the tracing and the integrators exactly, on rough data.

    The finite-difference schemes are left out, because their splitting speed is a free choice, and fv_weno5, because its eps has a
    dimension. Local Lax-Friedrichs and HLL, which also diffuse the density jump at the face, follow below.
    """
    rho, c = np.random.default_rng(3).uniform(1, 3, BOX), 0.04  # below the first, ramped step 0.1 CFL
    out = box(name, conserved(rho, 1.0, 0.01), 1.0, c)
    assert out.ok and int(out.steps) == 1
    np.testing.assert_allclose(out.U[0], scalar_step(name, rho, c), rtol=0, atol=1e-13)  # dozens of round-offs of 3 * 2e-16


@pytest.mark.parametrize("name", ["plm_llf", "plm_hll"])
def test_one_hancock_step_on_a_density_wave(name):
    """MUSCL-Hancock moves both edge values of a cell by half a step of its own flux difference, -c/2 times its slope. The flux
    then adds its diffusion. LLF: speed max(u + a). HLL: speeds min(uL - aL, Roe u - a) and its mirror (Batten et al. 1997)."""
    rho, c, p = np.random.default_rng(3).uniform(1, 3, BOX), 0.04, 0.01
    half = PLM(WINDOW(np.concatenate([rho[-2:], rho, rho[:2]]), 5)) - rho
    L, R = rho + (1 - c) * half, np.roll(rho - (1 + c) * half, -1)
    aL, aR = np.sqrt(1.4 * p / L), np.sqrt(1.4 * p / R)
    if name == "plm_llf":
        F = (L + R) / 2 - (1 + np.maximum(aL, aR)) * (R - L) / 2
    else:
        # Roe's enthalpy average, with u = 1 on both sides: a^2 is the average of aL^2 and aR^2 with weights sqrt(rho).
        roe = np.sqrt((np.sqrt(L) * aL**2 + np.sqrt(R) * aR**2) / (np.sqrt(L) + np.sqrt(R)))
        slow, fast = np.minimum(1 - np.maximum(aL, roe), 0), 1 + np.maximum(aR, roe)
        F = (fast * L - slow * R + slow * fast * (R - L)) / (fast - slow)
    out = box(name, conserved(rho, 1.0, p), 1.0, c)
    assert out.ok and int(out.steps) == 1
    np.testing.assert_allclose(out.U[0], rho - c * (F - np.roll(F, 1)), rtol=0, atol=1e-13)


def entropy_wave(name, n, cfl):
    """One period of the protocol's entropy wave. Returns the run, its faces and its error."""
    p = PROBLEMS["entropy_wave"]
    faces = p.faces(n)
    out = box(name, p.initial(faces), 1 / n, 1.0, cfl=cfl)
    assert out.ok
    return out, faces, metrics.E1(out.U[0], p.exact(faces, 1.0)[0])


@pytest.mark.slow
@SCALAR_NAMES
def test_entropy_wave_equals_the_scalar_scheme(name):
    """The same over a whole period, with the interface's time step: CFL dx / max(u + c), first step 0.1 CFL, growing 5% per step."""
    n, cfl, t, k = 64, 0.6, 0.0, 0
    out, faces, _ = entropy_wave(name, n, cfl)
    rho = PROBLEMS["entropy_wave"].initial(faces)[0]
    while t < 1:
        dt = min(cfl * min(1, 0.1 * 1.05**k) / n / (1 + np.sqrt(1.4 / rho.min())), 1 - t)
        rho, t, k = scalar_step(name, rho, dt * n), 1.0 if dt == 1 - t else t + dt, k + 1
    assert int(out.steps) == k
    np.testing.assert_allclose(out.U[0], rho, rtol=0, atol=1e-10)  # 250 steps of 1e-15, and 1e3 for WENO-Z's growth


# Order on the entropy wave, whose extrema move through the cells. Limiters that flatten extrema lose O(h^2) of mass there per
# unit time, so the L1 order is 2, approached from below. scalar_step alone, without the solver, gives 1.71, 1.82, 1.87 for minmod
# and 1.82, 1.92, 1.96 for PLM with either Runge-Kutta. Traced PPM is third order at a fixed Courant number (CW84), and the CS08
# limiter keeps that at extrema. The others are run with a time step that shrinks fast enough for the third-order integrator not
# to limit them: dt ~ dx^(4/3) or dx^(5/3). The allowance of 0.2 is that of Gate 1, which asks 4.8 of WENO5.
WAVE_ORDER = {
    "plm_minmod": (1.7, 1), "plm_mc": (1.8, 1), "plm_rk2": (1.8, 1), "plm_rk3": (1.8, 1), "plm_llf": (1.9, 1), "plm_hll": (1.9, 1),
    "plm_exact": (1.9, 1), "ppm84": (1.9, 1), "ppm08": (2.8, 1), "ppm08_rk3": (3.8, 4 / 3), "weno5z": (4.8, 5 / 3),
    "teno5": (4.8, 5 / 3), "mp5": (4.8, 5 / 3), "mpweno5": (4.8, 5 / 3), "fv_weno5": (4.8, 5 / 3), "fv_weno5z": (4.8, 5 / 3),
}  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("name", WAVE_ORDER)
def test_entropy_wave_order(name):
    """One period, four grids. The largest Courant number is below every scheme's default."""
    least, power = WAVE_ORDER[name]
    errors = [entropy_wave(name, n, 0.6 * (32 / n) ** (power - 1))[2] for n in (32, 64, 128, 256)]
    orders = metrics.observed_order(errors)
    assert np.all(orders >= least), (errors, orders)


@pytest.mark.slow
@NEW
@pytest.mark.parametrize("problem", ["sod", "lax", "strong_shock", "collision", "double_rarefaction", "leblanc"])
def test_errors_fall_on_riemann_problems(name, problem):
    errors = []
    for n in (100, 200, 400):
        out, error = tube_problem(name, problem, n)
        assert out.ok and is_physical(out.U)
        errors.append(error)
    assert errors[0] > errors[1] > errors[2], errors


# ---------------------------------------------------------------- 5. waves


def growth_rates(edges):
    """Imaginary part of the modified wavenumber, protocol section 5: u_t + u_x = 0, N = 256, 64 phases, float64."""
    n, phases = 256, 64
    k = np.arange(1, n // 2)
    phi, shift = 2 * np.pi * k / n, np.linspace(0, 2 * np.pi, phases, endpoint=False)
    growth = []
    for part in np.array_split(phi, 4):
        wave = np.sin(part[:, None, None] * np.arange(n) + shift[None, :, None]).reshape(-1, n)
        right = edges(np.concatenate([wave[:, -2:], wave, wave[:, :2]], axis=1))
        mode = np.exp(-1j * np.repeat(part, phases)[:, None] * np.arange(n))
        rate = ((np.roll(right, 1, axis=1) - right) * mode).sum(1) / (wave * mode).sum(1)
        growth.append(rate.reshape(-1, phases).mean(1).real)
    return phi, np.concatenate(growth)


@EACH
def test_dispersion_guard(name):
    phi, growth = growth_rates(lambda Q: edge(name, Q))
    assert np.all(growth <= 1e-12), f"{(growth > 1e-12).sum()} waves grow, by {growth.max():.2e} at phi = {phi[np.argmax(growth)]:.3f}"
    assert growth.min() < -0.1, "a limited scheme must damp the shortest waves"


def test_dispersion_guard_catches_a_downwind_scheme():
    """Positive control: the value of the cell ahead amplifies every wave, by 1 - cos(phi)."""
    phi, growth = growth_rates(lambda Q: Q[:, 3:-1])
    np.testing.assert_allclose(growth, 1 - np.cos(phi), atol=1e-12)


def jump_error(edges, reduced):
    """Total transfer error of waves crossing the jump, protocol section 6. Point values of the split fluxes, SSPRK3."""
    dx = reduced / WaveJump.wavenumbers[1]
    half = int(np.ceil(2 / dx))
    x = (np.arange(-half, half) + 0.5) * dx  # the jump is on a face, and the domain is at least [-2, 2]
    speed = jnp.asarray(np.where(x < 0, *WaveJump.speeds))
    s = WaveJump.splitting_speed
    per_period = int(np.ceil(WaveJump.period * s / (WaveJump.max_courant * dx)))
    dt = WaveJump.period / per_period
    ghosts = jnp.asarray(x[0] - dx * np.array([3.0, 2.0, 1.0]))

    def rate(u, t):
        inflow = 1 + 0.1 * jnp.sin(2 * jnp.pi * (ghosts - 2 * t))
        v = jnp.concatenate([inflow, u, jnp.full(3, u[-1])])
        c = jnp.concatenate([jnp.full(3, speed[0]), speed, jnp.full(3, speed[-1])])
        plus, minus = (c + s) * v / 2, (c - s) * v / 2
        flux = edges(plus[:-1]) + edges(minus[1:][::-1])[::-1]  # at every face of the domain
        return (flux[:-1] - flux[1:]) / dx

    def step(u, t):
        one = u + dt * rate(u, t)
        two = (3 * u + one + dt * rate(one, t + dt)) / 4
        new = (u + 2 * (two + dt * rate(two, t + dt / 2))) / 3
        return new, (new[half - 2], new[half + 1])

    times = dt * jnp.arange(WaveJump.periods * per_period)
    _, (up, down) = jax.jit(lambda u: jax.lax.scan(step, u, times))(jnp.asarray(WaveJump.point(x, 0.0)))
    return metrics.jump_transfer(dt, np.asarray(up), np.asarray(down), x[half - 2], x[half + 1])["total"]


@pytest.mark.parametrize("scheme, published", [("first order", 0.40), ("plm_minmod", 0.23), ("weno5", 0.16)])
def test_waves_crossing_a_jump(scheme, published):
    """The protocol's check values at reduced wavenumber 0.5. First-order upwind checks this harness without the solver."""
    schemes = solver("schemes")
    edges = (lambda Q: Q[2:-2]) if scheme == "first order" else (lambda Q: schemes.scalar_edge(schemes.SCHEMES[scheme], Q))
    # Half a unit of the last printed digit, and the same again for the choice between point values and cell averages.
    assert jump_error(edges, 0.5) == pytest.approx(published, abs=0.01)
