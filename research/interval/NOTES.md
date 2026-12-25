# Conserving total energy while keeping the adiabat: the energy-budget closure

**Status: second version, reviewed twice. A partial result; do not use it as it stands.** The first version was refuted ([REVIEW_THEORY.md](REVIEW_THEORY.md)). The second
([REVIEW_2.md](REVIEW_2.md)) keeps its theorems and conserves energy, but its global tolerance is a new flaw, and a much simpler switch does as well on the central test.
No claim of novelty (`docs/NOVELTY_ADIABATS.md`).

**What the second review established**
- **The tolerance acts at a distance.** A violent region elsewhere in the domain, too far away to matter physically, hides shock heating in a quiet one: entropy behind the shock is 0.20, 0.38, 0.82, 0.96 of
  the right value for N = 100 to 800. When the distant driver stops, the quiet gas heats in a burst. Doubling the box length also changes the answer.
- **A simple switch does as well.** Use the transported adiabat where E - m^2/2rho < 1e-3 rho (max u - min u)^2/8, otherwise total energy. In the cold collision at rest, N = 400, its density error outside the core is
  0.0051 against our 0.0106. That switch is global too, and fails the same distance test.
- **The clip (3.2) brings no measurable benefit** over using the same budget as a plain on/off switch.
- **The budget K is the useful part.** For cold smooth flow on coarse grids (N = 50) it gives density errors 8.5 to 17 times smaller than any fixed threshold tried.
- **It is second order, not fifth, in smooth warm flow with varying entropy.** Cause: K leaves out entropy variation, and R/rho is reconstructed as if it were a cell average. Fixing both restores order 5 on that problem.
- **Against a proper fifth-order scheme** it is worse on Noh (2.4 to 3.3 times) and Shu-Osher (1.5 to 1.8 times), 5% worse on Sod, 10% better on the shock collision, and costs 2 to 3.2 times as much.
- **It can cool gas unphysically:** S falls to 0.16 of its initial value in 2 or 3 cells at the centre of a double rarefaction, at every N.

**HLLC wave speeds (2026-12-24).** The HLLC in `scheme.py` estimates its wave speeds from a linearised star pressure. When two streams collide faster than about Mach 1.8 each, the two outer waves cross and the flux is
wrong. Rerun with corrected speeds (`recheck_speeds.py`), the conclusions stand: entropy ahead of the shocks is unchanged, the moving collision is the same to every printed digit, and Sod and the warm collision move
by about 1% or less. Noh errors move by -7%, +2% and +11% at N = 100, 200, 400. The second reviewer's comparisons used the old speeds for every scheme and were not rerun.

**In one paragraph.** Cell averages cannot tell heat from unresolved motion. The scheme transports entropy as a fourth quantity and lets gas stay on its adiabat as long as
the energy this leaves unexplained is small enough to be unresolved motion. The unexplained part is stored in the total energy and carried with the gas. Otherwise it becomes
heat. Total energy is conserved to round-off. In the cold smooth flows tested, with one wave in the box, entropy is exact to round-off once the grid is fine enough. Shocks converge.

## 1. Problem and prior work

Ideal gas, conserved (rho, m, E). *Cold limit:* smooth rho, u, uniform entropy, p = eps p1, eps -> 0. Wanted: a scheme conservative in rho, m, E whose
relative entropy error in smooth isentropic flow tends to 0 with h independently of eps, that also gets shocks right, without problem-specific switches.

WHAM (Tchekhovskoy et al. 2007) derived the sub-cell energy term, the Mach-squared growth of the error, and a conservative high-order cure.
Semenov (2025) stores unexplained energy separately. Bryan et al. (1995) introduced the transported second variable. Rider suggested a "bank".
What the search did not find is the bounded choice (3.2).

## 2. Obstruction

With v = m/rho and top = E - m^2/(2 rho) from averages, top = <rho e> + rho Var(u)/2. The usual scheme takes top as heat.

**Theorem 1 (found by the reviewer).** Any scheme that evolves only averages of rho, m and E, with any stencil and any order, has worst-case
relative error in thermal energy tending to 1 over C^k data when eps << h^(k+1).
*Proof.* Take rho constant, uA = s x, uB = s x + a h^k phi(x/h), with phi smooth, 1-periodic, of zero mean on each cell. uB is bounded in C^k uniformly in h.
All averages of rho and m agree. If the two uniform thermal energies differ by rho (s a h^(k+1) <y phi> + a^2 h^(2k) <phi^2>/2), y the cell coordinate, all
averages of E agree in every cell. The scheme returns the same numbers for both states, though one thermal energy is of order eps and the other
of order h^(k+1). QED

So a fourth evolved quantity is necessary, not a convenience.

## 3. Scheme (`scheme.py`)

Evolve averages of rho, m, E and R = rho sigma, sigma = (p/rho^gamma)^(1/(gamma+1)). -(rho p)^(1/(gamma+1)) is a strictly convex entropy for gamma > 1.
With ea the thermal energy on the transported adiabat, and Var the variance of a quadratic profile, [du^2 + D2u^2/60]/12:

    X     = top - ea                                             energy explained neither by resolved motion nor by adiabatic heat
    K     = rho Var(v)/2 + Var(pa)/(2 gamma p*)                  what unresolved smooth motion and sound account for
    width = C1 K* + C2 rho (max u - min u)^2 / N^2               K* = largest K of the cell and its neighbours; C1 = C2 = 1        (3.1)
    e     = clip(ea, top - K - width, max(top - K + width, width)),   R recomputed from e,   E never modified                       (3.2)

applied after every Runge-Kutta stage. Four things differ from the first version.
- **A vanishing tolerance**, the C2 term. K* is of order h^4 at velocity extrema and 0 in uniform flow, so the errors of any base scheme overflow it. The new term is
  Galilean invariant and tends to 0 under refinement. A fixed dual-energy threshold has neither property.
- **The bank travels with the gas.** b = (X - K)/rho is added to the energy flux as (mass flux) x (upwind b). Fluxes built from face values of rho, u, p know nothing of
  it. Without this term stored energy stays on the grid while the gas moves on, and heats whatever arrives next. This was the worst defect found after the review.
- **Pressure is reconstructed at faces**, from pbar = pa plus at most the acoustic sub-cell part. Contacts then stay in equilibrium. Sigma at faces is used only in the flux of R.
- WENO-Z weights instead of WENO-JS.

The base uses fifth-order reconstruction, HLLC and SSPRK(10,4), but the whole scheme is second order when entropy varies. The tolerance uses a maximum over the whole domain, so the scheme is not strictly local.

## 4. What is proved

**Theorem 2.** Mass, momentum and total energy are conserved to round-off. *(The bank term is a flux.)*

**Theorem 3.** If sigma starts constant it stays constant while the closure is inactive, whatever the pressure. *(R - s0 rho obeys a homogeneous update, in every stage.)*

**Proposition 4 (energy accounting).** On a periodic domain, while the closure is inactive, the sum of X grows by exactly the resolved kinetic energy and adiabatic heat that the scheme
loses. So a conservative scheme with an exact adiabat must store all the kinetic energy it dissipates, and the store must be large enough for the base scheme.

**Theorem 5 (conditional).** Smooth flow with uniform entropy, periodic, C^6 bounds uniform in the pressure level eps, rho >= rho_min, max u - min u >= omega > 0. Suppose that with the closure
inactive the numerical X - K is within C h^r of the exact one, **r > 2**, with C independent of eps. Then for h < h0, independent of eps, the closure never acts and S is exact.
*Proof.* For exact averages |X - K| <= M h^3 (expansion in `REVIEW_THEORY.md`). With the error, |X - K| <= M h^3 + C h^r. The width is at least C2 rho_min omega^2 h^2. As r > 2 it dominates for small h,
independently of eps. Induct over stages: while inactive, the scheme is the one in the hypothesis. QED
*Compared with the first version:* r > 2 instead of r > 4, and no condition on the velocity gradient. The review measured order 4.00 for the density error at stagnation points and fourth-order time errors.
Both broke the old hypothesis and are compatible with this one. It is still a hypothesis: uniform stability in the pressureless limit is not proved. C grows with the speed of the frame, so h0 shrinks.

**Theorem 6 (Lax-Wendroff).** If rho, m, E, R stay bounded with rho >= rho_min > 0, converge almost everywhere, dt/h is bounded and top >= 0, the limit of (rho, m, E) is a weak solution with
p = (gamma-1)(E - m^2/2rho). *Proof.* As before, with two additions: the C2 term is O(h^2), and the bank flux is bounded by a constant times width + K, which tends to 0 in L1. QED
It is **not** shown to be the entropy solution.

## 5. Measurements (CPU, float64, one dimension)

Raw output: `results/v2_*.txt`. S0 is the initial entropy; "exact" means to round-off.

**Cold smooth flow.** Cold sine wave to 60% of the caustic time, plus a constant velocity V. Uniform patch beside a smooth bump.

| Flow | N = 50 | 100 | 200 | 400 | First version |
|---|---|---|---|---|---|
| V = 0, p0 = 1e-14 | exact | exact | exact | | exact |
| V = 10, p0 = 1e-6 and 1e-12 | exact | exact | exact | exact | S/S0 = 2442 to 1.45 at 1e-6 |
| V = 100, p0 = 1e-10 | **5.8e6** | exact | exact | | not run |
| patch, p0 = 1e-10 | exact | exact | exact | exact | 4.8e5 to 897 |

**Shocks running into cold gas**, mean S/S0 ahead of the shocks (exact answer 1).

| Flow | N = 100 | 200 | 400 |
|---|---|---|---|
| V = 0, p0 = 1e-14 | exact | exact | exact |
| V = 10, p0 = 1e-6 | 2.05 | 1.0000 | exact |
| V = 10, p0 = 1e-12 | **9.3e5** | 1.007 | 1.0000 |
| V = 100, p0 = 1e-6 | **373** | **5.4** | |

**Against the independent Lagrangian code**, p0 = 1e-10, V = 0, N = 100 to 800: L1(p) 3.0e-3, 1.9e-3, 9.4e-4, 4.0e-4. L1(rho) outside the core 5.6e-2, 2.0e-2, 1.1e-2, 2.9e-3. At N = 800 the shock half-width is
0.0119, equal to the reference. The needle-thin core is unresolved (peak density 32 against 126).

**Contacts and entropy waves.** Moving 1000:1 contact: velocity error 2e-7 (first version 4.4 at N = 200). Entropy wave: density error 2.9e-9 at N = 200 (1.6e-4).

**Ordinary shock tubes.** Position errors converge. *Percentages against our `standard` mode were withdrawn: that baseline is weak. See the comparison with a proper fifth-order scheme above.*

**Constants** (`results/v2_sensitivity.txt`): C1 from 0.5 to 2 and C2 from 0.25 to 4 change shock-tube errors by about 1% and Noh by 5%. C2 = 0 brings the frame failure back.

**Conservation:** relative drift 3e-14 to 3e-13 after shocks form, from accumulated round-off.

## 6. Weak points

1. **Fast frames on coarse grids still fail**: V = 100 at N = 50, and moving shocks at V = 100. The store overflows when the base scheme dissipates too much. No uniformity in V is claimed.
2. **Entropy is removed, not only added.** In Sod the closure removes 49%, 47%, 40%, 30% of what it adds for N = 100 to 800. In Noh the removed amount is 0.2% or less but *grows* with N. No discrete entropy inequality.
3. **Overshoots.** Total variation reaches 1.13 in the shock collision (1.05 for `standard`). There is no characteristic decomposition.
4. **Extreme expansions are not helped**: the 10^6:1 case has a 28% shock-position error at N = 400.
5. The tolerance is global: see the second review, above. This is the most serious defect.
6. Positivity is not guaranteed. One dimension, ideal gas, float64 only. Cost not measured: ten stages, one extra equation.
7. `standard` and the dual-energy and de-averaging modes of `dual.py` are our own simplified versions, not the published codes.

## 7. What a third version needs

1. **A local tolerance** that moves at finite speed, tested on the distance, burst and multi-wave cases of `review2_bubble.py` and `review2_domain.py`.
2. The full thermal term in K and reconstruction of R, rechecked on shocks and cold flow.
3. A lower bound on entropy.
4. A plain switch on the budget instead of the clip, unless some flow shows that the clip helps.
5. A proper fifth-order scheme and the simple switch as baselines in every table.

## 8. Scripts

`scheme.py` the scheme; `v2.py`, `sensitivity.py`, `compare_lag.py`, `diag_moving.py`, `diag_tail.py` its tests; `lagref.py` the Lagrangian reference; `review_*.py` the reviewer's. First version and its
intermediate repairs: `proto.py`, `high.py`, `repair.py`, `dual.py`.
