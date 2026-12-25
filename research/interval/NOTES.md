# Conserving total energy while keeping the adiabat: the energy-budget closure

**Status: candidate scheme, second version, awaiting its second adversarial review.** The first version was refuted
([REVIEW_THEORY.md](REVIEW_THEORY.md)): its main theorem was false for the code, and in a moving frame it heated cold gas like 1/pressure. The current version,
`scheme.py`, was built to answer that review. No claim of novelty (`docs/NOVELTY_ADIABATS.md`).

**In one paragraph.** Cell averages cannot tell heat from unresolved motion. The scheme transports entropy as a fourth quantity and lets gas stay on its adiabat as long as
the energy this leaves unexplained is small enough to be unresolved motion. The unexplained part is stored in the total energy and carried with the gas. Otherwise it becomes
heat. Total energy is conserved to round-off. In every cold smooth flow tested, entropy is exact to round-off once the grid is fine enough, however cold the gas. Shocks converge.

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

The base is fifth-order finite volume, HLLC, SSPRK(10,4). The tolerance uses a maximum over the whole domain, so the scheme is not strictly local.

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

**Ordinary shock tubes**, E1 at N = 400 against `standard`: Sod -12%, Lax +4%, collision +8%, strong shock +12%, Noh L1 -52%. Position errors converge.

**Constants** (`results/v2_sensitivity.txt`): C1 from 0.5 to 2 and C2 from 0.25 to 4 change shock-tube errors by about 1% and Noh by 5%. C2 = 0 brings the frame failure back.

**Conservation:** relative drift 3e-14 to 3e-13 after shocks form, from accumulated round-off.

## 6. Weak points

1. **Fast frames on coarse grids still fail**: V = 100 at N = 50, and moving shocks at V = 100. The store overflows when the base scheme dissipates too much. No uniformity in V is claimed.
2. **Entropy is removed, not only added.** In Sod the closure removes 49%, 47%, 40%, 30% of what it adds for N = 100 to 800. In Noh the removed amount is 0.2% or less but *grows* with N. No discrete entropy inequality.
3. **Overshoots.** Total variation reaches 1.13 in the shock collision (1.05 for `standard`). There is no characteristic decomposition.
4. **Extreme expansions are not helped**: the 10^6:1 case has a 28% shock-position error at N = 400.
5. The tolerance is global, and it hides shocks with velocity jumps below roughly (max u - min u)/N.
6. Positivity is not guaranteed. One dimension, ideal gas, float64 only. Cost not measured: ten stages, one extra equation.
7. `standard` and the dual-energy and de-averaging modes of `dual.py` are our own simplified versions, not the published codes.

## 7. Scripts

`scheme.py` the scheme; `v2.py`, `sensitivity.py`, `compare_lag.py`, `diag_moving.py`, `diag_tail.py` its tests; `lagref.py` the Lagrangian reference; `review_*.py` the reviewer's. First version and its
intermediate repairs: `proto.py`, `high.py`, `repair.py`, `dual.py`.
