# Conserving total energy while keeping the adiabat: the energy-budget closure

**Status: a partial result, not a solution.** An adversarial review ([REVIEW_THEORY.md](REVIEW_THEORY.md)) refuted the main theorem of the
first version. These notes state what survived. No claim of novelty (`docs/NOVELTY_ADIABATS.md`).

**In one paragraph.** For cold flow at rest in the grid frame, the scheme conserves total energy to round-off, keeps the adiabat exactly without a
threshold, and still captures shocks. **Seen from a moving frame it fails**: the base scheme's advection error is turned into heat, and the
entropy error grows like 1/pressure again. On that flow a conventional dual-energy switch stays exact.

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

## 3. Scheme

Evolve averages of rho, m, E and R = rho sigma, sigma = (p/rho^gamma)^(1/(gamma+1)); the flux of R is the mass flux times the upwind, limited face value of
sigma. -(rho p)^(1/(gamma+1)) is a strictly convex entropy for gamma > 1. After each step, with ea the thermal energy on the transported adiabat:

    X = top - ea                                                                               (budget: energy not yet explained)
    K = rho [du^2/24 + D2u^2/1440] + [dp^2/24 + D2p^2/1440]/(gamma p*),   K* = largest K of the cell and its neighbours       (3.1)
    e = clip(ea, top - K - C K*, max(top - K + C K*, K*)),  C = 1;  R recomputed from e;  E never modified                      (3.2)

du is the central difference, D2u the second difference, p* the largest adiabatic pressure of the three cells.
The pressure used in the fluxes is therefore not the pressure implied by (rho, m, E). The difference sits in E as sub-cell energy.

## 4. What is proved

**Theorem 2.** Mass, momentum and total energy are conserved to round-off.

**Theorem 3.** If sigma starts constant, it stays constant while the closure is inactive, whatever eps is.

**Proposition 4 (unconditional).** One application changes the thermal energy by at most max(|X - K| - C K*, 0). For smooth isentropic flow the relative
entropy change is thus at most (error of the base scheme in X)/ea, up to the remainder of (3.1). The usual recovery makes an error O(h^2)/ea *even from
exact averages*. This is a better exponent, **not uniformity in eps**.

**Proposition 5 (energy accounting).** On a periodic domain, while the closure is inactive,

    sum h X(t) = sum h X(0) + [resolved kinetic energy + adiabatic heat](0) - [the same](t).

*Proof.* E is conserved and E = m^2/(2 rho) + ea + X. QED
So every bit of kinetic energy that the base scheme dissipates must be stored in X. A closure whose store is bounded by local gradients can be
uniformly adiabatic only if the base scheme dissipates less than that bound. This is why the moving frame defeats it.

**Theorem 6 (conditional).** Smooth uniform-entropy flow, |u_x| + |u_xx| >= delta > 0, C^6 bounds uniform in eps. If, with the closure inactive, the numerical X is
within C1 h^r of the exact one with r > 4 and C1 independent of eps, then for h < h0, independent of eps, the closure never acts and S is exact.
*The hypothesis is unproved, and it is where the difficulty lies*: it is a uniform stability statement in the pressureless limit, where the
equations are only weakly hyperbolic. It needs dt = O(h^(r/4)) with the present fourth-order time integrator. C1 grows with the velocity of the frame.
Proof of the implication: `REVIEW_THEORY.md`, section 2.

**Theorem 7 (Lax-Wendroff).** If rho, m, E, R stay bounded with rho >= rho_min > 0, converge almost everywhere, dt/h is bounded and top >= 0, the limit of (rho, m, E) is a
weak solution with p = (gamma-1)(E - m^2/2rho). It is **not** shown to be the entropy solution.

## 5. Measurements (CPU, float64, one dimension)

At rest, `results/`:
- **Cold sine flow, no shocks:** S exact to round-off for p0 from 1e-2 to 1e-10, N = 50 to 200.
- **Cold collision with shocks, p0 = 1e-6 to 1e-14:** runs at N = 100, 200, 400 with S ahead of the shocks exact. The average-based and dual-energy versions of this
  code fail. Our simplified de-averaging fails from 1e-10 down; the original WHAM reports running this problem.
- **Against an independent Lagrangian code at p0 = 1e-10** (`lagref.py`), N = 100 to 800: L1(p) 1.4e-2, 5.3e-3, 3.5e-3, 7.4e-4. The dense core is unresolved: peak density 23
  at N = 800 against 126.
- **Shock tubes:** within about 7% of the standard version in E1 at N = 200 and 400. **Noh:** wall density 4.45 instead of 4, worse than the standard version (4.17).

Where it fails, from the review:

| Flow | Result |
|---|---|
| Cold sine + constant velocity 10, p0 = 1e-6 | max S/S0 = 2442, 134, 8.6, 1.45 for N = 50 to 400. Dual energy: 1 |
| the same, N = 200 | max S/S0 - 1 = 7.6e-6/p0 |
| Uniform patch beside a velocity bump, p0 = 1e-10 | 4.8e5, 3.2e4, 897 for N = 100 to 400 |
| Moving 1000:1 contact, u = p = 1 | velocity error 5.3, 4.4, 4.6, not converging. Also a defect of the standard version here |
| Smooth entropy wave, N = 200 | density error 1.6e-4, against 7.4e-9 for finite-difference WENO5 |

**Cause of the frame dependence (`boost.py`).** Spatial reconstruction, not time stepping. With V = 10, p0 = 1e-6, N = 200, max S/S0 - 1 is 7.5 with WENO5 weights and 0.47 with the
linear fifth-order weights. CFL 0.125 to 2 leaves the WENO5 value between 6.8 and 7.5.

**Two warnings about earlier numbers.** S equal to S0 only shows that the closure did not act, so density and pressure errors must be judged too. And
`standard` here is second order in entropy by construction. Against finite-difference WENO5 the isentropic pulse improves by 0.75 to 9 times, not 20 to 1000.

## 6. Open

1. Remove the frame dependence: a base scheme that dissipates less kinetic energy, or a budget that accounts for what it dissipates without hiding shock heat.
2. Reconstruct p, not only sigma, so that contacts stay in equilibrium.
3. A discrete entropy inequality. Positivity. Several dimensions. Single precision.

## 7. Attempted repair (preliminary, `repair.py`)

WENO-Z weights and K* taken over 3 cells each side instead of 1. Cold sine + velocity 10, p0 = 1e-6, max S/S0 - 1 at N = 100, 200:
published scheme 130, 7.5; WENO-Z alone 10, 0.45; wider K* alone 120, 5.9; **both: round-off**. Sod and collision at N = 200 do not get worse than the published
scheme. **Two grids, one pressure, and chosen after seeing the failure.** Not tested: N = 50, lower pressures, the patch, moving shocks, Noh, the contact.
