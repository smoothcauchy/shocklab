# Conserving total energy without losing the adiabat: the energy-budget closure

Status: research notes. Proofs are ours and unreviewed unless `REVIEW.md` says otherwise. **No claim of novelty.** Code: `high.py`
(fifth-order version), `proto.py` (first second-order version), `shocks.py`, `sine.py`, `adiabat.py`.

## 1. The problem

Compressible Euler, ideal gas, conserved variables U = (rho, m, E), E = rho e + rho u^2/2, p = (gamma-1) rho e.

**Cold limit.** Fix smooth rho, u and a uniform entropy, and set p = eps p1 with eps -> 0. Mach number grows like eps^(-1/2).

We want an explicit scheme that is
1. **conservative** in rho, m and E, to round-off;
2. **uniformly adiabatic**: for smooth isentropic flow the relative error of S = p/rho^gamma is bounded by a quantity that goes
   to 0 with h *independently of eps*;
3. **shock-correct**: bounded, almost-everywhere limits are weak solutions, so jump conditions hold;
4. free of problem-specific switches.

Usual schemes have 1 and 3 but not 2. Entropy or internal-energy schemes have 2 but not 1 or 3.

**What was already known** (details in `docs/NOVELTY_ADIABATS.md`). WHAM (Tchekhovskoy et al. 2007) derived the sub-cell term used
below, the growth of the error with Mach number squared, and a conservative high-order cure. Semenov (2025) stores the unexplained
energy separately. Bryan et al. (1995) introduced the transported second variable. Rider suggested a "bank" in words. What we have not
found elsewhere is the *bounded choice* (3.2): it is what makes the adiabat exact instead of accurate to some order in h, and it
removes the fixed threshold.

## 2. Why the usual recovery fails

Write v = m/rho for the cell velocity and top = E - m^2/(2 rho), all from cell averages. With Var the mass-weighted variance of u,

    top = <rho e> + rho Var(u)/2.                                                                                   (2.1)

The usual scheme takes top as the thermal energy, so it treats unresolved motion as heat.

**Theorem 1 (obstruction).** Suppose a scheme recovers the thermal energy of a cell from that cell's own (rho, m, E) only. Over
smooth states with |u_x| <= s its worst-case absolute error is at least rho s^2 h^2/48. Relative to a thermal energy
proportional to eps this is of order h^2/eps, so the scheme cannot be uniformly adiabatic.

*Proof.* Let rho be constant and theta > 0. State A has linear velocity with slope s and mean v, and uniform thermal energy
theta. State B has uniform velocity v and thermal energy theta + rho s^2 h^2/24. Since Var = s^2 h^2/12 for A, both have the same
(rho, m, E). The recovery returns one number for both, so it misses at least one of them by half the difference. QED

So a cure must use neighbouring cells. The missing information is the velocity slope.

**How much can be hidden (motivation).** If a <= u <= b in the cell, the Bhatia-Davis inequality for the measure rho dx gives
0 <= Var(u) <= (b-v)(v-a). Averages therefore fix the thermal energy only up to an interval, and the usual scheme always takes its
upper end. The first prototype used this rigorous bound. It is about 12 times wider than smooth flow needs and let shocks hide
heat (Noh: wall density 4.6 instead of 4, not improving with N).

## 3. The scheme

Evolve four averages in conservation form: rho, m, E and R = rho sigma, with sigma = (p/rho^gamma)^(1/(gamma+1)). The flux of R is the
mass flux times the upwind face value of sigma. The function -R = -(rho p)^(1/(gamma+1)) is a strictly convex entropy, since
h(s) = exp(s/(gamma+1)) satisfies Harten's condition h''/h' < 1/gamma.

After each step let ea be the thermal energy on the transported adiabat, pa = (gamma-1) ea, and define the **budget**

    X = top - ea        (energy explained neither by resolved motion nor by adiabatic heat)

    K = rho [ (du)^2/24 + (D2u)^2/1440 ] + [ (dp)^2/24 + (D2p)^2/1440 ] / (gamma p*)                                 (3.1)

with du = (v_{i+1} - v_{i-1})/2, D2u = v_{i+1} - 2 v_i + v_{i-1}, the same for p = pa, and p* the largest pa of the three cells.
Let K* be the largest K of the cell and its two neighbours.

    **Closure:** e = clip(ea, top - K - C K*, max(top - K + C K*, K*)),  C = 1,  then R is recomputed from e.             (3.2)

**E is never modified.** X is kept as sub-cell energy while it is explicable as such, and turned into heat otherwise.

- K is the exact sub-cell energy of a quadratic velocity profile, plus the acoustic counterpart: for isentropic density variation,
  <rho e> - rho e(<rho>) = c^2 (d rho)^2/(24 rho) = (dp)^2/(24 rho c^2) to leading order. Without this term warm smooth flow is not exact.
- In uniform flow K* = 0 and (3.2) is the usual recovery.
- K, X and the closure are Galilean invariant.
- p* matters. With the local pressure instead, K is unbounded in the cold cell beside a shock and Noh fails completely.
- C is the only constant. Results are nearly unchanged for C between 0.5 and 2.
- In several dimensions K is a sum over directions. *Not tested.*

## 4. What can be proved

**Theorem 2 (conservation).** Total mass, momentum and energy are conserved to round-off. *Proof.* They are updated only by flux
differences, and (3.2) changes only R. QED

**Theorem 3 (exact adiabats).** Let sigma be constant initially and at inflow, and let the face reconstruction of sigma reproduce
constants. If the closure is inactive (e = ea) up to time t, sigma keeps that constant value up to t, whatever eps is.
*Proof.* With sigma = s0 on all faces the flux of R is s0 times the mass flux, so R - s0 rho satisfies a homogeneous update from zero
data. This holds in every Runge-Kutta stage, because stages are linear combinations of such updates. QED

So the scheme is exactly adiabatic whenever |X - K| <= K*. That condition compares energies of sub-cell motion. It does not
involve the size of p, and this is what removes the 1/eps.

**Theorem 4 (uniformity in the cold limit, conditional).** Let (rho, u) be smooth with uniform entropy on [0, T], bounded in
C^6 uniformly for eps in (0, 1], rho >= rho_min > 0, periodic, with |u_x| + |u_xx| >= delta > 0 everywhere. Assume

  (H) with the closure inactive, the averages of rho, m and E have error at most C1 h^r with r > 4 and C1 independent of eps.

Then there is h0 > 0 **independent of eps** such that for h < h0 the closure is never active and sigma is exactly constant.

*Proof.*
(i) *Exact averages satisfy the budget with room to spare.* Expand in h. By (2.1), the kinetic part of X is rho Var(u)/2. Both it and
the kinetic part of K are even in h. They agree at order h^2, and at order h^4 up to terms that each contain a factor u_x, because K
is exact for quadratic u with constant rho, and every correction from rho_x, rho_xx or u_xxx multiplies at least one u_x. Hence
|X - K|_kin <= M (h^4 |u_x| + h^6). The acoustic parts agree in the same way: K is exact at order h^4 where rho_x = 0, so every
order-h^4 discrepancy carries a factor rho_x, and replacing p by p* costs a relative O(h). Hence
|X - K|_ac <= M eps (h^3 rho_x^2 + h^4 |rho_x| + h^6).
For K*, the neighbours have du/h = u_x +- h u_xx + O(h^2), and one of them has |du|/h >= |u_x| + h |u_xx| - O(h^2). So
K* >= c h^2 (|u_x| + h |u_xx|)^2 - M (h^5 |u_x| + h^6) + c eps h^2 rho_x^2.
*Acoustic remainder:* h^3 rho_x^2 = h (h^2 rho_x^2), and h^4 |rho_x| <= eta h^2 rho_x^2 + h^6/(4 eta) for any eta > 0, so with eta small and then
h small it is below K*/8 + M' h^6. *Kinetic remainder:* put a = |u_x|/h. By the delta condition, for h < delta/2,
|u_x| + h |u_xx| >= h (a + delta/2) when |u_x| < delta/2, and >= delta/2 otherwise. So K* >= c' h^4 (1 + a)^2 for small h, while the kinetic
remainder is at most M h^5 (a + h). Altogether |X - K| <= K*/2 and K* >= c'' h^4 for h < h1, with no restriction on eps.
(ii) *Numerical averages.* X, K and K* are smooth functions of the averages with derivatives bounded uniformly in eps, so (H) changes
each by at most C2 h^r. As r > 4 this is below K*/8 for h < h0 <= h1.
(iii) *Induction.* The closure is inactive at step 0. If inactive up to step n, the scheme so far is the one in (H), so (ii) applies
at step n+1. QED

*What is assumed.* (H) is the natural accuracy statement for a fifth-order scheme on isentropic flow, where E is only carried along.
We have not proved it for the nonlinear scheme. Flows with regions of exactly uniform velocity violate the delta condition. There
the closure does act, and the entropy change is the size of the base scheme's error (see the pulse below).

**Theorem 5 (Lax-Wendroff).** Let h, dt -> 0 with dt/h fixed. Suppose the numerical rho, m, E, R stay bounded, rho >= rho_min > 0, they
converge almost everywhere, and top >= 0. Then the limit of (rho, m, E) is a weak solution of the Euler equations with
p = (gamma-1)(E - m^2/(2 rho)).

*Proof.* The scheme is in conservation form with fluxes that are continuous functions of finitely many neighbouring values of
(rho, m, R), consistent with the Euler flux evaluated at the pressure implied by R. By the usual Lax-Wendroff argument the limit satisfies the
conservation laws with that pressure, so it remains to identify it. By (3.2), |(gamma-1)^-1 p - top| <= K + (1+C) K*. For bounded sequences
converging almost everywhere, differences between neighbours tend to 0 in L1. K is bounded by a constant times such differences: the
kinetic part directly, and the acoustic part because (dp)^2/p* <= |dp|. Hence K* -> 0 in L1 and p -> (gamma-1) top almost everywhere. Within a step the
stages use the transported adiabat, which differs from the value at the start of the step by flux differences that also tend to 0. QED

So shocks travel at the right speed, although part of the energy inside the captured layer is held as sub-cell energy.

**Entropy.** Raising e raises R and is a production term of the right sign. Lowering e removes entropy. If the total removed tends to 0,
the limit satisfies (rho sigma)_t + (rho sigma u)_x >= 0. **We have not proved that it does.** Measured: at most 3% of the entropy added.

## 5. Measurements (CPU, float64)

*To be completed from `results/` after independent review.* So far, on three or more grids unless noted:
- Cold sine flow to 60% of the caustic time, N = 50 to 200, p0 from 1e-2 to 1e-14: S exact to round-off, closure never active, energy
  conserved to 1e-15. The standard fifth-order scheme fails for p0 <= 1e-6.
- Isentropic pulse at Mach 1 to 1000: entropy error falls at order 4 to 5, and is 20 to 1000 times below the standard scheme at N = 400.
- Noh, Sod, Lax, collision, strong shock: within a few percent of the standard scheme, slightly better in most.
- LeBlanc and the 10^6:1 expansion run where the standard fifth-order scheme fails, but the expansion is **not** solved (8% shock error).

## 6. Weak points

1. (H) in Theorem 4 is assumed, and flows with exactly uniform patches are excluded.
2. No discrete entropy inequality: entropy removal is measured, not bounded.
3. Positivity (top >= 0) is assumed in Theorem 5. The base scheme does not yet guarantee it.
4. Theorem 5, like Lax-Wendroff itself, assumes convergence.
5. One space dimension, ideal gas, no walls beyond Noh.
6. R is transported at second order where sigma varies, and one more equation is solved per cell.
