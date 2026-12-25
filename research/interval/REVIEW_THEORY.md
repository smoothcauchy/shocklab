# Referee report: the energy-budget closure (`NOTES.md`, `high.py`)

**Verdict: stands with limits.** Conservation, the entropy, formula (3.1), exact adiabats and the Lax-Wendroff statement hold, some
after small repairs. **Theorem 4 does not stand as written: its hypothesis (H) is false for this code.** The property it is meant to
secure, adiabatic error bounded independently of eps, fails in practice: the headline test, seen from a moving frame, heats by a
factor that grows like 1/p0.

Checked by running code unless marked *(argument)*. One reviewer, one space dimension, CPU float64.

**Versions.** `high.py` changed during the review: the face value of sigma is now limited. "Old" is the version without the limiter,
"new" is the current one (SHA-1 `c6c79dbf...`). Every number below is **new** unless marked old.

| Statement | Verdict |
|---|---|
| Theorem 1 (obstruction) | Correct with a fix to its last sentence. Covers fewer schemes than the text suggests; a stronger version is given below |
| Theorem 2 (conservation) | Correct |
| Entropy -(rho p)^(1/(gamma+1)) strictly convex | Correct for gamma > 1 |
| Formula (3.1) | Correct. True leading remainders given below |
| Theorem 3 (exact adiabats) | Correct for the code as written, old and new |
| Theorem 4 (uniformity) | **Wrong as stated for this code.** (H) fails twice. Parts (i) to (iii) survive with a different hypothesis |
| Theorem 5 (Lax-Wendroff) | Correct with small fixes. It does not give entropy solutions |
| "Standard fifth-order scheme" as baseline | **Not a fair baseline.** It is second order in entropy by construction |

## 1. The most serious problem: the result depends on the frame

`review_flows.py boosted`: the cold sine flow of the notes with a constant velocity V added. The exact answer is still S = S0 everywhere.
gamma = 5/3, 60% of the caustic time, CFL 0.5, WENO5. The table gives max S/S0:

| V = 10, p0 = 1e-6 | N = 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| standard | failed | failed | failed | failed |
| de-averaging (`dual.py`) | 2.2e3 | 248 | 51 | 1.35 |
| **interval** | **2.4e3** | **134** | **8.6** | **1.45** |
| dual energy, eta = 1e-3 | 1 | 1 | 1 | 1 |

At N = 200, V = 10:

| p0 | 1e-4 | 1e-6 | 1e-8 | 1e-10 | 1e-12 |
|---|---|---|---|---|---|
| max S/S0 | 1.076 | 8.55 | 758 | 7.6e4 | 7.6e6 |

So max S/S0 - 1 = 7.6e-6/p0. This is the 1/eps growth that the scheme was built to remove. It is not specific to V = 10: with V = 2 and
p0 = 1e-10 the values are 1.8e5, 9.5e3 and 176 for N = 50, 100, 200.

*Why.* X, K and K* are Galilean invariant, but the errors of the base scheme in rho, m and E are not. Advection by V produces errors
that do not cancel in X = E - m^2/(2 rho) - ea. With the closure switched off (`review_hypothesis.py`), max |X-K|/K* is:

| | N = 50 | 100 | 200 | 400 |
|---|---|---|---|---|
| exact averages (V = 10) | 0.098 | 0.027 | 0.007 | 0.003 |
| scheme, V = 0 | 0.29 | 0.34 | 0.12 | 0.07 |
| scheme, V = 10 | 133 | 70 | 33 | 20 |
| scheme, V = 100 | 523 | 556 | 291 | 145 |

The formula for K is therefore fine. The numerical averages are not accurate enough for it. The constant C does not help: for C = 0.5, 1, 2, 10
max S/S0 at N = 200 is 7.6, 8.6, 9.1, 7.7.

**What can honestly be claimed (unconditional, one application, immediate from the clip):**

    |e - ea| <= max(|X - K| - C K*, 0),   so the relative change of S is at most (error of the base scheme in X) / ea.

That is a real improvement over the usual recovery, whose error is rho Var(u)/2 = O(h^2) even for perfect averages. It is still of the
form h^r/eps. It is not uniform in eps.

## 2. Statement by statement

### Theorem 1

The two states are legitimate and the bound rho s^2 h^2/48 is right. Three corrections.

1. *Last sentence.* "Relative to a thermal energy proportional to eps this is h^2/eps" does not follow: state B does not have thermal
   energy proportional to eps. A recovery that returns 2 tA tB/(tA + tB) has relative error (tB - tA)/(tB + tA) < 1 on both. **Fix:** both states are isentropic, so both belong to the family over
   eps in (0, 1]. No recovery has relative error below (tB - tA)/(tB + tA) on both, and this tends to 1 as tA/(rho s^2 h^2) -> 0.
2. *Scope.* It covers schemes that compute pressure from a cell's own averages (MUSCL or PPM on primitive variables, `standard`). It does
   **not** cover conserved-variable reconstruction with pressure from face values, finite-difference WENO (point values, no variance
   term), de-averaging schemes (WHAM, McCorquodale-Colella) or discontinuous Galerkin.
3. *"So a cure must use neighbouring cells"* suggests that neighbours suffice. They do not.

**Stronger statement *(argument, checked in `review_misc.py obstruction`)*.** Let rho be constant, uA = s x and uB = s x + a h^k phi(x/h), with
phi smooth, 1-periodic and of zero mean over each cell. uB is bounded in C^k uniformly in h. All averages of rho and m agree. With thermal
energies that differ by the constant |s a h^(k+1) <y phi> + a^2 h^(2k) <phi^2>/2| rho, all averages of E agree too, **in every cell**. So any
scheme that evolves only averages of rho, m and E, with any stencil and any order, returns the same numbers for both, and its worst relative
error over C^k data tends to 1 when eps << h^(k+1). Numerically, for k = 2 and N = 20, 40, 80, all averages agree to 2e-16 while the thermal
energies are 1e-12 and 5.0e-7, 6.3e-8, 7.9e-9.

This is the theorem the notes need. It covers the schemes people use, and it justifies carrying a fourth variable.

### Theorem 2

Correct. `fix` writes only component 3 of the state, and E changes only by flux differences. The price should be stated: the pressure in
the fluxes is not the pressure of (rho, m, E), and the difference is stored silently in E.

### Entropy

Correct. With q = rho E - m^2/2 and b = 1/(gamma+1), the leading minors of the Hessian of -q^b (order E, m, rho) are
b(1-b) rho^2 q^(b-2), b^2 (1-b) rho^2 q^(2b-3) and b^3 (1-2b) q^(3b-3). All are positive exactly when b < 1/2, that is gamma > 1.

The remark that the limit satisfies the entropy inequality *if* the removed amount tends to 0 is right, and correctly labelled as unproved.
Removal is not always small: in the `patch` flow with p0 = 1e-10 the closure lowers S to 5e-3 S0 (N = 200) and 3e-4 S0 (N = 400).

### Formula (3.1)

Verified with SymPy for general rho(x), u(x), p = S rho^gamma, exact averages and mass-weighted mean velocities (`review_expansion.py`):

    kinetic:   X - K = -h^4 u_x [22 rho^2 u_xxx + 6 rho rho_x u_xx + (8 rho rho_xx - 5 rho_x^2) u_x] / (1440 rho) + O(h^6)
    acoustic, K with the local p:
               X - K = -h^4 S rho^(g-4) g rho_x [(81 g^2 - 233 g + 146) rho_x^3 + (240 g - 232) rho rho_x rho_xx + 88 rho^2 rho_xxx] / 5760 + O(h^6)
    acoustic, K with p* as in the code:  add  + h^3 g^2 p |rho_x|^3 / (24 rho^3)

So K is exact at h^2, and at h^4 where u_x = 0 and rho_x = 0, as claimed. With p* the leading remainder is of order **h^3**, not h^4.

### Theorem 3

Correct for the code as written.

- *Limiter (new).* For constant sigma the allowed deviation is 0, so constants are reproduced exactly.
- *State fallbacks* return the cell value of sigma, which is the same constant.
- *Upwinding:* the flux of R is s0 times the mass flux. *Ghost cells:* periodic, outflow and wall all copy sigma.
- *Runge-Kutta:* the stage weights sum to one (10/25 x 15 - 5 = 1, and 10/25 + 0.6 = 1).
- *Closure once per step:* stages use the transported adiabat, so nothing acts between steps.

"It does not involve the size of p" is slightly too strong, since K contains (dp)^2/(gamma p*).

### Theorem 4

**(H) is false for this code, in two independent ways.** It asks for errors C1 h^r with r > 4 and C1 independent of eps.

1. *Time stepping.* SSPRK(10,4) is fourth order. With dt proportional to h the error is O(h^4), the same order as K* where u_x = 0. The ratio
   then tends to a constant, not to 0. Closure off, V = 10, linear weights, CFL 2:

   | N | 200 | 400 | 800 | 1600 |
   |---|---|---|---|---|
   | max abs(X-K)/K*, dt ~ h | 0.11 | 1.61 | 3.42 | 4.16 |
   | same, dt ~ h^(5/4) | | | 0.73 | 0.34 |

   With dt ~ h the ratio *grows* and stays above 1, so the closure is active for every small h: the conclusion is false there, not only
   the hypothesis. At CFL 0.5 the constant is 256 times smaller, so this matters only for large V T or very fine grids. The theorem
   states no CFL restriction and needs one.
2. *Stagnation points.* In cold flow the solver switches sides within one cell where u = 0. The two one-sided fifth-order face errors then differ
   by O(h^5) across one cell, which leaves an O(h^4) residual that stays there. At rest, time error removed (`review_stagnation.py`), the
   max error of rho always sits in the cell next to u = 0, with orders 3.90, 3.97, **4.00** for N = 800, 1600, 3200. Away from
   those points the order is 4.6 to 4.8.
   For eps = O(1) the switch is spread over many cells, so the constant is not uniform in eps, which is the point of (H).

**Is (H) hiding the difficulty? Yes.** While the closure is inactive, (rho, m) solve isentropic Euler and E is carried along, so there is **no
circularity** and the induction in (iii) is sound. But (H) is then a uniform max-norm convergence theorem in the limit eps -> 0, where the
system becomes only weakly hyperbolic (pressureless gas). The usual symmetrizer degenerates there and one derivative is lost.
That is the hard part of the problem, not a "natural accuracy statement". C1 also depends on the frame through the C^6 norm of u, which is
why V = 10 already fails at practical N.

**Replacement.** Only X matters. Assume instead

    (H') with the closure inactive, |X_numerical - X_exact| <= C1 h^r with r > 4, C1 independent of eps, and dt = O(h^(r/4)).

This is consistent with the data: at rest the errors at stagnation points nearly cancel in X (ratio 0.29, 0.34, 0.12, 0.07, 0.04 for N = 50 to 800). It
is weaker than (H) and concerns a Galilean-invariant quantity, although C1 still depends on the frame through the scheme. It is unproved. For K and
K* it is enough that rho and v have errors O(h^4), because they enter through products of differences.

**The inequalities in (i).**
- |X - K|_kin <= M (h^4 |u_x| + h^6): correct, see the expansion above.
- |X - K|_ac: correct, including the h^3 term from p*.
- *Lower bound for K\*:* the remainder M (h^5 |u_x| + h^6) is **wrong by one order**. Squaring |u_x| + h |u_xx| - O(h^2) gives
  M (h^4 |u_x| + h^5 |u_xx| + h^6). Harmless: relative to the main term it is still O(h/delta).
- *Adding "+ c eps h^2 rho_x^2":* the neighbour with the largest kinetic part need not have a large acoustic part. **Fix:** K* is at least the mean of
  K at that neighbour and K in the cell itself, all terms being non-negative. This costs a factor 2.
- *Role of delta:* used correctly. It gives K* >= c'' h^4, with c'' proportional to min(1, delta)^2.
- *Step (ii)* is correct and covers the code's K, which is computed from numerical averages: K and K* are Lipschitz in the averages,
  uniformly in eps.
- *Round-off.* K* is about 65 h^4 for the sine, while X carries errors of order 1e-16 V^2 per step. At N = 3200, V = 10 the ratio is about 4 and
  does not fall when the CFL number is halved. "Never active for h < h0" is a statement about exact arithmetic.

### Theorem 5

The identification of the limit pressure is right. When top >= 0, (3.2) gives |e - top| <= K + C K* (better than the stated K + (1+C) K*),
also when max(..., K*) is the active bound: then e - top <= K* - top <= K*. K* -> 0 in L1 is proved, including the acoustic term: with
p* the largest of the three values, |dp| <= p*/2 and |D2p| <= 2 p*, so (dp)^2/p* <= |dp|/2 and (D2p)^2/p* <= 2 |D2p|. Small fixes:

1. K is computed from pa **before** the closure, while the assumption concerns the stored R. The two differ by dt/h times flux differences, which vanish
   in L1. One sentence is needed.
2. The flux is **not** a continuous function of its arguments: the fallback in `st` and the wave-speed branches of HLLC for cold colliding
   states both jump. Only consistency near equal arguments is needed, and that holds.
3. dt/h need not be fixed (it is not, in the code), only bounded.
4. Convergence of R is an extra assumption compared with the usual theorem. State it as such.
5. "Shocks travel at the right speed" is conditional on convergence. The theorem does not exclude entropy-violating weak solutions.

The shock-tube results agree with the theorem: position errors roughly halve with each refinement in Sod, Lax, collision and strong shock.

The code comment that the second bound "matters only if top <= 0" is wrong. It is the larger one whenever top < K (for C = 1), which is common
in cold flow. No harm was seen.

## 3. Does the scheme cheat?

No. E is never modified, and nothing depends on eps, on the test or on an exact solution. To be disclosed:

- **The S metric only detects closure activity.** p is *defined* as sigma^(gamma+1) rho^gamma, so S = S0 to round-off says that the closure did not
  act. It says nothing about rho or p. Report those too. For p0 = 1e-2, N = 200, the mean rho error is 3.6e-5 (standard), 1.50e-6
  (de-averaging) and 1.50e-6 (interval): exact entropy brings no gain in density over de-averaging.
- R starts from the analytical entropy, information the standard scheme does not receive.
- Absolute constants: 1e-6 in the WENO weights (depends on units), 0.05 in the density fallback, 1e-300.
- The loop stops silently after 200000 steps.

**The baseline is weak.** `standard` takes p from cell averages, so it is second order in entropy whatever the reconstruction.
It also has no positivity fallback, so "fails" means NaN after a negative pressure in a Runge-Kutta stage. A finite-difference WENO5 scheme
already in the repository (`probes/core_jax.py`, periodic, `review_baselines.py`) gives:

| max abs(S/S0 - 1), pulse, N = 400 | standard | FD-WENO5 | interval |
|---|---|---|---|
| Mach 1 | 1.2e-6 | 6.4e-9 | 1.1e-9 |
| Mach 10 | 3.4e-6 | **7.4e-9** | 9.9e-9 |
| Mach 100 | 1.3e-5 | 3.6e-7 | 4.0e-8 |

The advantage in the pulse is a factor 0.75 to 9 over a real fifth-order scheme, not "20 to 1000". (FD-WENO5 does fail on the cold sine
for p0 <= 1e-4, so the case for the closure in cold flow at rest is genuine.)

## 4. Flows that defeat it

1. **Moving cold flow:** section 1.
2. **Uniform patch next to a smooth velocity bump** (`patch`, V = 1, p0 = 1e-6). max S/S0 is 48, 3.9, 1.08, 1.003 for N = 100, 200, 400, 800. With
   p0 = 1e-10 it is 4.8e5, 3.2e4, 897 for N = 100, 200, 400. The notes say that here the entropy change "is the size of the base scheme's error".
   It is that error **divided by p**. Dual energy is exact here.
3. **Shocks running into cold compressing gas, moving frame** (`collide`, V = 10, p0 = 1e-6, T = 0.5). Mean S/S0 *ahead* of the shocks is
   29, 6.2, 2.2 for N = 100, 200, 400. At rest it is 1 (`results/collide_cold.txt`). Dual energy is far worse here (800 to 8800), and
   de-averaging gives 4.6, 1.6, then a collapse to zero pressure. No scheme tested is good.
4. **Moving density contact** (`contact`, 1000:1, uniform u = 1 and p = 1, gamma = 1.4, T = 0.5). The exact solution keeps u and p constant.

   | max abs(u - 1) | N = 100 | 200 | 400 |
   |---|---|---|---|
   | PLM on primitives | 2e-14 | 8e-14 | 2e-13 |
   | FD-WENO5 | 1e-4 | 2e-4 | 4e-4 |
   | standard | 5.2 | 3.2 | 2.6 |
   | **interval** | **5.3** | **4.4** | **4.6** |

   The interval scheme also has max |p - 1| = 0.72, 0.33, 0.35. The error does not decrease. The cause is not the closure alone: both modes of
   `high.py` reconstruct rho and sigma separately, so p at a face is not constant across a contact.
5. **Smooth entropy wave** (`wave`, rho = 1 + 0.5 sin, u = p = 1, one period). Mean rho error at N = 200: FD-WENO5 7.4e-9, interval 1.6e-4 (old: 7.2e-5).
   The pressure error is second order, so the "fifth-order version" is second order as soon as entropy varies.

**Tried without success:** hiding the heat of a weak shock in a background velocity gradient. A strong shock with a velocity jump of at
least one cell's worth of background gradient makes much more heat than K + K* can hide *(argument)*. For shocks at rest the closure behaves well.

**Before and after the limiter.**

| Test | Old | New |
|---|---|---|
| boosted, V = 10, N = 100, p0 = 1e-6 | max S/S0 152, min 0.87 | 134, min 1.000 |
| boosted, V = 10, N = 100, p0 = 1e-12 | failed | runs, max S/S0 1.3e8 |
| patch, V = 1, p0 = 1e-10, N = 100 to 400 | failed on all three | runs, max S/S0 4.8e5 to 897 |
| contact, max abs(u-1), N = 100, 200, 400 | 5.3, 4.4, 4.7 | 5.3, 4.4, 4.6 |
| entropy wave, mean rho error, N = 200 | 7.2e-5 | 1.6e-4 (2.3 times worse) |

The limiter removes the undershoot and the crashes. It does not touch any objection above. Theorems 1 to 5 are unaffected by it.

## 5. What stands

- Exact conservation together with an exactly kept adiabat, for cold flow **at rest in the grid frame**, with no threshold to tune. The
  usual average-based recovery cannot do this, and single-cell dual-energy switches fail in the shock-forming version of this test.
- Formula (3.1), the entropy, Theorems 2 and 3, and Theorem 5 with the fixes above.
- Shock tubes are as good as with the standard mode, and position errors converge.

## 6. Required changes

1. Replace "uniformly adiabatic" by the unconditional bound in section 1. State the dependence on the frame in the abstract, not only in the weak points.
2. Replace (H) by (H') with a time-step condition, and mark Theorem 4 as conditional on an open uniform-stability question.
3. Use the stronger obstruction in place of Theorem 1.
4. Add the boosted sine, the patch and the moving contact to the standard tests. Report rho and p errors beside S.
5. Use a baseline that is fifth order in entropy, with a positivity limiter.
6. Make p, not only sigma, constant across contacts at faces.

A possible cure for the frame dependence, **untested**: add to C K* a computable estimate of the base scheme's own error in X, for example the
difference between X evolved with fifth- and third-order fluxes. It must be shown not to hide shock heating.

## Scripts

`review_expansion.py` (SymPy), `review_hypothesis.py` and `review_stagnation.py` (hypothesis H), `review_flows.py` (flows of section 4),
`review_baselines.py` (FD-WENO5 and PLM), `review_misc.py` (stronger obstruction, constant C, density errors).
