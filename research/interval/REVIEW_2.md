# Second referee report: the energy-budget closure, version 2 (`NOTES.md`, `scheme.py`)

**Verdict: stands with limits, and three statements in the notes must be withdrawn.** Conservation, exact adiabats, Theorems 2, 3, 5, 6 and Proposition 4 hold as
stated, and the version-1 frame failure is repaired at moderate speed. But the new tolerance makes the answer in one place depend on what happens elsewhere and
on the length of the box; the scheme is second order, not fifth, when the entropy varies; and the gains over an "ordinary" scheme come from a weak baseline.

Checked by running code unless marked *(argument)*. One reviewer, one dimension, CPU float64, SSPRK(10,4), CFL 0.5. My baselines are home-made too, so treat small
differences as undecided. `review2_lib.py` holds them, built on the same WENO-Z, HLLC and time stepper as `scheme.py`:

- `cons`: ordinary fifth-order finite volume, characteristic reconstruction of (rho, m, E), positivity fallback. No fourth variable.
- `dualE`: `cons` where top > 1e-3 E, otherwise the transported adiabat, with the bank carried with the gas. E is never overwritten.
- `dualG`: the same with a frame-free threshold, 1e-3 rho (max u - min u)^2/8. It is global, like C2, but does not vanish.
- `dualS`: the notes' own budget used as a plain switch: total energy as soon as the budget is exceeded, no interior value.

| Statement | Verdict |
|---|---|
| Theorem 2 (conservation) | Correct |
| Theorem 3 (constant sigma) | Correct, including the limited faces and all stages |
| Proposition 4 (accounting) | Correct. It is an identity: sum E is conserved, so sum X changes by minus the rest |
| Theorem 5 (conditional exactness) | Correct. The hypothesis is plausible: measured r = 3.0 to 4.4. It gives no guarantee when the entropy varies: X - K is then as large in order as the width |
| Theorem 6 (Lax-Wendroff) | Correct, but the written proof skips pbar, and its hypothesis top >= 0 is violated in the notes' own flows |
| "A vanishing tolerance ... Galilean invariant" | True, but **not local and not invariant under lengthening the box**. See section 1 |
| "The base is fifth-order" | **Misleading.** The scheme is second order on smooth flow with varying entropy. See section 2 |
| "Noh L1 -52%", "Sod -12%" | **Withdraw.** Against `cons`: Noh +213%, Sod +5%. See section 3 |
| Bounded choice (3.2) | **No measurable benefit.** The same budget as a switch gives the same results. See section 3 |
| Entropy removal | Harmless in Sod. **A real violation in a strong double rarefaction**: S falls to 0.16 S0. See section 4 |

## 1. The most serious problem: the tolerance acts at a distance

C2 rho (max u - min u)^2/N^2 uses the whole domain, so distant gas decides how much heat may be hidden here, instantly.

**Hidden shock heating** (`review2_bubble.py driven`). A dilute region (density 1e-4, pressure 1) at the left holds sound waves of Mach 0.8, fed by the boundary.
A shock tube (pressure 1 against 0.01, density 1) sits at x = 0.7, out of causal contact. Its shocked gas must be the exact Riemann state. Ratios to exact at t = 0.3, averaged over 1, 7, 20 and 45 cells:

| scheme.py | N = 100 | 200 | 400 | 800 | `cons`, N = 200 |
|---|---|---|---|---|---|
| S | 0.20 | 0.38 | 0.82 | 0.96 | 1.001 |
| density | 0.80 | 1.49 | 1.11 | 1.02 | 1.000 |
| pressure | 0.14 | 0.76 | 0.98 | 1.00 | 1.000 |
| distance moved by the shock (exact 0.2337) | 0.210 | 0.220 | 0.230 | 0.2325 | 0.235 |

This is ordinary warm gas, which any conventional scheme gets right. The loss converges away roughly like N^-2, as the formula says, once tolerance/heat < 1.
It depends on the density contrast: at 1e-3, S is 0.81, 0.94, 0.99 for N = 100, 200, 400; at 1e-2 no effect is visible. `dualG` fails the same way (S 0.21), `dualE` does not.

**Release as a burst** (`review2_burst.py 200 1e-4 new`). Same flow, with the driver switched off at t = 0.2. The velocity range falls from 77 to 15 within 0.004, and all the
quiet gas heats at once although nothing has reached it: its pressure goes from 0.81 to 1.53 of the exact value, peaks at 1.60, and drives false waves. The largest
pressure in the tube is 0.86 instead of 0.45. The pressure of `cons` stays within 0.1% throughout. At contrast 1e-3 the overshoot is 5%.

**The result depends on the length of the box** (`review2_domain.py`). Cold sine, 100 cells per wave, V = 100, p0 = 1e-10, 60% of the caustic time, with k identical waves in a
periodic box. The exact solution and the discrete solution of any local scheme do not depend on k:

| waves in the box | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| max S/S0 | **exact** | **3.1e5** | 6.5e5 | 7.6e5 |

With V = 10 and p0 = 1e-10 it is exact for 16 waves and 5.1e3 for 64. So "exact" in the notes' first table holds for a box with one feature. The tolerance scales as (h/L)^2 while
the errors it must cover scale with (h/feature size). A production run with many structures is close to C2 = 0, which the notes say brings the failure back.

**When it does not matter.** *(argument, supported by `review2_bubble.py free`)* In one dimension, freely evolving compressive motion decays so that (max u - min u) t is at most a few
box lengths. The tolerance is then at most a few (h/t)^2, small against the heat of any shock that has crossed many cells. With undriven waves the same test gives S 1.036,
pressure 1.001. This protection disappears with driving or inflow, and in two dimensions, where shear and rotation last. **Do not extend the scheme to 2-D with this term.**

**Accumulation: none.** X is a function of the state, so hidden heat per unit mass never exceeds K/rho + C2 (max u - min u)^2/N^2, however many shocks pass.
For 32 weak shocks inside a strong cold flow (`review2_train.py .05 32 .3`) the quiet gas holds 0.87 and 2.2 times the reference heat at N = 400 and 800: right size, not converged. `dualG` has none.

**The bank at rest is well behaved.** Cold sine to t = 4 (25 times the caustic time), V = 0 and 10: no burst. At V = 0 the thermal energy is within 0.2% of the Lagrangian code at t = 0.5, 1 and 2.
The bank does go negative, down to -0.005 rho (max u - min u)^2, without visible harm.

## 2. Smooth warm flow is second order

rho = 1 + 0.2 sin, p = 1 + 0.2 cos, u = 0.3 sin(. + 1), gamma = 1.4, t = 0.15 (`review2_fair.py warm 0`). Mean density error:

| | N = 50 | 100 | 200 | order |
|---|---|---|---|---|
| `cons` | 3.4e-6 | 1.1e-7 | 3.5e-9 | 5.0 |
| scheme.py | 2.0e-5 | 4.2e-6 | 1.0e-6 | **2.0** |
| scheme.py, two changes below | 3.7e-6 | 1.2e-7 | 4.2e-9 | 4.8 |

At N = 200 the error is 300 times larger. With V = 5 it is 240 times larger. With uniform entropy the order is 4.4, then 3.6. Two causes, both found by changing one thing at a time (`review2_order.py`):

1. **K omits entropy variation.** Thermal energy is R^(g+1)/((g-1) rho), convex in (rho, R), so its sub-cell part is a full quadratic form in the two slopes. K keeps only the
   acoustic part. With varying entropy max|X-K| is then O(h^2): 1.7e-5, 4.1e-6, 1.0e-6 for N = 100, 200, 400, a constant 45% of the width. With the full form it is 3.8e-8,
   2.4e-9, 1.5e-10 (`review2_theorems.py subcell`). pbar, clipped to [ea, ea + acoustic part], inherits the error.
2. **R/rho is a mass-weighted mean, not a cell average.** Reconstructing it directly costs O(h^2). Reconstruct R and divide by the face density.

Either change alone leaves order 2. Both together restore 4.8 to 5. **I tested the pair on this one problem only, not on shocks or cold flow.**

## 3. Fair comparison

Density error at N = 400, scheme.py against `cons`:

| Sod | Lax | strong shock | collision | Noh | Shu-Osher |
|---|---|---|---|---|---|
| +5% | +12% | +12% | **-10%** | **+213%** | **+60%** |

- **Noh**: 2.06e-2, 1.70e-2, 1.02e-2 against 8.6e-3, 5.2e-3, 3.2e-3 for N = 100, 200, 400.
- **Shu-Osher**: at N = 200 the fine wave train has amplitude 0.56 (`cons` 0.99, reference 1.57). At 400 and 800 the error stays 1.6 and 1.8 times larger. (Reference: mean of `cons` and
  scheme.py at N = 3200, which differ by 1.2e-3.)
- The `standard` mode takes pressure from cell averages and is second order, as the first report said. The percentages in section 5 of the notes measure that weakness.

**Cold smooth flow**, p0 = 1e-10, mean density error and max S/S0:

| | V=0, N=50 | V=0, N=100 | V=10, N=50 | V=10, N=200 | V=100, N=50 | V=100, N=100 |
|---|---|---|---|---|---|---|
| dualE | 6.1e-3, 2e7 | 2.2e-3, 5e6 | 3.7e-3, 1 | 9.9e-6, 1 | 1.5e-2, 1 | 2.7e-3, 1 |
| dualG | 3.1e-3, 2e7 | 6.1e-5, 5e6 | 2.3e-1, 2e8 | 9.9e-6, 1 | 4.5e-1, 1e9 | 9.3e-2, 1e8 |
| **scheme.py** | **3.6e-4, 1** | **2.4e-5, 1** | 3.7e-3, 1 | 9.9e-6, 1 | 1.5e-2, 6e6 | 2.7e-3, 1 |

**Cold collision against the Lagrangian code**: density error outside the core, relative pressure error, mean S/S0 ahead of the shocks.

| | V=0, N=100 | V=0, N=400 | V=10, N=100 | V=10, N=400 | V=100, N=200 (p0 = 1e-6) |
|---|---|---|---|---|---|
| dualE | 0.048, 1.5%, 1e5 | 0.0053, 0.46%, 1e4 | 0.20, 12%, 1.03 | 0.030, 1.2%, 1 | 0.35, **100%**, 1 |
| dualG | 0.048, 1.5%, 1 | 0.0051, 0.46%, 1 | 0.21, 13%, 4.8 | 0.049, 2.3%, 1 | 0.17, 8.4%, 1.002 |
| dualS | 0.054, 2.0%, 1 | not run | 0.20, 4.0%, 170 | not run | not run |
| scheme.py | 0.056, 2.1%, 1 | 0.0106, 0.64%, 1 | 0.21, 4.9%, 9e3 | 0.044, 1.8%, 1 | 0.20, 7.3%, 5.3 |

What this shows:
1. **On the notes' central test (V = 0), a one-line dual-energy switch, `dualG`, does as well or better**: exact S ahead, half the density error at N = 400.
2. **scheme.py is clearly better in one place: cold smooth flow on coarse grids.** Density errors are 8.5 and 17 times smaller at V = 0, N = 50, and no fixed threshold tested matches it at all speeds.
   `dualE` loses all shock heat at V = 100. A threshold with the RAMSES term rho dv^2/4 matches it on smooth flow but loses cold shocks (pressure error 17% to 29%, growing with N).
3. **That merit belongs to the budget, not to the clip.** `dualS` has the same density error as scheme.py to three digits on cold smooth flow (V = 0 and 10) and within 7% in the collisions, Sod, strong shock, Noh and
   Shu-Osher. At V = 10, N = 100 its pressure error is 19% smaller.
   The interior value, the only part the novelty search did not find, has no demonstrated effect.
4. Exact S on its own proves little: p0 = 1e-10 has no dynamical effect, so S = S0 says only that the closure did not act.

**Cost.** One stage costs 3.2, 2.0 and 2.2 times a lean fifth-order stage at N = 100, 400 and 1600 (`review2_cost.py`, CPU). Step counts are equal. At equal cost the losses above are larger.

## 4. Entropy

**Sod** (`review2_entropy.py where`). Removal at the shock falls with N (1.3e-3, 6.5e-4, 3.3e-4). At the contact it does not (4.9e-4 to 4.1e-4) but is matched by what is
added there. min S is 0.9946 S0 at N = 100, against 0.9951 for `cons`. This is churn, as the notes suspected.

**Double rarefaction** (u = -2 and 2, p = 0.4, gamma = 1.4, "123"). S may not fall below S0 anywhere. It does, in the 2 or 3 central cells:

| | N = 100 | 200 | 400 | 800 |
|---|---|---|---|---|
| min S/S0 at the end, scheme.py | 0.168 | 0.165 | 0.160 | 0.158 |
| `cons` | 1.000 | 1.000 | 1.000 | 1.000 |

During start-up it reaches 0.01 (N = 100 and 400). The depth does not shrink with N; the mass involved does (2e-3 to 2e-4). In fairness, `cons` overheats the centre to 8 times the exact S and
scheme.py to 2, and the mean errors of scheme.py in p and S are smaller. With u = -1 and 1 nothing happens. A sonic rarefaction shows only a start-up dip to 0.945, and I found no expansion shock.
**A lower bound S >= min of the neighbours' S before the step is missing** from (3.2).

## 5. Theorems against the code

- **Theorem 5.** With the closure off, max|X - K - exact| has order 4.0 to 4.1 (V = 0), 3.0 to 4.4 (V = 10) and 3.1 to 3.9 (V = 100), the same for p0 = 1e-6 and 1e-14. So r > 2 is supported
  and does not hide everything. It does hide the size of h0: max|X-K|/width is 0.02, 0.17, 0.65 at N = 100 for V = 0, 10, 100, and the C2 part of the width
  falls like 1/k^2 with k features in the box. State this, and that uniform entropy is essential (section 2).
- **Theorem 6.** Still valid. The missing line: |pbar/(gamma-1) - top| <= |ea - top| + K + 2 K*, which tends to 0 in L1. Measured L1 distance 9.3e-4, 5.2e-4, 1.8e-4 for N = 100, 200, 400.
  *top >= 0* is an assumption on the numerical solution, not a property: min top is -3.8e-5, -3.1e-5, -2.5e-5 rho (max u - min u)^2 at V = 10. Where ea <= width the clip has no upper action,
  so negative top is not corrected.
- **Hidden scales.** No dependence on eps or on the test was found. The constants 0.05 and 1e-300 are harmless here. The hidden scale is the box length, through N.

## 6. Required changes

1. Replace the global velocity range by a local, finite-speed quantity, and test it on the driven bubble, the burst and the k-wave box. Until then, say in the abstract that the scheme is not local.
2. Use the full second-order thermal term in K, and reconstruct R, not R/rho. Then recheck shocks and cold flow.
3. Remove "-52%" and "-12%". Report against a real fifth-order scheme, including Noh and Shu-Osher, where the scheme loses.
4. Either show a flow where the clip beats the same budget used as a switch, or drop the clip as a contribution.
5. Add a lower entropy bound, or state the violation in the 123 problem.
6. Add `dualG` and `dualE` to the tables with rho and p errors. State the cost, 2 to 3 times.
7. Complete the proof of Theorem 6 (pbar) and list top >= 0 as unverified.

## 7. What stands

Conservation to round-off with an exactly kept adiabat; the obstruction theorem; the bank flux and pressure reconstruction as cures for the version-1 contact and frame failures; exact S in cold smooth
flow up to V = 100 at N = 100 in a one-wave box; convergent shocks; no accumulation of hidden heat; no late burst in free flows; and a budget that is a better *criterion* than the fixed thresholds tested on coarse, cold, smooth flow.

**Not tested:** two dimensions, other equations of state, gravity, float32, published dual-energy codes, and flows with uniform V above 100.

## Scripts

`review2_lib.py` (schemes), `review2_bubble.py`, `review2_burst.py`, `review2_domain.py`, `review2_train.py`, `review2_long.py` (section 1), `review2_order.py`, `review2_theorems.py` (2 and 5),
`review2_fair.py`, `review2_cost.py` (3), `review2_entropy.py` (4).
