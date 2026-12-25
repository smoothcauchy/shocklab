# Extreme expansions: why the shock position is wrong, and a conservative repair

**Status: reviewed, stands with limits** ([REVIEW.md](REVIEW.md)). Read these corrections first; the text below is the original.

- **A simpler method does as well.** A plain uniform mesh started from the local exact Riemann solution, once the fan is 8 to 16 cells wide, matches or beats the telescoping
  start for less work: on the density-gradient problem at N = 1600, 0.13% for 1.7e5 cell updates against 0.28% for 4.0e5. It needs the same information. So summary point 4 is wrong.
  Telescoping keeps an advantage for smeared jumps and jumps created during the run.
- **"0.01%" is a favourable setting.** Across the author's own settings it is 0.01 to 0.25%. The reviewer's separate code went from 19% to 0.1%.
- **"N = 1600" is the base mesh.** The run starts with 3,100 cells, the finest 1/4096 of a base cell. Cost is 2.1 times uniform at N = 1600, but 21 times at N = 400.
- **A bug affected every `telescope.py` and `breakout.py` table, now fixed and rerun (2026-12-24).** A bit-exact width test gave only 7 to 28% of uniform cells the intended slope. The numbers below are the new ones, from
  `results/width_fixed/`. Every old value stands next to its new one in `results/width_fixed/comparison.txt`. The uniform grid is worse than first reported (13.0% instead of 10.6% at N = 1600), the graded start nearly the same.
- The law error ~ A/K holds for HLLC and HLL only. Merging cells heats the gas slightly, by as much as the quoted error.
- `run` used to return a failed state without raising an error. It raises now, and no run failed.
- **Gate 6 is not met:** the error does not fall on every refinement, and the four baselines were not reproduced first.

Problem: gamma = 1.4, left (1, 0, 1), right (1e-M, 0, 1e-M), stopped when the exact shock has moved 0.25 of the domain.
"Error" is always (shock distance - exact)/exact. All numbers were computed here in float64; raw output is in `results/`.
Labels: **Theorem** (proved below), **Measured**, **Conjecture**. No novelty is claimed: graded meshes, adaptive refinement and
exact Riemann fluxes are standard, and no systematic literature search was done.

## Summary

1. **Mechanism.** The whole error is made while the fan is narrower than about 4 to 8 cells. The gas that ends up next to the
   contact is then a small part of *one* cell. For M = 6 and N = 1600 the entire left star state holds 0.010 of one initial cell.
   That gas gets the wrong velocity and entropy in the first steps, and nothing later corrects it.
2. **Scaling.** The grid at which the star state holds one initial cell is N1 = 583, 3.6e3, 2.4e4, 1.6e5, 1.1e6 for M = 3..7.
   On a uniform grid the error is about A/K with K = N/N1 and A = 0.012 to 0.023. For M = 6, 1% needs N = 200,000.
3. **Repair.** Start on a mesh graded towards the jump and merge its finest cells in pairs as the fan grows ("telescoping
   start", `telescope.py`). Same scheme, one flux per face, conservative to round-off (5e-16). For M = 6 the error at N = 400, 800, 1600,
   3200, 6400 is 0.40, 0.12, 0.03, 0.01, 0.01%.
4. **What this is not.** It is local refinement near the jump, by a factor 2^12 at t = 0. "N = 1600" is the base mesh. No scheme
   tried on a strictly uniform mesh met the target.

## 1. Mechanism

**Theorem 1 (one run contains all grids).** Take Riemann data with the jump on a cell face, an unbounded uniform grid, and any
scheme whose update depends only on cell values and dt/dx, with dt/dx set by a CFL rule. Then the values after n steps depend on
(cell index, n) but not on dx. *Proof.* Induction on n: the initial values and dt/dx are the same functions of the index for every
dx. ∎ So refining the grid is the same as running longer, and the error is a function of the number of cells crossed. This also
covers schemes that store slopes. (The last step, shortened to hit the final time, is the only exception.)

**Theorem 2 (mass count).** In the exact solution the left star state at time T holds
K = (c_L T/dx) (p*/p_L)^((g+1)/(2g)) initial cells of dense gas.
*Proof.* Mass crosses the fan tail at the rate rho* c* per unit time. With S constant, rho* = rho_L (p*/p_L)^(1/g) and
c* = c_L (p*/p_L)^((g-1)/(2g)). Multiply. ∎

**Measured: it is the start and nothing else** (`e02_start.py`). Same scheme, but started from exact cell averages at the moment
the fan head has crossed n0 cells (M = 6, PLM + HLLC):

| n0 | 0 (ordinary) | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| N = 1600 | +13.0% | -11.9% | -3.2% | -0.74% | -0.17% | +0.03% |
| N = 6400 | +10.8% | -5.6% | -1.3% | -0.23% | -0.05% | 0.00% |

The scheme is adequate afterwards: dissipation in the tail, the contact and the thin-gas shock cost less than 0.2%. The n0 = 1
column also shows that a perfect first cell is not enough: the next few steps matter as well.

**Measured: candidates, one at a time (M = 6)**

| Candidate | Verdict |
|---|---|
| Wave-speed estimates | **No effect.** HLLC puts S_R at 775 instead of 5.8, but exact speeds change the error by 0.2 points at most (`e12_flux.py`) |
| HLLC's single jump in place of the fan | **Largest single source for HLLC, and only at the start.** The first gas across the face gets velocity 0.85 and internal energy 2.14 instead of 1.69 and 1.49. With the exact flux: -2.2% at N = 1600 instead of +13.0%. Using the exact flux for 20 steps and HLLC afterwards agrees with the exact flux throughout to 0.12 points; for 50 steps, to all printed digits |
| Entropy error in the fan | **About half.** Swapping in exact S at n0 = 8 moves the final error from +13.0% to +3.5% (`e03_swap.py`) |
| Velocity (momentum partition) | **About as large.** Swapping in exact u alone gives +5.1%. Errors in rho act the other way (about -5 points). The swapped states are not conservative (defects up to 0.12 cells in the runs quoted), and two of the eight combinations failed, so these shares are rough |
| Later dissipation in the tail, resolution of the thin gas | Not significant, from the table above |

**Measured: why it never heals** (`e04_law.py`, `e05_split.py`). phi = p^(1/g) is a conserved density away from shocks, and dense
gas starts with phi = rho. Let B be the excess of phi in the dense gas, in initial cells. B freezes at about 0.1 (0.095, 0.098,
0.113 for M = 3, 4, 5). At p* this gas fills B/rho* cells (1/rho* = 1811 for M = 6), pushes the contact ahead by that fixed
distance, and so gives

    error = (c*/u*) B / K.

This accounts for 90-94% of the late error at M = 3, 69-72% at M = 4 and 61-63% at M = 5. The rest is a pulse at the fan tail:
the contact ran too fast at first, the fan expanded past p*, and a weak shock recompresses it. The two parts together reproduce
the shock displacement only to about 15-30%, so this law is an explanation of the size, not a precise formula.

**Measured: scaling with N and M** (`e01_scaling.py`, uniform grid, PLM + HLLC). error x K is constant once K > 1:

| M | N1 | error x K | N for 1% |
|---|---|---|---|
| 3 | 583 | 0.023 | 1.4e3 |
| 4 | 3.62e3 | 0.0185 | 6.7e3 |
| 5 | 2.36e4 | 0.0155 | 3.7e4 |
| 6 | 1.58e5 | 0.0125 | 2.0e5 |

The M = 6 row was a prediction (1.0% at N = 204,800, extrapolated from M = 3 to 5) made before the run, which gave 0.96%
(`e17_predict.py`). For large M, N1 grows about like 10^(6M/7).
For K << 1 the error peaks at 8, 13, 18 and 23% for M = 5 to 8, is not monotone, and changes sign on coarse grids. The "0.7% at N = 400" is that crossing.

## 2. What a uniform grid cannot do

**Theorem 3 (entropy floor).** Let s = ln(p/rho^g), so s = 0 in the undisturbed dense gas. Let a conservative scheme never decrease
sum(rho s) (first-order Godunov has this property if no wave crosses more than one cell per step), and let H_k be the increase of sum(rho s) after k steps. Let D be the cells in
which at least half the mass is dense gas, m_R the thin gas in disturbed cells, s_R >= 0 its initial s, and s_max >= 0 the largest
s. Then at every later time

    sum over D of (phi - rho)  >=  (H_k + m_R s_R - 2 m_R s_max) / g.

*Proof.* phi = rho exp(s/g) >= rho (1 + s/g), so the left side is at least (1/g) sum_D rho s. Over disturbed cells the total of
rho s is at least H_k + m_R s_R. Disturbed cells outside D have mass below 2 m_R, so they hold at most 2 m_R s_max. ∎

By Theorem 1, H_k does not depend on N: the pollution is a fixed number of initial cells and is only ever diluted.
**Measured** (M = 6, first-order Godunov, `e19_floor_check.py`): H_64 = 0.49, floor 0.34-0.35 cells, actual 0.51, 0.82, 1.17 at
N = 400, 1600, 6400. Once the gas is at p*, the floor means a volume error of at least 1% up to N of about 1.2e5; beyond that m_R
is too large for the bound with k = 64 to say anything useful (this assumes s_max stays at its measured 6.85).
In these runs the first step breaks the "one cell per step" condition, because a CFL rule based on cell averages does not see the
coming front (sound speed 1.2, front speed 5.8). That sum(rho s) never decreased was therefore checked, not assumed (`e11_floor.py`).

Limits of the theorem: it concerns volume at p*, not directly the shock position; it is empty when m_R is large (M = 4,
N = 6400); and it **does not cover second-order schemes**, for which sum(rho s) was seen to decrease.
**Conjecture:** every scheme that advances only cell averages (or averages and slopes) on a uniform grid from t = 0 has
error ~ A/K with A not zero. Evidence: Theorem 1 and the five uniform-grid variants below. A small A for one M is possible by luck.

**Measured: uniform-grid remedies that failed** (M = 6; error in % at N = 400 / 1600 / 3200 / 6400 / 12800)

| Variant | Errors | Comment |
|---|---|---|
| PLM + HLLC (the probe) | +0.7 / +13.0 / +12.9 / +10.8 / +8.0 | baseline |
| Exact Riemann flux | -15.8 / -2.2 / -0.6 / -1.0 / -1.1 | best simple change; not monotone, bad on coarse grids |
| HLL | -0.6 / +12.0 / +12.1 / +10.3 / +7.9 | as HLLC |
| First order, exact flux | +2.4 / +10.5 / +12.9 / +13.7 / +13.2 | still rising at N = 6400 |
| Dense gas forced isentropic by a gas label, total energy conserved, excess carried as unresolved kinetic energy | -19.9 / +0.5 / +1.9 / +1.4 / +1.0 | uses an oracle, and is still not monotone: entropy is only half the story |
| Same with a generic shock sensor instead of the label | -5.3 / +9.0 / +9.4 / +7.8 / +6.0 | the sensor cannot separate shock and fan in the first cells |
| Shock sensor + exact flux | -9.2 / +6.9 / NaN | breaks down |

Slopes in log variables were already ruled out by the planning probe and were not repeated.

## 3. The repair: telescoping start

Refine around the jump at t = 0 with cells h_l = dx/2^l, l = 1..L. Remove level l, by adding its cells in pairs, once sound has
crossed 2 n0 of them; the fan then still covers n0 cells of the next level. After L merges the mesh is the uniform one.
By Theorem 1 each level costs the same number of steps, so the extra cost grows like L, not 2^L.
- *Conserved:* one flux per face and pairwise addition. Mass, momentum and energy balance to 5e-16 of the total.
- *Needed as input:* the position of the jump, the sound speed there, n0 and L. L may come from one ordinary Riemann solve at the
  jump (`levels`, which aims at K 2^L >= a target). Overshooting is cheap: L = 8 to 14 changes the cost by 15% (n0 = 8).
- *Not used:* the exact solution, constant states, or the wave pattern.

**Measured, Riemann family** (HLLC, n0 = 16, L = 12 for M = 6 and 8 for M = 4; `results/width_fixed/e07_headline_*.txt`)

| N | 400 | 800 | 1600 | 3200 | 6400 |
|---|---|---|---|---|---|
| M = 6 uniform | +0.7% | +9.6% | +13.0% | +12.9% | +10.8% |
| M = 6 telescoping | +0.40% | +0.12% | +0.03% | +0.01% | +0.01% |
| M = 4 uniform | +4.7% | +4.8% | +3.4% | +2.1% | +1.1% |
| M = 4 telescoping | +0.28% | +0.11% | +0.04% | +0.01% | +0.01% |

The uniform row for M = 6 now agrees with the probe on every grid. An earlier version explained the gap between them by the treatment of negative face states. That was wrong: it was the width bug. n0 = 4 is too small
(-0.89% at N = 400, -0.38% at N = 1600). n0 = 8 gives +0.11, -0.03, -0.05, -0.01, +0.01%. The exact flux agrees with HLLC to 0.2 points at N = 400 and 0.1 or better beyond.

**Measured, not Riemann problems** (`problems.py`; n0 = 16, L = 12 for M = 6 and 8 for M = 4). The reference is a separate
Lagrangian code with mass-graded zones (`lagrange.py`), which shares only the Riemann solver. On the Riemann problem its contact
error is 0.27, 0.07, 0.02% on three levels.

| Error in % at N = | 400 | 800 | 1600 | 3200 | 6400 | uniform, 1600 / 6400 |
|---|---|---|---|---|---|---|
| Density gradient on both sides, M = 6 | 1.15 | 0.60 | 0.28 | 0.10 | 0.07 | 11.0 / 7.0 |
| Dense gas already moving and compressed unevenly, M = 6 | 1.03 | 0.49 | 0.19 | 0.07 | 0.04 | 15.6 / 12.2 |
| Cylinder, M = 6 | 0.48 | 0.19 | 0.10 | 0.04 | 0.04 | 12.4 / 9.2 |
| Sphere, M = 6 | 0.50 | 0.22 | 0.09 | 0.04 | 0.01 | 11.6 / 8.6 |
| Density gradient, M = 4 | 1.10 | 0.55 | 0.28 | 0.13 | 0.06 | 2.0 / 0.5 |
| Moving gas, M = 4 | 0.87 | 0.38 | 0.20 | 0.09 | 0.05 | 3.8 / 1.1 |
| Cylinder, M = 4 | 0.28 | 0.13 | 0.06 | 0.04 | 0.03 | 2.7 / 0.8 |
| Sphere, M = 4 | 0.38 | 0.16 | 0.06 | 0.05 | 0.03 | 2.4 / 0.7 |

The reference position is extrapolated from two levels assuming first order, and is uncertain by about 0.1% of the distance.
**Entries below 0.1% therefore only show agreement with the reference to that accuracy.**

**Measured, rule fixed in advance** (`e18_blind.py`, rerun once after the bug fix with the same rule: n0 = 16, K 2^L >= 40, seven Riemann problems not used before,
including LeBlanc, separate pressure and density ratios, moving frame, gamma 1.3). Largest error 0.37% at N = 400 and 0.16% at
N = 1600. At least three of the seven are not strictly decreasing, always at errors of 0.1% or less: this rule fixes the effective resolution
K 2^L, so it is not meant to converge. For convergence keep L fixed or raise the target with N.

**Measured, a jump created during the run** (`breakout.py`). A strong shock leaves dense gas and enters thin gas (M = 6). The plain
scheme gets *worse* on refinement: +11.9, +12.8, +16.0, +17.0% at N = 800 to 6400. Here levels are also added as the shock
approaches, while the gas at the jump is undisturbed (conservative to 3e-15). With 16-cell levels and a wide approach zone (`left` = 5.2) the error is
0.61, 0.36, 0.12, <0.01% at N = 400 to 3200. With a narrow zone (1.3) it settles near -0.4% (n0 = 16) or -0.8 to -1% (n0 = 8) and does
**not** vanish on refinement. The zone width was tuned on this problem.

**Cost** (N = 1600, M = 6): cell updates +19% for n0 = 8 and 2.1x for n0 = 16; steps 2.0x and 3.0x; single-thread time 1.6x and
2.6x on a machine that was also doing other work. When all of the domain moves ("moving gas"), 3.3x the updates, since every cell
takes the smallest step. Breakout: 4x to 7x. A uniform grid with 1% error would need roughly 10^4 times the updates.

## 4. Weakest points

1. **It is refinement.** If the target is read as "N cells, never more", it is not met, and Section 2 suggests it cannot be met
   reliably. The best strictly uniform result is the exact flux: -2.2 to -3.8% at N = 1600, not monotone.
2. **The jump must be known.** Its place is an input. A jump at an unknown place, several interacting jumps, or one that forms
   gradually would need a refinement criterion, which was not built.
3. n0 = 16 and L = 12 were chosen after scanning n0 = 4, 8, 16 and L = 0..14. The blind test limits this bias but covers only
   Riemann problems.
4. "Decreasing on every refinement" holds for the tables above at CFL 0.9. At CFL 0.3 and 0.6, and for M = 8, the error stays below
   0.16% from N = 800 on but is not monotone (`results/e15_robust.txt`).
5. Only the shock position is repaired to this level. The contact is still smeared, and the pointwise relative density error at
   N = 1600 is 5% (it was 146%). It falls only slowly on refinement: 9.6, 6.1, 5.2, 2.5, 2.1%.
6. Everything is one-dimensional. In two dimensions the graded zone follows a curve and costs correspondingly more.
7. Merging changes array sizes, which does not suit JAX. If the gas around the jump is at rest, a fixed-size window that is
   coarsened and re-padded should do the same job. That was not tested. Neither was single precision.
8. In cylindrical and spherical geometry only mass and energy are conserved quantities, and only they were checked.
9. Li & Wang's solver was **not** implemented, so there is no head-to-head. Their text gives neither domain nor final time. Assuming
   [0, 1], jump at 0.3, t = 0.12, 300 cells give K = 0.18, where our plain scheme is 5.1% off and the telescoping start 0.2%
   (`results/e16_literature.txt`). By Theorem 1 their result must also be a function of cells crossed, so it is worth testing at M = 6.

## 5. Files

`solver.py` uniform-grid laboratory; `telescope.py` the repair; `breakout.py` its two-directional version; `lagrange.py` reference;
`common.py`, `problems.py` set-up; `e01`-`e19` one experiment each, usage in the first lines, output in `results/` under the same number.
Run from this folder. Order matters once: `e09_reference.py` (level 3 takes 3 to 5 minutes) before `e10_general.py`.
