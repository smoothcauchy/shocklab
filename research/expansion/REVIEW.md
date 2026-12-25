# Review of the expansion study

Scope: `NOTES.md`, `solver.py`, `telescope.py`, `breakout.py`, `lagrange.py`, `problems.py`, the `e*.py` scripts and `results/`.
Every number marked *here* comes from a `review_*.py` script in this folder. `review_scheme.py` is an independent code: other flux speeds, limiter,
time stepping, mesh and merge. It shares nothing with the author's solvers. Unless stated: M = 6, gamma = 1.4, errors in % of the shock distance.

## Verdicts

| Claim | Verdict | Why |
|---|---|---|
| 1. The error is made while the fan is a few cells wide | **Stands with limits** | Confirmed in a second scheme. "The whole error" should read "all but about 0.3 points", shown for M = 4 and 6 |
| 2. Error ~ A/K, K = mass count of the star state | **Stands with limits** | K is right (Theorem 2). The law and A = 0.012-0.023 hold for PLM with HLLC or HLL only. With the exact flux A is about 10 times smaller, changes sign and is not constant; at first order error x K keeps growing |
| 3. Telescoping start: 13% to about 0.01% at N = 1600, conservative | **Stands with limits** | The large gain is real and reproduced independently (19% to 0.1%). "0.01%" is a favourable setting: 0.01-0.25% over the method's own parameters. Conservation is exact. A simpler start does as well for less work |
| 4. Works beyond pure Riemann problems | **Stands with limits** | Two plane cases, smeared jumps and breakout confirmed. One jump only, and its sub-cell position must be known |
| Theorems 1, 2, 3 | **Stand** | Small missing hypotheses, below |
| Gate 6 | **Not met in the letter** | The headline run does not fall on every refinement, and the four baselines were not reproduced |

## The most serious problem: the simplest competitor was measured but not compared

Start an ordinary **uniform** mesh at t0 = n0 dx/c from the exact Riemann solution of the two states at the jump. This needs the same inputs as the
telescoping start (jump position, one Riemann solve). It never uses more than N cells and has no merging.
`e02_start.py` contains this run (N = 1600, n0 = 16: +0.03%), but the notes treat it only as a diagnosis. The summary then says "No scheme tried on a
strictly uniform mesh met the target". The notes' own table contradicts that.

I also ran it on the two plane **non-Riemann** problems (`review_work.py`, same scheme for all rows, *here*). Mass and energy can be restored to
round-off by scaling the fan; the errors do not change in the printed digits.

| Error (cell updates) | N = 400 | 800 | 1600 | 3200 | 6400 |
|---|---|---|---|---|---|
| Density gradient, telescoping n0 = 16 | 1.31 (2.4e5) | 0.66 (2.7e5) | 0.28 (4.0e5) | 0.11 (9.0e5) | 0.06 (2.9e6) |
| Density gradient, Riemann start n0 = 8 | 0.89 (1.2e4) | 0.36 (4.3e4) | 0.13 (1.7e5) | 0.08 (6.7e5) | 0.03 (2.7e6) |
| Moving gas, telescoping n0 = 16 | 1.08 (7.4e5) | 0.52 (1.1e6) | 0.18 (2.1e6) | 0.07 (4.8e6) | 0.04 (1.3e7) |
| Moving gas, Riemann start n0 = 8 | 0.21 (2.8e4) | 0.11 (1.2e5) | -0.10 (5.0e5) | -0.09 (2.1e6) | -0.06 (8.4e6) |

The independent scheme agrees: gradient 1.55, 0.54, 0.16, 0.06, 0.00% (`review_warm.py`).

In fairness, telescoping is the more general tool. It handles a jump smeared over several cells, where no Riemann solution applies, and a jump created
during the run. At N = 400 a start with n0 = 16 is impossible, because the shock would already have crossed most of its path. The Riemann start was not
tried on the cylinder, sphere or breakout. So the case for telescoping rests on those problems, not on the headline table.

## A defect that changes the published numbers

`telescope.slope` uses the fourth-order formula only where five cell widths are **equal bit for bit**. Widths are differences of rounded face positions,
so on [0, 1] rounding picks the scheme: only 28, 14, 27, 13, 7% of the cells of the uniform mesh qualify at N = 400 to 6400 (`review_width.py`).
Repeating the runs on [0, N], where widths are exact:

| N | 400 | 800 | 1600 | 3200 | 6400 |
|---|---|---|---|---|---|
| Uniform, as published | -3.64 | +5.53 | +10.56 | +10.74 | +9.63 |
| Uniform, same problem mirrored | -1.85 | +5.53 | +9.24 | +11.16 | +9.62 |
| Uniform, exact widths (identical when mirrored) | +0.68 | +9.56 | **+12.99** | +12.87 | +10.81 |
| Telescoping, as published | +0.432 | +0.120 | **+0.015** | -0.002 | +0.004 |
| Telescoping, exact widths | +0.396 | +0.121 | **+0.034** | +0.014 | +0.013 |
| Telescoping, exact widths, mirrored | -0.013 | -0.145 | -0.008 | +0.110 | +0.118 |

- The notes explain the 13.0% / 10.6% gap by the treatment of negative face states. That is wrong: exact widths alone restore 13.0%.
- All results of `telescope.py` and `breakout.py` are affected and need a rerun after a fix (compare levels, or use a tolerance). The size of the gain survives.

## Is it 0.01%?

`review_sweep.py`, author's code, N = 1600: 0.24% (n0 = 8), 0.03% (12), 0.015% (16), 0.05% (20), 0.09% (32); 0.12% at CFL 0.3; 0.15% for L = 10.
Independent scheme: 0.93% (n0 = 8), 0.10% (16), 0.14% (32). At N = 1600 one cell is 0.25% of the distance, so 0.01% is 1/25 of a cell:
below what the shock measurement can support. "About 0.1%, up to 0.3% for n0 >= 8 in this scheme" is defensible.
n0 >= 12 with L >= 10 keeps every error below 1% from N = 400 on.

## Conservation and heating

`review_merge.py` inspects each merge separately.
- Mass, momentum and energy change by at most 4e-16 of the total in any single merge. Whole runs: 5e-16 or better, breakout 4e-15.
- Merging does heat the gas: sub-cell kinetic energy becomes heat. It is small: 5e-5 of the internal energy of the moving gas per merge. All merges
  together add 0.003 (n0 = 16) or 0.006 (n0 = 8) initial cells of excess volume, against about 0.1 for the plain start.
- Removing that heat (not conservative) moves the shock by 0.03 points at n0 = 16 and 0.1 at n0 = 8 for N >= 1600. That is as large as the quoted error,
  so the 0.01% partly reflects cancellation. The notes do not mention the heating.

## Equal work, and the label "N = 1600"

Work is cell updates on the moving part of the mesh (`review_work.py`, Riemann problem, *here*).

| Method | Start cells | Steps | Updates | Error |
|---|---|---|---|---|
| Telescoping, N = 1600, n0 = 16 | 3100 | 2000 | 3.8e5 | +0.015% |
| Uniform, N = 1600 | 1600 | 657 | 1.8e5 | +10.6% |
| Uniform, **equal work**, N = 2336 | 2336 | 954 | 3.8e5 | +11.4% |
| Uniform, N = 1600, Riemann start n0 = 16 | 1600 | 490 | 1.5e5 | +0.029% |
| Static refinement, N = 1600, 6 levels | 2350 | 10,772 | 1.0e7 | +2.0% |
| Static refinement, N = 400, 9 levels, n0 = 8 | 967 | 20,109 | 1.2e7 | +1.3% |

- Against a uniform mesh of equal work the gain is real, about two orders of magnitude or more. Extra uniform cells do not help at all here.
- Static refinement with one global time step needs 8 times the work for 1.2% (N = 400, 8 levels, n0 = 4) and about 30 times in the rows above. One run
  reached -0.07% at 40 times the work (10 levels, n0 = 4), a single setting that may be a zero crossing. Removing levels is what makes the method cheap.
  Ordinary adaptive refinement that also coarsens would do much the same; I did not test one.
- "N = 1600" is honest only as "base mesh 1600". The run starts with 3100 cells, the finest 1/4096 of a base cell.
- The notes give the cost at N = 1600 only (2.1x). At N = 400 it is **21x** the uniform run, at 800 6x. The first three columns of the headline table
  differ by only 1.6x in work. Breakout is quoted as 4x to 7x; it is 60x at N = 400 and 18x at N = 800.
- "A uniform grid with 1% error would need 10^4 times the updates" holds for HLLC. The author's own exact-flux runs give -0.6, -1.0, -1.1, -0.8% at
  N = 3200 to 25,600 (`results/e01_M6_plm_exact.txt`). So roughly 1% costs a few times the work, and staying below 1% about 100 times, not 10^4.

## Claim 2 in detail

error x K on uniform meshes with K > 1 (`review_law.py`, *here*):

| Scheme | M = 3, K = 2.7 to 22 | M = 4, K = 1.8 to 7.1 |
|---|---|---|
| PLM + HLLC | 0.0233, 0.0234, 0.0231, 0.0227 | 0.0189, 0.0187, 0.0184 |
| PLM + HLL | 0.0277, 0.0277, 0.0274, 0.0273 | 0.0231, 0.0234, 0.0230 |
| PLM + exact flux | 0.0012, 0.0009, 0.0005, 0.0002 | -0.0010, -0.0012, -0.0017 |
| First order + exact flux | 0.042, 0.067, 0.091, 0.117 | 0.058, 0.086, 0.116 |
| Independent scheme | 0.037, 0.038, 0.039 | 0.034 |

- At N = 1600 and M = 6, K is 0.01 and the law does not apply (it would give over 100%). It says nothing about the headline case.
- For M = 6 only one point has K > 1. error x K is still rising there: 0.0109, 0.0122, 0.0125.
- The conjecture "A is not zero for every scheme" has no support from the exact-flux rows.

## Theorems

- **Theorem 1**: correct. It also needs that no absolute constant (floor, time) enters the scheme, and that the start-up reduction of the time step
  depends on the step number only. Both hold.
- **Theorem 2**: correct. It assumes the left wave is a rarefaction, which is not stated.
- **Theorem 3**: correct, and its limits are stated honestly. The hypothesis "no wave crosses more than one cell per step" is violated in the runs used
  to illustrate it. The notes say so and check entropy growth numerically instead.

## What it must be told, and what breaks it

| Test (`review_sens.py`, `review_moving.py`, `review_breakout.py`) | Result |
|---|---|
| Uses the exact solution? | No. Only the jump position, the local sound speed, n0, L, and a window sized from the largest possible shock speed |
| Stated position off by up to half a base cell, fine initial data | Fine at N = 1600: at most 0.6% |
| Only base-cell averages, jump 0.2% of a cell off a face | Shock 34% too far, and it stays there up to N = 12,800. That is the true answer for those data, so sub-cell initial data are **required** |
| Jump smeared over 0.02 to 64 cells of N = 1600 | Works: 0.2% or better at N = 1600. Uniform: up to 14%. The true front itself moves up to 45% further than for a sharp jump |
| Two jumps, one refined | The other shock keeps its error (-11, +6, +7% at N = 400, 1600, 6400). `run` accepts one jump |
| Thin gas on the other side | Works, 0.15% or better |
| Gas moving towards the thin side, v = +5 | 1.06, 0.28, 0.22%: the window does not follow the flow |
| Gas moving away, v = -0.9 or faster | **Fails, silently.** With the default HLLC the pressure turns negative, `advance` stops, and `run` returns an unfinished or NaN state without an error |
| Breakout, untried M = 5 and 7, the author's wide zone | Works: 0.50 to 0.02% and 0.84 to 0.02% for N = 400 to 3200 |
| Breakout, M = 6, N = 6400 (not run by the author) | -0.064%, up from -0.01% at 3200 |

The silent failure contradicts "wave-speed estimates: no effect". The exact flux, HLL, and HLLC with exact speeds all survive the same runs. The likely
cause (inferred) is the shock-speed estimate of 775, which the time step ignores: failure begins where HLLC's contact speed of 0.85 changes sign.

## Reference solutions

- Independent runs, refined to N = 3200 with n0 = 32, extrapolate to 0.74542 (gradient) and 0.71767 (moving gas). The author's values are 0.74543 and
  0.71773 (`review_reference.py`). The M = 6 plane references are good to about 0.05%.
- The Lagrangian levels do not converge cleanly (successive changes shrink by 4.2 then 1.5 for the gradient), so the stated 0.1% uncertainty is right.
- On the Riemann problem the notes quote the reference's **contact** error (0.27, 0.07, 0.02%). The quantity used is the **shock**: 0.58, 0.21, 0.08%.
- I did not check the cylinder and sphere references, nor any M = 4 non-Riemann reference.

## Gate 6, line by line

| Requirement | Finding |
|---|---|
| Error <= 1% and density error <= 10% at N = 1600 | Met on a base mesh of 1600: 0.015% and 5.2%. The Riemann start gives 0.03% and 5.5% with 1600 cells throughout |
| Errors fall on every refinement, 400 to 6400 | **Not met** by the headline run: 0.0022% at 3200, 0.0041% at 6400. The notes print both as "<0.01" and state that the tables decrease. Only 6 of 23 settings tried fall every time. All these rises are far below one cell and harmless, but the rule is explicit. The author's four M = 6 non-Riemann rows do fall |
| Conservative to round-off | Met (plane) |
| 5x better than PLM on a non-Riemann expansion | Met from N = 800 (13x and 34x for the gradient at 800 and 1600). At N = 400 it is 3.8x, and for the moving gas the uniform run is better by luck (+0.01%) |
| Reproduce nonlinear GRP, the Gryn hybrid, dual energy, Shkoller's correction first | Not done |

## Smaller points

- `e05_split.py` is cited but does not exist; the file is `e05_budget.py`. Its output has three parts, not two: heated thin gas is 25.6 of 91.4 cells at
  M = 5 and is left out of the text.
- Not checked: the entropy and swap experiments (`e03`, `e06`), run times on a quiet machine, single precision.

## What would settle it

1. Fix the width test, make `run` raise on negative pressure, take the time step from the Riemann solver's speeds, and rerun every table.
2. Put the Riemann start in every table, including cylinder, sphere and breakout.
3. Report the spread over n0, L and CFL instead of the best setting, with work beside every error.
4. Limit claim 2 to PLM with HLLC or HLL.
