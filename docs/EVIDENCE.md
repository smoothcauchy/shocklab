# Planning evidence

Numerical probes run on 2026-12-24 to test the assumptions the plan rests on. Items 11 and 12 were added after reading Zhao
et al. (2019).
Code is in `probes/`, raw output in `probes/results/`. Everything ran on the CPU (Ryzen 5 5600X) with JAX 0.4.38
under Windows. **Nothing here has been measured on the GPU.**

- **PLM**: second-order Godunov in the style of Colella (1985), with fourth-order limited slopes, characteristic
  tracing and HLLC, at CFL 0.9. This is the method Greenough & Rider (2004, "GR04") call PLMDE.
- **WENO5**: fifth-order finite-difference WENO-JS, characteristic Lax-Friedrichs (LF) splitting, SSPRK3, CFL 0.6.

## What was learned

| # | Question | Result | Effect on the plan |
|---|---|---|---|
| 1 | Do the GR04 Sod errors reproduce? | Yes, all six within about 6% | Stage 1 gate is realistic |
| 2 | Does the error metric matter? | Yes. WENO5/PLM error ratio is 1.8-1.9 in theirs, 2.2-2.5 in cell-average L1 | Metrics are frozen in `PROTOCOL.md` |
| 3 | Which WENO5 did GR04 use? | Stencil-local LF fits; global LF is 2.3x off on Shu-Osher at N=200 | Variant is specified for Stage 1 |
| 4 | Is WENO5 still about 6x the cost? | It ranges from 2.0x to 5.4x with precision and grid size | Cost must be mapped, never assumed |
| 5 | Which method wins on structured flow? | Undecided: the sign depends on 20-30% differences between implementations | Stage 4 asks this; it does not presume it |
| 6 | Are extreme expansions really broken? | Yes at 10^6:1. LeBlanc is not the hard case | Stage 6 targets 10^6:1 |
| 7 | Is single precision enough? | For expansions, yes. For cold adiabatic flow, no | GPU is usable for Stage 6, less so for Stage 3 |
| 8 | What causes adiabat errors? | Mostly unresolved kinetic energy inside each cell, not round-off | Stage 3 has a concrete mechanism |
| 9 | Are gradients needed for tuning? | They are correct, but brute force is nearly free with 2 parameters | Gradients must beat brute force (Stage 5) |
| 10 | Is tuning on shocks alone safe? | No, it destroys convergence on smooth flow | Smooth-flow guard is mandatory |
| 11 | Can a cheap check catch over-sharpened limiters? | Yes. It flags the bad one, passes the others, and needs no simulation | Added to the protocol as a second smooth guard |
| 12 | Do the two checks from Zhao et al. work as worded? | Yes, once flux splitting is specified. Our numbers match theirs | Both are in the protocol |

## Details

**1-2. Sod (`p01`).** Relative pointwise L1 on density, as in GR04:

| N | PLM ours / published | WENO5 ours / published | WENO5/PLM ours (published) | same ratio, cell-average L1 |
|---|---|---|---|---|
| 100 | 8.72e-3 / 8.22e-3 | 1.66e-2 / 1.58e-2 | 1.91 (1.92) | 2.51 |
| 200 | 4.70e-3 / 4.48e-3 | 8.66e-3 / 8.24e-3 | 1.84 (1.84) | 2.24 |
| 400 | 2.59e-3 / 2.62e-3 | 4.66e-3 / 4.47e-3 | 1.80 (1.71) | 2.30 |

GR04 compare against *point values* of the exact solution at cell centres, not cell averages.

**3 and 5. Shu-Osher (`p06`, `p08`).** With stencil-local LF, WENO5 is within 7% of GR04 up to N=1600 and 14% high at
N=3200. PLM is within 2% up to N=800, then 19% and 25% *better* than published at N=1600 and 3200. The PLM/WENO5 error
ratio on fine grids is therefore 1.33 and 1.18 here, against 1.75 and 1.78 published. That decides the outcome: at a
cost ratio of 2.5, the published error ratio makes WENO5 faster to a given error in 2D (factor 1.23), while ours makes
it slower (0.71). Caveat: the reference is a 25,600-cell PLM solution, which may favour PLM.

**4. Cost (`p02`).** WENO5 cost relative to PLM per unit of simulated time (GR04 measured 4.1-6.4 on Sod in 2004):

| | N=256 | N=4096 | N=65536 |
|---|---|---|---|
| float32 | 2.9 | 2.1 | 2.6 |
| float64 | 2.0 | 4.1 | 5.4 |

Neither implementation is optimised. Repeats varied by up to 17%.

**6. Expansions (`p03`).** Density and pressure both drop by 10^M. Shock-position error, relative to distance travelled:

| Case | N=400 | N=1600 | N=6400 | N=25600 | N=51200 |
|---|---|---|---|---|---|
| 10^4:1 | 4.7% | 3.4% | 1.1% | | |
| 10^6:1 | **0.7%** | 13% | 11% | 5.5% | 3.4% |

The 0.7% is an accident: the density error there is still 46%, and the position error grows on refinement. **Never judge
this problem from one grid.** LeBlanc converges at first order (2.2% at N=450, 0.27% at N=3600). Taking slopes in
log-density and log-pressure makes 10^6:1 worse, not better.

**7. Precision (`p03`, `p04`).** In the expansions float32 and float64 agree to about 0.2% or better. For a smooth
isentropic pulse carried at Mach M, float32 entropy errors are 1e-6, 3e-5, 3e-3 and 0.29 at M = 1, 10, 100, 1000;
float64 stays near 2e-7.

**8. Adiabats (`p04`).** Uniform shockless collapse, 10x compression, exactly isentropic. A cell average of total energy
includes rho*var(u)/2. Subtracting only rho*ubar^2/2 leaves the rest behind as false heat. Computed entropy relative to
exact (1 is perfect), float64:

| Initial pressure | N | Standard | With sub-cell correction |
|---|---|---|---|
| 1e-4 | 200 | 1.279 | 1.017 |
| 1e-6 | 200 | 28.9 | 2.64 |
| 1e-6 | 800 | 2.74 | 1.10 |

- The excess is a constant 1.86-1.89 times the estimate rho*(du)^2/24 across four orders of magnitude.
- The correction removes 93-94% of it. It is one term, untested with shocks. *Found
  later:* the term is known, from WHAM (Tchekhovskoy et al. 2007). See `NOVELTY_ADIABATS.md`.
- It is not a start-up artifact: starting from point values changes the excess by about 20%.
- In float32 at pressure 1e-6 and N=800 the corrected scheme is 29% low, so round-off then dominates.

**9-10. Tuning (`p05`).** Two PLM parameters, N=200, four Riemann problems.
- Brute force cut error by 12-38% against default PLM, using 1,156 runs in 5 to 11 s. Three of the four optima sat on the
  edge of the search range.
- Tuning on Sod and testing on Lax gives an error 25% above Lax's own optimum.
- Forward-mode derivatives match central differences to all printed digits, and the landscape is smooth.
- On a smooth wave the Lax-tuned scheme looks harmless at 32-64 cells but is 17.5x worse at 256, where its error *rises*
  on refinement. The Sod-tuned scheme degrades later: its order falls to 1.89 at 256 cells and 1.49 at 512.

**11. Dispersion check (`p09`).** Following Zhao et al. (2019), apply a scheme to one sine wave and read off its numerical
diffusion, Im(Phi). A positive value means the wave is amplified.
- Superbee peaks at +0.0042 near phi = 0.44, in line with Fig. 2(d) of the paper.
- The default and Sod-tuned limiters are never positive. The Lax-tuned one is, for phi below about 0.32, and it is the
  one whose error rises on refinement.
- Linear theory for this family gives Im(Phi) = -phi^4 (3 - 2 k4) / 24, and the probe matches it at low wavenumber. **Any k4
  above 1.5 amplifies waves.** Three of the four tuned optima above had k4 = 1.6.

**12. Testing the checks before freezing them (`p10`).**
- *Dispersion guard.* Over the full range it passes first-order upwind, minmod, default PLM, Sod-tuned PLM and WENO5, and
  fails superbee and Lax-tuned PLM. The round-off floor is 2e-17, far below the 1e-12 threshold.
- **Both smooth guards are needed.** Sod-tuned PLM passes the dispersion guard but fails the convergence guard. Default PLM
  passes both, with order 2.1 or above up to N = 512.
- *Waves crossing a jump*, at downstream reduced wavenumber 0.5. The paper's values are read off its Fig. 6:

| Scheme | Amplitude error | Phase error | Total error | Total in the paper |
|---|---|---|---|---|
| First-order upwind | -0.39 | 0.12 | 0.40 | 0.40 |
| Minmod | -0.16 | 0.18 | 0.23 | 0.23 |
| Superbee | +0.15 | 0.34 | 0.39 | 0.39 |
| WENO5 | +0.04 | 0.15 | 0.16 | 0.16 |
| Default PLM | +0.09 | 0.36 | 0.38 | not tested |

- Default PLM passes waves through the jump with more than twice WENO5's error at the same resolution. That is a hint, not a
  result, for the Stage 4 question: it says nothing about cost.
- With pure upwinding WENO5's error drops from 0.16 to 0.02, so the test must fix the flux splitting.

**The "peak" test (`p07`) is not usable as a gate.** Our PLM errors match GR04 under neither reading of their grid
labels, and WENO5 without a positivity fix fails within two steps.

**Inconsistencies in GR04.** The text says the peak test used 200/400/800 cells, but its error tables say 100/200/400.
The PLMDE and WENO columns of Table X appear swapped: our PLM takes 121/213/396 steps, matching the 121/212/395 printed
under WENO.

## Second implementation (Gate 1)

`verification/second_implementation.py` was written without reading the package solver. WENO5 agrees with the package to round-off. PLM on Sod
differs by 7-11%, fully explained by two choices the 2004 paper leaves open: the Riemann solver, and the reference state of the characteristic
tracing. The four combinations span 7.67e-3 to 9.98e-3 at N = 100, and the published value lies inside that range at every N.
**So the WENO5/PLM error ratio on Sod is 1.8 to 2.1 depending on details nobody states.** Quote it with that spread. Not a fully blind test: the
published numbers were known to its author, and both codes share the same reading of the WENO5 variant.

## CPU timings depend on the compiler (found at Gate 0)

With JAX 0.12, cost per cell and step jumps with array size, for two different reasons.
- **PLM** (float32): 37 ns at N = 3000, 179 at 4096. It is a threshold at which the compiled program changes, and it happens on one core too.
- **WENO5** (float32): 662 ns at N = 1024, 288 at 2048. This is threading: the compiler starts splitting work across cores there. On one core there is no drop.

These are effects of up to 5x, larger than most differences between schemes. **CPU runtime ratios from JAX must not be read as properties of the schemes**, and the thread count
must be recorded with them. Denormal numbers are ruled out: gas at rest and moving gas cost the same. GPU timings show no such jumps between N = 256 and 16384. *(An earlier version of this section said that
one core gives the same numbers for both schemes. The Gate 0 skeptic showed that this is wrong for WENO5.)*

## GPU timings depend on which program the compiler happened to pick (found at Gate 0)

XLA races candidate kernels on the live GPU while compiling. Identical code gave a different program in almost every process, and for float32 WENO5 those programs differed in speed by up to 2x (52 to 103 us per
step). Inside one process the timing repeats to 1%, so **repeats within a session cannot reveal it**. With `XLA_FLAGS=--xla_gpu_autotune_level=0` the program is the same every time and about as fast as the best.
GPU timings taken without that flag, ours or anyone's, need several separate processes before they mean much. Details: `docs/gates/stage-0.md`.

## Two solver properties found by independent tests (Stage 2)

- **Our HLLC and HLL were wrong for strong head-on collisions.** Their wave speeds came from a linearised star pressure. For (rho, u, p) = (1, 1, 0.2) against (1, -1, 0.2) that gives +0.05 for the left wave and -0.05 for
  the right one, while the true shocks move at -0.4 and +0.4. HLLC then returned a mass flux of 1 where symmetry requires 0. No earlier test had two streams meeting faster than Mach 1.8 each. The speeds now follow Batten
  et al. 1997 and cannot cross. The Gate 1 criteria were measured again and still hold. The planning probes and `research/expansion/solver.py` keep the old formula. Expansions have no colliding streams.
- **The 2008 PPM limiter is sensitive to round-off next to shocks.** In a Mach 1.9 collision at N = 100, changing the input in its last digit changes the density of a cell by up to 0.12, against about 1e-14 for nine other
  schemes. The cause is a jump in the limiter itself, on a plateau of two equal cells between two jumps, which a symmetric collision always has at its centre: cells (2, 1, 1, 2, 2) give the edge value 1, and 4/3 if the
  second cell is lowered by one unit in the last place. It comes from the "or" in the extremum test, which later papers give as a correction of Eq. (20); we have not seen the original text. McCorquodale & Colella 2011
  report round-off sensitivity as well. Results for `ppm08` and `ppm08_rk3` near shocks carry that uncertainty.

## Mistakes caught while probing

- The first expansion probe stopped too late. The numerical shock reached the boundary, silently capping the error at +11%.
- A first reading put the WENO5 cost ratio at "2-3x". That was for the global-LF variant, which does not match GR04.
- The plan's early claim that extreme expansions need double precision was wrong.
