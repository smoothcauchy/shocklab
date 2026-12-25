# shocklab: project plan

**Goal.** A small JAX laboratory for compressible-flow schemes that answers one question honestly: *which method reaches a
given error first on problems with shocks?* It then uses that machinery to attack two open problems from Bill Rider's blog.

**What would count as success**
1. A reproducible atlas of error against runtime on shocked problems. We found none in the codes reviewed, and the closest
   paper (Zhao et al. 2019) maps cost only for smooth waves.
2. A conservative scheme that keeps cold adiabatic flow adiabatic.
3. Stretch: a conservative scheme that handles million-to-one expansions at practical resolution.

The evidence behind this plan is in [docs/EVIDENCE.md](docs/EVIDENCE.md). Measurement rules are in
[docs/PROTOCOL.md](docs/PROTOCOL.md). Prior work is in [docs/LITERATURE.md](docs/LITERATURE.md) and
[docs/CODE_REVIEW.md](docs/CODE_REVIEW.md).

## Decisions already made

| Decision | Why |
|---|---|
| The atlas is the core. Gradient tuning moves from the headline to Stage 5 | Learned limiters are crowded, and brute force covers small searches in seconds |
| The adiabat problem comes first among the research stages | It has an identified mechanism and a one-term correction that removes about 94% of the error |
| "WENO wins in 2D" is a question, not a prediction | The answer flips with 20-30% differences between implementations |
| Own core, not a fork | No reviewed code can sweep scheme parameters without recompiling |
| No code copied from GPL projects | Keeps our licence choice open |
| Nothing is called differentiable, faster or new until a gate says so | See McGreivy & Hakim 2024 |

## Stages

Stages 0 to 2 run in order. Stages 3 to 6 depend only on Stage 2, so any of them can be dropped or reordered.

`0 setup -> 1 reproduce -> 2 atlas -> { 3 adiabats | 4 two dimensions | 5 tuning | 6 expansions } -> 7 release`

### Stage 0: environment and exact solutions (small)

- Create a Python 3.12 environment inside WSL with `uv`, JAX 0.12 and CUDA 12. Confirm the GPU works.
- Build the package skeleton, the exact Riemann solver with cell averages, the error metrics and the timing harness.

**Gate 0**
- JAX sees the GPU and runs in both precisions. The float32 to float64 speed ratio is recorded.
- Star states match `PROTOCOL.md` to 5 digits, and agree with ExactPack on Sod, Lax and LeBlanc.
- Exact cell averages conserve mass, momentum and energy to 1e-14.
- GPU timing repeats stay within max/min 1.20, and three sessions agree within 10%. CPU timings are reported with their spread and not gated. *(Changed three times with the user's approval, each time
  after a failed evaluation: the full history is in `docs/gates/stage-0.md`. The original asked for a second session within 10%, on both devices.)*

### Stage 1: reproduce 2004 (medium)

- PLM and WENO5 (stencil-local Lax-Friedrichs, with a positivity limiter), HLLC, and both time integrators.
- Sod, Shu-Osher, blast wave, and the smooth-wave order tests.

**Gate 1**
- Sod errors within 10% of GR04 for both schemes at N = 100, 200, 400. *(Probe: within about 6%.)*
- Shu-Osher errors within 10% at N = 200, 400, 800. Report N = 1600 and 3200 without gating them.
- Observed order at least 1.9 (PLM) and 4.8 (WENO5) on the entropy wave. Conservation drift at most 1e-12.
- The "peak" problem is reported but not gated.

### Stage 2: the 1D atlas (large)

- Reconstructions: PLM family, PPM (1984 and 2008 limiters), MP5, WENO5-JS, WENO5-Z, MPWENO5, TENO5, and finite-volume
  WENO5 without quadrature.
- Riemann solvers: Lax-Friedrichs, HLL, HLLC, exact. Integrators: single-step tracing, RK2, SSPRK3.
- Both precisions, CPU and GPU. Then IGR as the limiter-free rival.
- The dispersion check and the wave-crossing-a-jump test for every reconstruction. Both are cheap and explain *why* a
  scheme does well or badly.

**Questions to answer**
- How does the WENO5/PLM cost ratio vary with precision, grid size and device? *(Probe, CPU: 2.0 to 5.4.)*
- Which scheme reaches a given error first, for each class of problem?
- What does high order buy, and does the gain saturate, as Rider argues?

**Gate 2**
- One command regenerates every table. Every failure is listed.
- Every headline holds under both error metrics and in a second timing session.
- The `skeptic` agent has tried to break each headline, and its objections are answered in writing.

**If the atlas shows no clear differences:** publish that. It would itself challenge current practice.

### Stage 3: adiabats without losing conservation (large, best research lead)

- First, check whether the correction is already standard in fourth-order finite volume (McCorquodale & Colella 2011).
- Derive the sub-cell correction properly, including the energy flux and the limiter's effect on it.
- Test on the collapse, the boosted pulse, and flows that contain both shocks and adiabats (Noh, Sedov).
- Compare with a dual-energy scheme.

**Gate 3**
- Collapse at p0 = 1e-6, N = 200: entropy excess at least 100x below the standard scheme, so at most 0.28.
  *(Standard 27.9; one-term correction 1.64.)*
- Total energy conserved to round-off, with no problem-specific switch.
- No loss above 2% on any Stage 1 problem.

**Stop if** the correction cannot coexist with shocks without a hand-tuned switch. Write up why.

### Stage 4: two dimensions (large)

- Unsplit 2D versions of the best three schemes. Isentropic vortex, 2D Riemann problems, Kelvin-Helmholtz.
- Answer the crossover question: does WENO5 overtake second-order Godunov on structured flow in 2D?

**Gate 4**
- 1D problems run along x and along y agree to round-off. Vortex order at least 1.9.
- The crossover answer is stated with its uncertainty. Call it a flip only if the advantage is at least 1.2x under both
  metrics and both reference solutions.
- Results agree with pyro2 on one shared problem.

**Optional extension:** ensembles of Kelvin-Helmholtz runs with initial roughness tied to cell size.

### Stage 5: tuning (medium)

- Tune 2 to 16 parameters with a grid, CMA-ES and gradients, at equal simulation budget and over 5 seeds.
- Train and test on the split in `PROTOCOL.md`.

**Gate 5**
- Geometric-mean time-to-error on held-out problems at least 10% below the **best hand-made** scheme.
- No held-out problem more than 5% worse. Both smooth guards pass. *(The Lax-tuned probe fails both.)*
- State plainly whether gradients beat brute force.

**Stop after** two failed design rounds, and publish the negative result.

### Stage 6: extreme expansions (open-ended)

- Reproduce the baselines first: nonlinear GRP, the Gryn hybrid, dual energy, and Shkoller's correction.
- Then try our own ideas, starting from what Stage 3 taught us. Slopes in log variables are already ruled out.

**Gate 6**
- At 10^6:1, shock-position error at most 1% and relative density error at most 10% at N = 1600.
  *(PLM: 13% and 152%.)*
- Errors fall on every refinement from N = 400 to 6400. One good grid does not count.
- Conservative to round-off.
- At least 5x better than PLM on an expansion that is **not** a pure Riemann problem.

**Stop if** the four baselines and three of our own ideas all fail to beat PLM by 3x at equal runtime.

### Stage 7: release (small)

- Choose a licence, tidy the documentation, publish the atlas and a short write-up.

## Architecture

```
src/shocklab/
  exact/      exact solutions and cell averages (NumPy, float64, never imports the solver)
  euler.py    states, fluxes, equation of state
  recon/      plm, ppm, mp5, weno, teno
  riemann/    lax-friedrichs, hll, hllc, exact
  march.py    time integration, boundary conditions, step control
  schemes.py  named schemes: a static algorithm choice plus a traced parameter array
  metrics.py  errors defined in PROTOCOL.md
  bench.py    timing harness, appends to results/*.jsonl
  tune.py     grid, CMA-ES, gradients (Stage 5)
tests/  probes/  results/  docs/
```

Forward runs use `lax.while_loop`. Reverse-mode runs use `lax.scan` with a fixed step count and checkpointing.

## Hardware limits

- RTX 4070 (12 GB, about 1.7 GB used by the desktop), Ryzen 5 5600X, 16 GB RAM, of which WSL gets about 8 GB.
- Every 1D problem up to N = 6400 ran in seconds on the CPU.
- GPU, first measurements: on memory-bound arithmetic float64 runs at about half the speed of float32 (110 against 225 GFLOP/s). On
  compute-bound arithmetic float64 reaches 165 GFLOP/s, and float32 varied between 800 and 7,500 across four runs, so no ratio is quoted.
  Solver speed is still to be measured.
- Cold adiabatic flow needs float64, which this GPU runs slowly. Expect Stage 3 to live mostly on the CPU in 1D.

## Main risks

| Risk | Guard |
|---|---|
| Results depend on implementation quality more than on the method | Two independent implementations of any scheme in a headline; publish the code |
| Timing noise is mistaken for a result | 10% tie rule, three sessions, compiler pinned |
| Overfitting to well-known shock tubes | Fixed training/held-out split, smooth guard |
| The sub-cell idea is already known | Novelty check opens Stage 3 |
| Too broad | One research stage at a time, each with a stop rule |
| Agents mark their own work | Separate implementer, verifier and skeptic; gates run by script |

## Open question

After Stage 2, do adiabats come before 2D? The plan assumes so.
