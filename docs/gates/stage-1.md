# Gate 1: reproduce 2004. PASSED, with limits

Commit 0a993ba, 2026-12-24, clean checkout. Raw output: `results/gate1.txt`, `results/gate_clean_checkout.txt`. Script: `verification/gate1.py`.

**What this gate shows:** our PLM and WENO5 match Greenough & Rider (2004) *for variants selected to match it*. It is a calibration, not a blind reproduction.

| Criterion (PLAN.md) | Measured | Verdict |
|---|---|---|
| Sod errors within 10% of GR04, both schemes, N = 100, 200, 400 | PLM +6.1, +5.0, -1.2%. WENO5 +5.2, +5.1, +4.3% | pass |
| Shu-Osher errors within 10% at N = 200, 400, 800 | PLM -1.9, +0.3, -0.8%. WENO5 +7.4, +3.3, +2.1%. Same under both references to 0.2 points | pass |
| Observed order at least 1.9 (PLM) and 4.8 (WENO5) on the entropy wave | lowest 2.11 and 5.01 | pass |
| Conservation drift at most 1e-12 | 6.6e-16, including closed boxes at every grid | pass |
| Report N = 1600 and 3200 without gating | PLM **-19.7, -25.3%**. WENO5 +5.7, **+12.0%** | reported |
| "Peak" problem reported, not gated | runs at every N; errors do not match GR04 under either reading of its grid labels | reported |

Tests: 377 passed on the GPU and 377 on the CPU, JAX 0.12.2.

## Limits that must travel with this result

1. **The variants were chosen against these same published numbers.** GR04 does not state the WENO5 splitting speed. Only stencil-local splitting, started from cell averages, is within 10% on all gated
   grids. For PLM, an equally reasonable tracing choice (cell-mean reference state with HLLC) misses Sod by 21, 17 and 11%. GR04 used a different approximate Riemann solver, so this is not exactly their PLMDE.
2. **The ungated grids are the ones that miss**, and that was known from the planning probe when the gate was written.
3. **WENO5 starts from cell averages here.** From point values Shu-Osher at N = 200 is +10.9%, which would fail. The order test uses point values.
4. **WENO5 shows order 5 only with dt ~ dx^(5/3).** At its normal CFL number the orders are 4.5, 3.9 and 3.3.

## Skeptic: "stands with limits"

It rebuilt both solvers, the exact solution and the metric from scratch and got the same digits. It planted 12 faults, and the tests caught all of them.

| Objection | Resolution |
|---|---|
| Variants selected on the published numbers | Accepted. Limits 1 and 3 |
| Gated grids chosen after the misses were known | Accepted. Limit 2 |
| Drift was quoted only at N = 400. With open ends WENO5 shows 3e-12 (Sod, N = 100) and 1.4e-8 (Shu-Osher, N = 200) | Those figures assume constant boundary fluxes, while faint numerical tails reach the ends. Closed boxes need no such assumption and give at most 3.3e-16 at every grid. The skeptic's own code, with measured fluxes, agrees |
| Order needs a shrinking time step | Accepted. Limit 4 |
| The second implementation shares our reading of the paper | Accepted. It shows correct coding, not a correct reading |
| No full test run on record | Added, from a clean checkout |
