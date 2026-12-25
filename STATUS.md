# Status

**Current stage:** 1 passed, with limits. Gate 0 is still open on one timing criterion.

| Gate | State |
|---|---|
| 0 Environment | **open.** Everything passes except that one CPU timing case may not repeat to 10%. A stricter rule was fixed in advance (`docs/gates/stage-0-timing-rule.md`); its runs are pending |
| 1 Reproduce 2004 | **passed, with limits** (`docs/gates/stage-1.md`) |
| 2 1D atlas | not started |
| 3 Adiabats | research ahead of schedule: `research/interval`, second version, under review |
| 4 Two dimensions, 5 Tuning | not started |
| 6 Expansions | studied and reviewed; its gate is not met (`research/expansion/REVIEW.md`) |

## Next steps

1. Six timing sessions on an idle machine, then decide Gate 0.
2. Act on the second review of the adiabat scheme.
3. Rerun the expansion tables affected by the cell-width bug, and add the exact-solution start to every comparison.
4. Stage 2.

## Waiting on the user

- **Licence.** The repository is public, and without one nobody else may legally reuse the code.
- **Three protocol clarifications.** (a) `E_GR` compares with cell-averaged references where no exact solution exists, as GR04 did. (b) Log the harness change to 1 s samples. (c) Record the thread count with
  CPU timings, and base headline runtimes on the GPU, because JAX's CPU cost jumps with array size.
- Protocol gaps: distribution of the random Riemann problems, end time of the boosted pulse, exact ghost cells for the collapse.

## Log

- 2026-12-24: planning finished. Literature review, code review, eight numerical probes, protocol, plan and agents.
- 2026-12-24: read Zhao et al. 2019 in full. The gap holds, more narrowly stated. Added MPWENO5 and a ninth probe.
- 2026-12-24: both protocol additions approved, tested against the paper's figures, and added.
- 2026-12-24: Stage 0-1 code and tests, novelty check, adversarial review of the adiabat closure, expansion study. Stopped at the usage limit.
- 2026-12-25: second implementation, reviews of the expansion study and of both gates. Gate 1 passed with limits.
