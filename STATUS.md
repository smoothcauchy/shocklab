# Status

**Current stage:** Gate 1 passed, with limits. **Gate 0 failed twice** on timing repeatability; the cause is now known.

| Gate | State |
|---|---|
| 0 Environment | **failed twice** on timing (3 of 24 cases, then 2 of 24). Cause found: the compiler picks a different GPU program in each process. Everything else passes (`docs/gates/stage-0.md`) |
| 1 Reproduce 2004 | **passed, with limits** at commit 0a993ba (`docs/gates/stage-1.md`). A bug in HLLC was fixed since. Every criterion was measured again and holds, but the gate procedure was not repeated |
| 2 1D atlas | 18 schemes built and tested independently. Error sweep complete: 45,144 runs (`results/atlas/tables_errors_only.md`). Timings wait for the decision below, so no scheme is called faster yet |
| 3 Adiabats | research ahead of schedule: `research/interval`, second version reviewed. Partial result with a known serious flaw |
| 4 Two dimensions, 5 Tuning | not started |
| 6 Expansions | studied and reviewed; its gate is not met (`research/expansion/REVIEW.md`) |

## Next steps

1. Settle how runtimes are reported (below), then re-evaluate Gate 0.
2. Decide whether a third version of the adiabat scheme is worth building (`research/interval/NOTES.md`, section 7).
3. Expansion study: add the exact-solution start to every comparison. (The tables hit by the cell-width bug are fixed and rerun.)
4. Stage 2.

## Waiting on the user

- **Pin the compiler for timings.** Proposed: `--xla_gpu_autotune_level=0` for every timing, ties back to 10%, and a third Gate 0 evaluation under that rule. See `docs/gates/stage-0.md`.
- **Stage 5 gate.** It asks for a 10% improvement, which a 15% tie band would call a tie. This settles itself if ties go back to 10%.
- **Licence.** The repository is public, and without one nobody else may legally reuse the code.
- Protocol gaps: distribution of the random Riemann problems, end time of the boosted pulse, exact ghost cells for the collapse.

## Log

- 2026-12-24: planning finished. Literature review, code review, eight numerical probes, protocol, plan and agents.
- 2026-12-24: read Zhao et al. 2019 in full. The gap holds, more narrowly stated. Added MPWENO5 and a ninth probe.
- 2026-12-24: both protocol additions approved, tested against the paper's figures, and added.
- 2026-12-24: Stage 0-1 code and tests, novelty check, adversarial review of the adiabat closure, expansion study. Stopped at the usage limit.
- 2026-12-24: second implementation, reviews of the expansion study and of both gates. Gate 1 passed with limits.
- 2026-12-24: three protocol clarifications approved and added.
- 2026-12-24: Gate 0 failed on timing repeatability, under a rule fixed before the data.
- 2026-12-24: three-session rule and 15% ties approved. Gate 0 failed again. Cause traced to the compiler's kernel race.
- 2026-12-24: independent tests of the Stage 2 schemes found wrong HLLC wave speeds for colliding streams. Fixed.
- 2026-12-24: atlas error sweep complete. Expansion tables rerun after the cell-width fix; conclusions unchanged.
