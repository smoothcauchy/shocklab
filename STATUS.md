# Status

**Current stage:** Gate 1 passed, with limits. **Gate 0 failed four times** on timing repeatability. The last run was disturbed by other programs, and nothing checks for that yet.

| Gate | State |
|---|---|
| 0 Environment | **failed four times** on timing. The compiler problem is solved. The last run, GPU only, missed 7 of 12 cases while other programs loaded the PC to 30-84%. Everything else passes (`docs/gates/stage-0.md`) |
| 1 Reproduce 2004 | **passed, with limits** at commit 0a993ba (`docs/gates/stage-1.md`). A bug in HLLC was fixed since. Every criterion was measured again and holds, but the gate procedure was not repeated |
| 2 1D atlas | 18 schemes built and tested independently. Error sweep complete: 45,144 runs (`results/atlas/tables_errors_only.md`). Timings follow Gate 0, so no scheme is called faster yet |
| 3 Adiabats | research ahead of schedule: `research/interval`, second version reviewed. Partial result with a known serious flaw |
| 4 Two dimensions, 5 Tuning | not started |
| 6 Expansions | studied and reviewed; its gate is not met (`research/expansion/REVIEW.md`) |

## Next steps

1. Correct the idle check (below), then repeat the Gate 0 timing evaluation, then the atlas timing sessions.
2. Decide whether a third version of the adiabat scheme is worth building (`research/interval/NOTES.md`, section 7).
3. Expansion study: add the exact-solution start to every comparison. (The tables hit by the cell-width bug are fixed and rerun.)
4. Stage 2.

## Waiting on the user

- **Licence.** The repository is public, and without one nobody else may legally reuse the code.
- **Idle check.** It counts work that Windows does for the benchmark as other programs, so no session can pass. Proposed: add up the load of the other programs themselves. The 5% limit stays.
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
- 2026-12-24: compiler pinned for all timings and ties back to 10%, approved by the user.
- 2026-12-24: third Gate 0 evaluation failed on 3 CPU cases. All GPU cases pass.
- 2026-12-24: Gate 0 timing criterion limited to the GPU, approved by the user.
- 2026-12-24: fourth Gate 0 evaluation, GPU only, failed on a busy PC.
- 2026-12-24: idle check for timings approved by the user and built.
- 2026-12-25: fifth Gate 0 evaluation gave no result. All 13 sessions were void because the idle check counted the benchmark's own overhead.
