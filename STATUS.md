# Status

**Current stage:** Gate 1 passed, with limits. **Gate 0 failed** on timing repeatability.

| Gate | State |
|---|---|
| 0 Environment | **failed**: 3 of 24 timing cases miss a rule fixed in advance. Everything else passes (`docs/gates/stage-0.md`) |
| 1 Reproduce 2004 | **passed, with limits** (`docs/gates/stage-1.md`) |
| 2 1D atlas | not started |
| 3 Adiabats | research ahead of schedule: `research/interval`, second version reviewed. Partial result with a known serious flaw |
| 4 Two dimensions, 5 Tuning | not started |
| 6 Expansions | studied and reviewed; its gate is not met (`research/expansion/REVIEW.md`) |

## Next steps

1. Settle how runtimes are reported (below), then re-evaluate Gate 0.
2. Decide whether a third version of the adiabat scheme is worth building (`research/interval/NOTES.md`, section 7).
3. Rerun the expansion tables affected by the cell-width bug, and add the exact-solution start to every comparison.
4. Stage 2.

## Waiting on the user

- **Timing rule.** Proposed: report the median of three sessions with their spread as uncertainty, and treat differences below 15% as ties. This changes the protocol and the fourth Gate 0 criterion.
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
