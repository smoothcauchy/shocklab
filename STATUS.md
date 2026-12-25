# Status

**Current stage:** 0 and 1. Code and tests exist. **No gate has been run**, so no stage is passed.

| Piece | State |
|---|---|
| GPU environment | works: Python 3.12, JAX 0.12, CUDA 12 |
| Exact solutions, metrics, tests | done. 377 tests passed on GPU and CPU, before the last solver edits |
| Solver (`src/shocklab`) | written; its agent was stopped before handing over. Last edits only partly retested (173 fast tests pass) |
| Timing harness (`bench.py`) | runs, not reviewed, no timings taken |
| Adiabat problem (`research/interval`) | partial result. Main theorem withdrawn after review. A repair looks promising on one test |
| Expansion problem (`research/expansion`) | mechanism and a graded-start remedy, unreviewed |
| Independent adiabat attempt | unfinished |

## Next steps

1. Rerun the full test suite, review the solver diff, then run Gates 0 and 1. Gate 1 needs a second, independent implementation: the present solver matches the
   planning probe digit for digit.
2. Test the repair in `research/interval/repair.py` on every flow in section 5 of its notes, then have it reviewed again.
3. Review `research/expansion/NOTES.md`.
4. Decide protocol gaps: distribution of the random Riemann problems, end time of the boosted pulse, exact ghost cells for the collapse.

## Waiting on the user

- Licence. The repository is public, and without one nobody else may legally reuse the code.

## Log

- 2026-12-24: planning finished. Literature review, code review, eight numerical probes, protocol, plan and agents.
- 2026-12-24: read Zhao et al. 2019 in full. The gap holds, more narrowly stated. Added MPWENO5 and a ninth probe.
- 2026-12-24: both protocol additions approved, tested against the paper's figures, and added.
- 2026-12-24: Stage 0-1 code and tests, novelty check, adversarial review of the adiabat closure, expansion study. Stopped at the usage limit.
