# Status

**Current stage:** 0 (environment and exact solutions), not started.
**Solver code written:** none. Only the planning probes exist.

| Gate | State |
|---|---|
| 0 Environment | not started |
| 1 Reproduce 2004 | not started |
| 2 1D atlas | not started |
| 3 Adiabats | not started |
| 4 Two dimensions | not started |
| 5 Tuning | not started |
| 6 Expansions | not started |

## Next steps

1. Create the WSL environment and confirm that JAX sees the GPU.
2. `verifier`: exact Riemann solver, cell averages and error metrics.

## Waiting on the user

- Licence. The repository is public, and without one nobody else may legally reuse the code.

## Log

- 2026-12-24: planning finished. Literature review, code review, eight numerical probes, protocol, plan and agents.
- 2026-12-24: read Zhao et al. 2019 in full. The gap holds, more narrowly stated. Added MPWENO5 and a ninth probe.
- 2026-12-24: both protocol additions approved, tested against the paper's figures, and added.
