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

- Approval of the two protocol additions below. `docs/PROTOCOL.md` has not been changed.
- Licence, needed only before release.

### Proposed protocol additions (from Zhao et al. 2019)

1. **Dispersion guard.** A tuned scheme fails if Im(Phi) is above round-off at any reduced wavenumber in (0, pi]. This joins
   the entropy-wave test and does not replace it.
2. **Waves crossing a jump.** Add the scalar test u_t + (c u)_x = 0 with c = 2 for x < 0 and c = 1 for x > 0, fed by a small
   sine wave. Report amplitude and phase error behind the jump. It has an exact solution, unlike Shu-Osher.

## Log

- 2026-12-24: planning finished. Literature review, code review, eight numerical probes, protocol, plan and agents.
- 2026-12-24: read Zhao et al. 2019 in full. The gap holds, more narrowly stated. Added MPWENO5 and a ninth probe.
