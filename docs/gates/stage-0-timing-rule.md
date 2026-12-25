# Extra timing rule for Gate 0, written before the data

The skeptic showed that one CPU case (float64, WENO5, N = 4096) does not reliably repeat to 10%: over five sessions half of the pairs differ by more. The pair used in the first
evaluation happened to agree. So, fixed here before any new run:

1. Three new CPU sessions and three new GPU sessions, run one after another on an idle machine with the committed harness.
2. Every case needs max/min at most 1.20 in **every** session, and **every pair** of the three sessions within 10%.
3. No further repeats and no harness changes. If a case fails, Gate 0 fails, and the failure is recorded with what would fix it.

*Added 2026-12-24, still before any new run:* the harness now also records the processor model and thread count, as the updated protocol requires. The timed code is unchanged.
