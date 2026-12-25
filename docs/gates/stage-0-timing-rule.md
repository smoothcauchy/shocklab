# Extra timing rule for Gate 0, written before the data

The skeptic showed that one CPU case (float64, WENO5, N = 4096) does not reliably repeat to 10%: over five sessions half of the pairs differ by more. The pair used in the first
evaluation happened to agree. So, fixed here before any new run:

1. Three new CPU sessions and three new GPU sessions, run one after another on an idle machine with the committed harness.
2. Every case needs max/min at most 1.20 in **every** session, and **every pair** of the three sessions within 10%.
3. No further repeats and no harness changes. If a case fails, Gate 0 fails, and the failure is recorded with what would fix it.

*Added 2026-12-24, still before any new run:* the harness now also records the processor model and thread count, as the updated protocol requires. The timed code is unchanged.

# Second evaluation, written before its data

The first evaluation failed (3 of 24 cases). The user then approved a changed protocol and criterion. Fixed here before any new run:

1. Three new CPU sessions and three new GPU sessions, alternating, on an idle machine, from a clean clone of the commit that adds this section. Same cases, same harness.
2. Every case needs max/min at most 1.20 in **every** session, and all three session medians within 15% of each other.
3. No repeats. If any case fails either limit, Gate 0 fails again.
4. Only the new sessions count. The old ones are not pooled with them.

**Known weakness:** 15% was chosen after a worst case of 12.3% had been seen. The 1.20 limit was not changed, although one case missed it last time (1.30).

# Third evaluation, written before its data

The second evaluation failed (2 of 24 cases) and its cause was found: the compiler races kernels and may build a different program in each process. The user approved switching that off, putting the limit
back to 10%, and a third evaluation. Fixed here before any new run:

1. Three new CPU sessions and three new GPU sessions, alternating, on an idle machine, from a clean clone of the commit that adds this section, all with `XLA_FLAGS=--xla_gpu_autotune_level=0`. Same 24 cases.
2. Every case needs max/min at most 1.20 in **every** session, and all three session medians within **10%** of each other.
3. No repeats. If any case fails either limit, Gate 0 fails again. Only the new sessions count.

**What differs from the second evaluation besides the flag:** PLM uses the corrected HLLC wave speeds, the harness can also time batches (not used here), records the flag, and marks a GPU record invalid without it.

**Known weaknesses:** this is the third attempt. The flag was chosen after seeing that it makes the two failed cases repeat. It cannot help the CPU cases, one of which missed 10% in the first evaluation (12.3%).

# Fourth evaluation, GPU only, written before its data

The third evaluation failed on 3 CPU cases while all 12 GPU cases passed. The user then approved judging this criterion on the GPU alone, on fresh sessions. Fixed here before any new run:

1. Three new GPU sessions, one after another, from a clean clone of the commit that adds this section, compiler pinned. The same 12 GPU cases, the same harness.
2. Every case needs max/min at most 1.20 in **every** session, and all three session medians within **10%** of each other.
3. No repeats. If any case fails either limit, Gate 0 fails again. The GPU sessions of the third evaluation do not count.
4. The processor load of the whole PC is logged every 10 s, for information only. It decides nothing.

**Known weakness:** the criterion was narrowed after its result was known, so a pass here says that GPU timings are repeatable and nothing about the CPU. WENO5 float32 N = 256 came to 9.0% last time, close to the limit.
