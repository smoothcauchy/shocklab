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

# Fifth evaluation, GPU only with the idle check, written before its data

The fourth evaluation failed on 7 of 12 cases while other programs kept the processor 30 to 84% busy. The user then approved an idle check with a limit of 5%, and a fifth evaluation. Fixed here before any new run:

1. Three GPU sessions of the same 12 cases, from a clean clone of the commit that adds this section, compiler pinned, run by `verification/quiet.py` with its default settings (5%, one minute, at most 12 hours).
2. The first three sessions that are not void count. A session is void only because of the load of other programs. The script never looks at the timings.
3. Every case needs max/min at most 1.20 in **every** counted session, and the three medians within **10%** of each other.
4. A counted session is never repeated. If any case fails either limit, Gate 0 fails again.
5. Void sessions are kept and listed. If three valid sessions do not come within 12 hours, the evaluation has no result and decides nothing.
6. If all cases pass, the atlas timing sessions start right away under the same check, to use the quiet time. They count only if the skeptic then finds nothing that sinks this gate.

**Known weaknesses:** it is the fifth attempt, and each change was made after seeing a failure. The load is averaged over a session of about two minutes, so a short burst can still hide in it; its largest sample is recorded.
The processor load says nothing about other use of the GPU.

**Outcome of the fifth evaluation: no result.** Stopped by hand after 13 sessions, all void (`results/gate0_rule5_void.jsonl`). The PC was quiet enough to start each time, but "other load" came to 8 to 10% in every session.
The check was flawed: while the benchmark runs, Windows itself does extra work for it, and the check counted that as other programs. Measured on 2026-12-25 with a small GPU case running: whole PC 26%, the benchmark
8.3%, the System process 5% (2.5% without the benchmark), load that belongs to no process about 9%, all other programs together about 3%. The timings of the void sessions were not looked at.

# Sixth evaluation, GPU only with the corrected idle check, written before its data

The user approved counting only the processor time of other programs, with the 5% limit unchanged, and starting again. Points 1 to 6 of the fifth evaluation apply unchanged, with new sessions named `rule6`. The void
sessions of the fifth evaluation do not count, and nobody has looked at their timings.

**Tested before this was committed**, on the PC as it is, with a real GPU case: without a disturbance other programs read 4.8% and the run is accepted. One busy thread (8.3% of the PC) in Windows raises that to 14.9%, one in WSL to
19.5%, and both runs are voided.

**Known weaknesses**, besides those of the fifth evaluation: the correction makes sessions easier to accept, and it was made after 13 sessions had been rejected. A program that works mostly inside Windows itself is undercounted.
