# Gate 0: environment and exact solutions. FAILED on timing, four times

Timing data from commit 3564db5, 2026-12-24, clean tree. Everything else from commit 0a993ba, clean checkout.

| Criterion (PLAN.md) | Measured | Verdict |
|---|---|---|
| JAX sees the GPU and runs in both precisions; speed ratio recorded | RTX 4070, JAX 0.12.2. float64 costs 2.1 to 3.5 times float32 for PLM and 3.4 to 7.4 times for WENO5 | pass |
| Star states match the protocol to 5 digits and agree with ExactPack on Sod, Lax, LeBlanc | agree to 1e-9 or better, reproduced by the skeptic | pass |
| Exact averages conserve to 1e-14 | worst defect 6.7e-16 | pass |
| Timing repeats within max/min 1.20, second session within 10% | under the rule fixed in advance, **3 of 24 cases fail** | **fail** |

There is no partial pass, so the gate fails.

## The timing evidence, in order

1. First attempt, 0.2 s samples: 10 of 24 cases failed. The raw file was deleted by mistake; the console output is in `results/gate0_attempt1_console.txt`.
2. After a harness change (1 s samples, warm-up): 1 of 24 failed. The CPU session was repeated as the protocol says, and all passed (`results/gate0_timing.jsonl`).
3. The skeptic showed that one of those passes was luck. A stricter rule was committed before new data: three sessions, every pair within 10%, no reruns (`stage-0-timing-rule.md`).
4. Result (`results/gate0_rule_table.md`): 21 of 24 pass. Failures:

| Case | Problem |
|---|---|
| GPU float32 WENO5 N = 4096 | sessions 56.0, 50.6, 50.9 us: 10.5% apart |
| CPU float64 WENO5 N = 4096 | sessions 1051, 1049, 1178 us: 12.3% apart |
| GPU float64 PLM N = 256 | one slow repeat, max/min 1.30. Session medians agree to 2.5% |

## What it means

Most cases repeat to 1 to 3%. Now and then a whole session runs 10 to 12% slow, for reasons outside the program. **A single session cannot support a claim finer than about 15%.**

## What would fix it (first answer, now known to be wrong)

*Written after the first evaluation:* treat slow sessions as noise, report the median of three sessions, and call differences below 15% ties. The user approved this. It did not work: see below.

## Second evaluation: FAILED, 2 of 24 cases

Commit 1de7c48, 2026-12-24, clean clone, rule fixed in advance (`stage-0-timing-rule.md`): three sessions within 15%, max/min at most 1.20. Table: `results/gate0_rule2_table.md`.

| Case | Sessions, us per step | Apart | Largest max/min inside a session |
|---|---|---|---|
| GPU float32 WENO5 N = 4096 | 50.6, 50.5, 61.8 | 22% | 1.01 |
| GPU float32 WENO5 N = 16384 | 87.2, 54.6, 56.4 | 60% | 1.01 |

All 12 CPU cases and the other 10 GPU cases pass.

## The cause

Not noise. **The XLA compiler builds a different GPU program in each process from identical input**, because by default it races candidate kernels on the live GPU and keeps the winner. One disturbed race fixes
a slow program for the life of the process. Evidence (scripts in `verification/`):

- In 13 processes the same case ran at 52 us in nine of them and at 74, 82, 83 and 103 us in the other four. Processes whose compiled programs had equal hashes had equal speeds (`slow_process.py`).
- JAX passed the same input to the compiler in 16 of 16 processes, and got 15 different programs back (`program_hash.py`).
- Clocks, power state and temperature were the same in a slow process as in fast ones, and recompiling inside it did not help (`slow_sessions.py`). Moving the buffers changed nothing (`buffer_placement.py`).
- With `XLA_FLAGS=--xla_gpu_autotune_level=0` every process gets the same program, in all four combinations of scheme and precision tried. The two failing cases then repeat to 0.6% over three processes, at
  53.7 and 50.9 us, within 2% of the fastest seen.

## What would fix it (second answer, right for the GPU only)

Switch the race off for every timing, and record the flag. The tie band goes back to 10%. The user approved this and a third evaluation.

## Third evaluation: FAILED, 3 of 24 cases, all on the CPU

Commit 87774cc, 2026-12-24, clean clone, compiler pinned, rule fixed in advance (`stage-0-timing-rule.md`): three sessions within 10%, max/min at most 1.20. Table: `results/gate0_rule3_table.md`.

| Case | Sessions, us per step | Apart | Largest max/min inside a session |
|---|---|---|---|
| CPU float32 WENO5 N = 4096 | 1031, 1098, 1070 | 6.6% | **1.32** |
| CPU float64 WENO5 N = 1024 | 404, 457, 453 | **13.0%** | 1.16 |
| CPU float64 WENO5 N = 4096 | 1089, 1208, 1195 | **11.0%** | 1.12 |

**All 12 GPU cases pass**, with sessions at most 9.0% apart. That confirms the diagnosis of the second evaluation: the two cases that had differed by 22% and 60% now agree to 2.0% and 1.8%.

**Likely cause on the CPU: other load on the machine.** 14 of 36 CPU cases had max/min above 1.05, against 6 in the second evaluation, and all eight values above 1.09 fall in the second and third CPU session.
WENO5 at these sizes runs on all 12 threads, so any other program slows it. Desktop programs were using most of one core when checked shortly afterwards. The load during the run itself was not logged, so this is not proven.

## What it means

GPU timings are now fit for claims at the 10% level. CPU timings of threaded cases are not, on a desktop that is in use. The protocol already treats CPU timings as diagnostic and takes headline runtimes from the GPU.

## What would fix it (third answer)

Judge the timing criterion on the GPU alone. The user approved this, on fresh GPU sessions under unchanged limits.

## Fourth evaluation, GPU only: FAILED, 7 of 12 cases

Commit a06d9db, 2026-12-24, clean clone, compiler pinned, rule fixed in advance. Table: `results/gate0_rule4_table.md`. Sessions differ by up to 17.9%, and max/min inside a session reaches 1.37.

**The PC was busy.** Its processor load, logged every 10 s for the first time (`results/gate0_rule4_load.csv`), was between 30 and 84% throughout, because of other programs. All 12 cases ran 6 to 15% slower than in the third
evaluation. A GPU run needs the processor too: it launches every step, and for small grids that is most of the time. The load log was declared informative only, so this explains the failure and does not excuse it.

## What it means

Four evaluations, four failures, with two separate causes. The compiler's kernel race is solved. The other is that the protocol asks for "an otherwise idle machine" but nothing ever checked it.

**More attempts under the same conditions would be fishing for a pass.** The missing piece is an objective test for "idle", fixed before the data.

## What would fix it (fourth answer)

Let the harness measure the load caused by other programs. A session starts only when that load is low, and a session during which it rises above a fixed limit is void, whatever its timings say. This is a timing rule, so it
needs the user's approval, and so does a fifth evaluation. Stage 0 has no stop rule.
