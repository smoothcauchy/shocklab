# Gate 0: environment and exact solutions. FAILED on timing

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

## What would fix it

Not more reruns. The measurement has to account for slow sessions: report the median of three sessions, give their spread as the uncertainty, and treat differences below 15% as ties. That changes the
protocol and this criterion, so it needs the user's approval. Stage 0 has no stop rule.
