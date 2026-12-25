---
name: gate
description: Decide whether a project stage has passed its gate in PLAN.md and record the outcome. Use when a stage seems finished, or when asked whether a gate passes.
argument-hint: "[stage number]"
---

# Run a stage gate

Decide the gate for stage $ARGUMENTS. If no stage was given, use the current one in `STATUS.md`.

1. Copy the gate's criteria from `PLAN.md` word for word. If any was changed since the stage began, check with
   `git log -p PLAN.md docs/PROTOCOL.md`, and stop unless the user approved the change.
2. Require a clean working tree, so the result belongs to one commit.
3. Run a fresh check for each criterion. Do not reuse numbers from an earlier message or summary.
4. Give the `skeptic` agent the headline claims and the result files. Answer each objection with evidence, or accept it.
5. Write `docs/gates/stage-<n>.md`: commit, date, and a table of criterion, measured value, and pass or fail. Add the
   skeptic's verdict and how each objection was resolved.
6. Update `STATUS.md`, then commit.

A gate passes only if **every** criterion passes. There is no partial pass. If one fails, record it as failed, say what it
would take to fix, and check the stage's stop rule. If the stop rule applies, recommend stopping.
