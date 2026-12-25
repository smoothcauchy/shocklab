# shocklab

Which shock-capturing scheme reaches a given error first? A JAX laboratory for finding out, and for attacking two open
problems in compressible flow.

**Status: planning finished, no solver code yet.** See [STATUS.md](STATUS.md).

| Read this | For |
|---|---|
| [PLAN.md](PLAN.md) | Goals, stages, pass/fail gates, risks |
| [docs/EVIDENCE.md](docs/EVIDENCE.md) | Numerical probes behind the plan |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | How error and runtime are measured |
| [docs/LITERATURE.md](docs/LITERATURE.md) | Prior work and what is still open |
| [docs/CODE_REVIEW.md](docs/CODE_REVIEW.md) | Existing codes, licences, lessons |
| [CLAUDE.md](CLAUDE.md) | Working rules and agent roles |

## Working with the agents

Start Claude Code in this folder so that it picks up `CLAUDE.md`, the agents in `.claude/agents/` and the `/gate` skill.
Then ask for a stage, for example: "Start Stage 0."

## Rerunning the probes

They need Python with JAX, NumPy and a CPU. Each finishes in about a minute or less, except the two finest expansion grids.

```bash
cd probes
python p01_sod.py
```
