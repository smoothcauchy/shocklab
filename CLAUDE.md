# shocklab

A JAX laboratory that measures which shock-capturing scheme reaches a given error first, then uses that to attack open
problems. Read `STATUS.md` first, then the current stage in `PLAN.md`.

## Rules that protect the results

1. `docs/PROTOCOL.md` is frozen. Change metrics, thresholds, splits or timing rules only with the user's approval, and
   record the change in its log.
2. A gate passes only through the `gate` skill. Never write "passed" anywhere else.
3. Never loosen a test or threshold to make it pass. Report the failure.
4. Do not claim "faster", "better", "new" or "differentiable helps" without a gate result or a cited source.
5. Never judge a method from one grid. A lucky coarse run has already fooled us once (`docs/EVIDENCE.md`, item 6).
6. Do not open or copy source from GPL projects: JAX-Fluids, JAX-FVM, finitevolume-jax, JAXFoam. Implement from the
   papers. Running them for comparison is fine.
7. `probes/` is planning evidence. The package must never import it.
8. Results are append-only. Do not edit or delete files in `results/`.

## Code rules

- Continuous scheme parameters are traced arrays. Only the choice of algorithm is static.
- `src/shocklab/exact/` uses NumPy in float64 and never imports solver code.
- Never enable x64 inside the package. Tests run in both precisions.
- Guard denominators inside `jnp.where`, and document the derivative chosen at every limiter kink.
- Prefer plain functions. Add a class or a dependency only when it removes code.

## Running things

The GPU is visible only from WSL. Native Windows JAX (0.4.38) is CPU-only. From the project folder:

```bash
wsl.exe -d Ubuntu-22.04 --exec bash -lc 'export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/shocklab; uv run pytest -q'
```

- Use `--exec`, not `--`. With `--`, an outer shell expands every `$VAR` first, so script variables arrive blank.
- First-time setup: `uv sync --python 3.12 --extra gpu --extra tune` in the same wrapper. Python 3.14 and the CUDA 13 build of JAX
  both crash on start-up here; Python 3.12 with CUDA 12 works.
- Set `XLA_PYTHON_CLIENT_PREALLOCATE=false`, because the desktop shares the GPU.
- Keep the virtual environment inside WSL, as above. One on the Windows drive is slow and clashes with a Windows one.
- Timing jobs run alone. Everything else may run in parallel.
- Split long sweeps into independent chunks that finish in about a minute, and run the rest in the background.

## Who does what

Do small tasks directly: each agent starts cold and costs extra. For stage work, keep the roles separate, because their
independence is the point.

| Agent | Use it for | Must not |
|---|---|---|
| `numerics-implementer` | Solver code in `src/` | Edit `tests/`, `src/shocklab/exact/` or `docs/PROTOCOL.md` |
| `verifier` | Exact solutions and tests, derived from papers | Edit solver code |
| `benchmark-runner` | Timing and sweeps under the protocol | Edit any code |
| `skeptic` | Trying to break a claim before a gate | Edit anything |
| `literature-scout` | Novelty checks and reading papers | Edit anything |

Usual order: implementer and verifier in parallel, then benchmark-runner, then skeptic, then the `gate` skill.

## Finishing work

- Update `STATUS.md` when a stage or decision changes.
- Commit each finished piece of work with a message that says what was measured or built.
