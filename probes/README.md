# Planning probes

Throwaway scripts that tested the plan's assumptions. Findings are in `docs/EVIDENCE.md`, raw output in `results/`.
The package must not import this code.

| Script | Question |
|---|---|
| `p01_sod.py` | Do the 2004 Sod errors reproduce? Does the metric matter? |
| `p02_cost.py` | What does WENO5 cost relative to PLM? **Run alone.** |
| `p03_expansion.py` | When do extreme expansions fail, and does precision matter? |
| `p04_adiabat.py` | What causes adiabat errors? |
| `p05_tuning.py` | Is gradient tuning worthwhile, and is it safe? |
| `p06_shu_osher.py` | Which WENO5 variant matches the 2004 paper? Run with `ref` first |
| `p07_checks.py` | Is the probe code itself correct? |
| `p08_crossover.py` | Which scheme wins, given error and cost ratios? |
| `p09_dispersion.py` | Can a one-wave test catch an over-sharpened limiter? |
| `p10_wave_jump.py` | Do both checks from Zhao et al. work before they are frozen? |

`core_np.py` holds the exact Riemann solver, `core_jax.py` the two schemes.
