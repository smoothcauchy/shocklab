# Measurement protocol

These rules exist so that results cannot be adjusted to fit a conclusion. **They change only with the user's approval, and
never in the middle of a stage.** Log every change at the bottom.

## 1. Error measures

Density is the primary variable. Report velocity and pressure as well, but do not rank on them.

| Name | Definition | Use |
|---|---|---|
| `E1` | sum(abs(rho - ref)) / sum(ref), both as cell averages | **Primary** |
| `E_GR` | mean(abs(rho - exact) / exact), exact solution sampled at cell centres. Where no exact solution exists, the reference is averaged over cells instead, as GR04 did | Reproducing GR04, and expansions, where `E1` barely sees the thin gas |
| `x_shock` | Shock-position error / distance travelled. The shock is where density crosses the geometric mean of its two sides | Expansions |
| `E_region` | `E1` restricted to a window around the shock, contact or fan | Diagnosis |
| `overshoot` | Excess beyond the exact range / that range | Diagnosis |
| `jump` | Amplitude, phase and total error of waves transmitted through a jump (section 6) | Diagnosis |
| `conservation` | Relative drift of total mass, momentum and energy, minus boundary fluxes | Must be round-off |

- Region windows are fixed in x/t, never in cells. Half-width: 10% of the shock-to-contact distance.
- `x_shock` is **invalid** if the numerical shock is within two cells of the boundary. Raise an error; do not report it.
- A convergence rate needs at least three grids.
- Finite-difference schemes evolve point values. Record which convention was used, and never mix them within one table.

## 2. Reference solutions

- Use an exact solution whenever one exists. Average it over cells, splitting each cell at every wave edge.
- Otherwise compute two references from **different scheme families**. Their mutual difference must be at least 5x smaller
  than the smallest error being measured. (In planning, Shu-Osher at N=3200 only reached about 4.5x.)

## 3. Timing

- One timing job at a time, on an otherwise idle machine. Record GPU memory already in use by the desktop.
- "Idle" is checked, by `verification/quiet.py`: a session starts only when other programs have averaged less than 5% of the processor for a minute, and is void if they average more than 5% while it runs,
  whatever its timings say. Void sessions are kept, marked and repeated.
  "Other programs" means the processor time of all other processes. Work that Windows does in its System process or in interrupts is left out, because most of it is done for the benchmark.
- Report compile time separately. Call `block_until_ready`. Time a scanned block of steps, not single dispatches.
- At least 7 repeats: report the median and max/min. Repeat the session if max/min exceeds 1.20.
- Record commit, dirty flag, device, driver, JAX version, precision, N, step count, CFL and, on the CPU, the processor model and thread count.
- Samples aim at 1 s each, after one full-length warm-up that is not recorded. Shorter samples catch the GPU while its clock is still rising.
- **Headline runtimes come from the GPU.** JAX's CPU cost per cell jumps by up to 5x with array size, through code generation and threading. CPU timings are diagnostic: report them with their spread, and base no headline on them.
- Time every case in three sessions, each in its own process. The runtime is the median of the three session medians, and their spread (max/min - 1) is its uncertainty.
- Set `XLA_FLAGS=--xla_gpu_autotune_level=0` for every timing and record it. Otherwise the compiler races kernels while it compiles, and each process may get a different program, up to 2x apart in speed.
- Differences below 10% are ties.

## 4. Comparing schemes

- Compare **time to reach a given error**, or error at equal runtime. Equal-N comparisons are diagnostic only.
- Interpolate log(time) against log(error). Never extrapolate.
- Each scheme runs at its own best stable CFL, found the same way for all of them.
- The baseline is the best hand-designed scheme in the atlas, not the default PLM.
- For tuned or learned schemes, include inference cost in the runtime and report training cost.
- A crash, NaN or negative pressure is a recorded result, never a dropped row.
- A headline must keep its sign under both `E1` and `E_GR`, and under both references where there are two.

## 5. Training and held-out problems

- Training: random Riemann problems from seeds 0-31, plus Sod, strong shock and shock collision.
- Held out: random Riemann problems from seeds 1000-1063, plus Lax, double rarefaction, LeBlanc, blast wave and Shu-Osher.
- Smooth guards. A tuned scheme must pass **both**:
  - *Convergence.* The entropy wave at N = 32 to 512. Observed order stays at 1.9 or above on **every** refinement.
  - *Dispersion.* The scheme may not amplify any single wave. Apply its space discretisation to u_t + u_x = 0 for sine waves
    at every resolvable reduced wavenumber phi in (0, pi), with N = 256, 64 phase shifts averaged, in float64. It fails if
    the imaginary part of the modified wavenumber exceeds 1e-12 anywhere.
- Looking at held-out results and then retuning uses up that set. Draw new seeds and log it here.

## 6. Problems

Ideal gas, gamma = 1.4, unit domain and jump at x = 0.5 unless stated. States are (rho, u, p). Star values come from
`probes/core_np.py`; the Sod, double rarefaction, strong shock and collision values agree with Toro's published table.

| Problem | Left | Right | End time | p* | u* |
|---|---|---|---|---|---|
| Sod | 1, 0, 1 | 0.125, 0, 0.1 | 0.2 | 0.303130 | 0.927453 |
| Lax | 0.445, 0.698, 3.528 | 0.5, 0, 0.571 | 0.14 | 2.4661 | 1.52872 |
| Double rarefaction | 1, -2, 0.4 | 1, 2, 0.4 | 0.15 | 0.00189387 | 0 |
| Strong shock | 1, 0, 1000 | 1, 0, 0.01 | 0.012 | 460.894 | 19.5975 |
| Shock collision (jump at 0.4) | 5.99924, 19.5975, 460.894 | 5.99242, -6.19633, 46.095 | 0.035 | 1691.65 | 8.68977 |
| LeBlanc (gamma 5/3, domain [0,9], jump at 3) | 1, 0, 1/15 | 1e-3, 0, 2/3 x 1e-10 | 6 | 5.15578e-4 | 0.621839 |
| Expansion 10^M:1 | 1, 0, 1 | 10^-M, 0, 10^-M | shock travels 0.25 | M=4: 1.70867e-3, M=6: 2.74705e-5 | 3.53541, 4.59648 |

- **Shu-Osher (GR04 version):** x in [-5, 5]. Left of x = -4: (3.857143, 2.629369, 10.33333). Right:
  rho = 1 - 0.2 sin(5 pi x), u = 0, p = 1. End time 1.8.
- **Blast wave:** reflecting walls, rho = 1, u = 0, p = 1000 for x < 0.1, 100 for x > 0.9, 0.01 between. End time 0.038.
- **Collapse:** gamma 5/3, rho = 1/(1-t), u = -x/(1-t), p = p0/(1-t)^gamma, end time 0.9, p0 = 1e-2, 1e-4, 1e-6.
- **Boosted pulse:** rho = 1 + 0.2 exp(-((x-0.5)/0.08)^2), p = rho^gamma, u = M sqrt(gamma), M = 1 to 1000.
- **Entropy wave:** rho = 1 + 0.2 sin(2 pi x), u = p = 1, periodic, 4 periods.
- **Waves crossing a jump (scalar, Zhao et al. 2019):** u_t + (c u)_x = 0 on [-2, 2], with c = 2 for x < 0, c = 1 for x > 0
  and the jump on a cell face. Inflow: u = 1 + 0.1 sin(2 pi (x - 2t)). Exact solution behind the jump:
  u = 2 + 0.2 sin(4 pi (x - t)).
  - Every scheme uses Lax-Friedrichs flux splitting with speed 2. With pure upwinding the flux is continuous across the jump
    and the test becomes nearly trivial.
  - Use SSPRK3 at a Courant number of 0.1 or less for 24 forcing periods. Fourier-analyse the last 4 in the second cell on
    each side of the jump, and extrapolate both waves to the jump.
  - Report the amplitude, phase and total error of the transfer ratio, whose exact value is 2 with no phase shift, at
    downstream reduced wavenumbers 0.2, 0.5 and 0.8.
  - Check: at 0.5 the total error is 0.40 for first-order upwind, 0.23 for minmod, 0.39 for superbee and 0.16 for WENO5.

## Change log

- 2026-12-24: first version.
- 2026-12-24: added the dispersion guard and the wave-crossing-a-jump test, both from Zhao et al. 2019. Approved by the user.
  Both were tested first in `probes/p10_wave_jump.py`.
- 2026-12-24: three clarifications, approved by the user. (a) `E_GR` uses cell-averaged references where no exact solution exists. (b) Timing samples aim at 1 s after a full warm-up; this
  records a harness change made after the first Gate 0 attempt had failed. (c) CPU records carry processor and thread count, and headline runtimes come from the GPU.
- 2026-12-24: three sessions per runtime with their spread as uncertainty, and ties raised from 10% to 15%. Approved by the user after Gate 0 had failed with sessions up to 12.3% apart, so 15%
  was chosen knowing that figure. The limit of 1.20 on max/min within a session is unchanged. The fourth Gate 0 criterion in `PLAN.md` was reworded to match.
- 2026-12-24: the compiler's kernel race is switched off for all timings, and ties go back from 15% to 10%. Approved by the user after a second failed Gate 0 evaluation was traced to that race
  (`docs/gates/stage-0.md`). The fourth Gate 0 criterion in `PLAN.md` was reworded to match.
- 2026-12-24: the Gate 0 timing criterion applies to the GPU only. Approved by the user after the third evaluation, in which all GPU cases passed and 3 of 12 CPU cases did not. CPU timings are still
  reported, with their spread.
- 2026-12-24: the idle check with its 5% limit. Approved by the user after the fourth Gate 0 evaluation had run on a PC that other programs loaded to 30-84%.
- 2026-12-25: the idle check counts only the processor time of other programs, not work that Windows does in the System process or in interrupts. The 5% limit is unchanged. Approved by the user after the first
  version had voided all 13 sessions of the fifth Gate 0 evaluation.
