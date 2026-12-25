# Novelty check: exact total energy and cold isentropic flow

Compiled 2026-12-24 for Stage 3. Question: what is already known about finite-volume schemes that conserve total energy
exactly and still keep cold, high-Mach, smooth isentropic flow isentropic?

Notation: `E` total energy per volume, `u` cell velocity, `du` its change across one cell, `KE` = rho u^2/2 from averages.
Remarks marked **[ours]** are our own arithmetic or inference, not a statement from a source.

## Short answer

**The mechanism, the exact term and a working conservative cure were published in 2007.** WHAM (Tchekhovskoy, McKinney &
Narayan) derives that a cell average of total energy exceeds its point value by rho (du)^2/24, shows that ignoring this gives
an internal-energy error proportional to Mach^2, and removes it by converting averages to point values inside a scheme that
conserves total energy to round-off. It keeps shocks in the same runs. **It is the baseline to beat, and it was missing from
our review.** Do not describe the sub-cell correction as new.

What we did not find: the variance-inequality bound in (c), a pressure chosen inside such a range, or a formal lower bound (e).

## Ideas against prior work

| Idea | Closest prior work | How it differs from ours | Known? (confidence) |
|---|---|---|---|
| (a) Subtract sub-cell kinetic energy | **WHAM 2007**, eq. 11, sec. 3.2, 5.1, 5.3 | Same term, same purpose, same test type (linear velocity). Reached through fifth-order averaging and de-averaging of all conserved variables and fluxes, not as one extra term in a second-order scheme | **Yes** (high) |
| (a) same | **Khobalatte & Perthame 1994**, eq. 35-37 | Second-order reconstruction in rho, u and entropy whose edge energies must average to `E`, so edge states are colder by the sub-cell kinetic energy. Aim: entropy bound, not cold flow | Yes (high) |
| (a) same | **Waagan 2009**, eq. 2.6-2.7 | Conservative edge pressures carry an explicit (gamma-1) rho (du)^2/8 deduction. Aim: positivity. Pressure at the cell centre is not corrected | Yes (high) |
| (a) same | **McCorquodale & Colella 2011**, eq. 12-16; Felker & Stone 2018 | De-averaging `U` before computing pressure contains the term implicitly **[ours]**: the second difference of rho u^2/2 gives exactly rho (du)^2/24 at leading order. Neither discusses cold flow in the sections read | Implicit (high) |
| (a) same | **Margolin 2009, 2018; Margolin & Hunter 2018** | Unresolved kinetic energy is (1/6)(dx/2)^2 u_x^2 per unit mass, the same (du)^2/24, and codes are said to compute internal energy *plus* this term. Theory only; their averaged equation of state keeps the term in the pressure | Term known (high) |
| (a) in DG | Schaal et al. 2015 | Pressure is taken at quadrature points, so no average is misread. Only positivity is discussed for high Mach number | Not addressed (medium) |
| (b) Separate reservoir | **Semenov 2025** (SLES), after Semenov, Kravtsov & Diemer 2022, sec. 2.3 and 5.2 | After each step, `E` - `KE` - (adiabatic thermal energy) is stored as unresolved turbulent energy and decays to heat over a cell-crossing time. `E` is conserved. Aim: turbulence. For gamma = 5/3 both parts push equally, so total pressure equals that of the ordinary scheme: thermal temperature is cured, pressure is not | **Yes** (high) |
| (b) same | Bryan et al. 1995 as described in Enzo 2014 | `E` is never overwritten in the published algorithm; the discrepancy sits silently in `E` until synchronisation | Yes, unnamed (high) |
| (b) same | Maier et al. 2009 (FEARLESS) | On changing resolution, energy moves between resolved kinetic and subgrid parts with the sum conserved. Scaling assumes Kolmogorov turbulence | Yes, for mesh changes (high) |
| (b) opposite choice | DeBar 1974; Kenamond, Kuzmin & Shashkov 2021 | The "fix" puts lost kinetic energy into internal energy at once. The latter reports the usual remedy for smooth flow, applying it only at shocks, and says this gives up global conservation. Herbin et al. 2019 deposit it through a source term and recover a local total-energy balance | Yes (high) |
| (b) AMR/remap | Jiang et al. 2026 (AthenaK) | States that interpolating `E` turns kinetic energy the target cell cannot represent into heat. Their cure discards it, so the remap does not conserve `E` | Mechanism known (high) |
| (c) Bound internal energy, then choose | Khobalatte & Perthame 1994; Waagan 2009; Hoch 2024 | Bounds run the other way: internal energy limits the velocity slope (1994: abs(slope) <= sqrt(T/(gamma-1))). No Popoviciu or Bhatia-Davis, and no choice of pressure within a range | **Not found as posed** (medium) |
| (c) same | Dual-energy switches (next table); Zhang & Shu 2012 | A switch picks one of two values, never an interior one. Minimum-entropy limiters bound reconstructed points from below, not the cell's thermal content | Partly related (medium) |
| (e) Impossibility or lower bound | WHAM 2007, sec. 3.2 | For schemes that treat averages as point values, resolution must grow in proportion to Mach number. A scaling argument for one class, not a theorem about all schemes | Partial (high) |
| (e) same | Margolin & Hunter 2018, sec. 3.2 | Says density, momentum and total energy do not determine how much kinetic energy is unresolved. This is the non-uniqueness statement, without error bounds or a scheme | Partial (high) |
| (e) same | Khobalatte & Perthame 1994, introduction | A conservative second-order reconstruction must violate the specific-entropy bound; it can hold only up to second-order error | Partial (high) |
| (f) KEP and EC fluxes for this purpose | **Gouasmi, Murman & Duraisamy 2018** | Tests entropy-conservative fluxes on overheating in receding flow, including a fully discrete version. Spurious temperature remains, and the time integrator matters. Not a cold high-Mach adiabat | Tested, negative there (high) |
| (f) same | Derigs et al. 2016 | Entropy-stable FLASH solver with a discrete entropy update. If internal/total < 0.01, pressure comes from entropy; the text says `E` stays conserved without showing how | Yes, with a switch (medium) |
| (f) same | Boscheri, Dumbser & Maire 2023, and related Abgrall/Busto/Dumbser work | Solve the *entropy* equation; `E` conservation follows. Exact in space, but only to time-integration accuracy when fully discrete | Yes, not to round-off (high) |
| (f) fully discrete | Subbareddy & Candler 2009; LeFloch et al. 2002; Ranocha et al. 2019 | The first is implicit and keeps the discrete kinetic-energy balance; the others control total entropy. No cold-flow use found | Tools exist (medium) |

**Inference on (f) [ours].** A kinetic-energy-preserving flux makes cell `KE` obey its own balance, so in space alone `E` - `KE`
has no Mach^2 error for linear velocity. The error should return through dissipation and time stepping. WHAM's table supports
the second point: at N = 64 its error falls from 5e-2 to 5e-6 when the Courant number drops tenfold. **Test this before claiming
that a sub-cell correction is necessary.**

### What WHAM reports, for comparison

- *Linear expansion*, N = 64, Mach 104 to 6577: relative L1 internal-energy error 0.05, against 773 to 2527 for three schemes
  that treat averages as points. Those need more than 100 times the resolution to match.
- *Colliding sine wave* with shocks (from Ryu et al. 1993), pressure 1e-10, peak Mach 1.2e4: pre-shock pressure within 25% at
  N = 256. The authors estimate about 45,000 cells for second-order HARM or Athena.
- *Weak points we could attack:* the conversion is blended off when it changes fluid-frame energy density by 5 to 10%, a
  hand-set switch; negative internal energy is tolerated; cost against error is not mapped; no isentropic collapse is run.

## Dual-energy criteria, code by code

`e_cons` = `E` - `KE`; `e_adv` = separately evolved internal energy (or the entropy equivalent).

| Code | Exact criterion | Is total energy conserved? |
|---|---|---|
| Enzo (2014, eq. 44-45) | Pressure uses `e_adv` if e_cons/E < 0.001. `e_adv` is reset to `e_cons` if e_cons / max(E over cell and neighbours) > 0.1 | Yes as published (gravity and expansion aside). Cholla's documentation says cooling runs do overwrite `E` |
| Enzo-E "modern" (docs) | Pressure always uses `e_adv`. Reset to `e_cons` if c_s^2 > eta v^2 and e_cons > e_adv/2 | No: otherwise `E` := `e_adv` + `KE` |
| RAMSES | **Not in the 2001 preprint of Teyssier 2002**, which claims exact conservation and has no switch. Per Villasenor et al. 2021 (eq. 14-15), citing Teyssier 2015: use `e_cons` only if it exceeds 0.5 e_trunc, with e_trunc = rho (dv)^2/2 and dv the velocity difference of neighbouring cells | Not confirmed. The option (`pressure_fix`, off by default) is documented as a hybrid conservative/primitive scheme |
| FLASH (guide, Flash-X docs) | Internal-energy equation if e < eintSwitch * v^2/2. Default 0 (off); 1e-4 suggested | No: `E` is recomputed |
| AREPO (2010, sec. 3.5) | Keep entropy if the largest Riemann-problem Mach number at the faces is < 1.1. Alternative: if thermal < 0.01 x the largest neighbour kinetic energy, *measured in the cell's own frame*, or is small against M g R | No: gives up manifest conservation where active |
| GIZMO (2015, app. D) | Entropy used if thermal < 0.001 (max neighbour KE in own frame + thermal), or < 0.001 x gravitational term | To time-integration error only |
| Athena (2008 paper) | No dual energy; HLLE flux where Roe gives negative states | Yes, with the average-as-point error (measured by WHAM) |
| AthenaK (2026, eq. 33, 39) | Pressure uses `e_adv` if e_cons <= 0.001 E. Reset if e_cons > 1e-4 max(E of neighbours) | Yes: 6e-16 on a uniform-velocity wave at Mach 7.75e7. Remaps do not conserve `E` |
| Castro (docs) | Same form: eta1 for pressure, eta2 for reset, both against e_cons/E; eta3 for reactions | `E` overwrite not mentioned |
| Gadget (2002) | No switch: SPH evolves particle entropy | Yes, jointly with entropy in smooth flow, by construction. Not finite volume |
| Cholla (2017; docs) | Uses `e_cons` if > 0.001 E or > 0.1 max(E of neighbours); 0.035 in the 2021 cosmology paper | No: `E` overwritten |
| GAMER-2 (2018) | Entropy if thermal/kinetic < about 0.01 | No: `E` corrected |
| CosmoMHD (2006 preprint); WENO of Feng et al. 2004 | e_cons/E < 0.008; free parameter 0.001 | No: `E` reset |

**RAMSES already uses our quantity as a threshold.** 0.5 e_trunc is 6 to 24 times rho (du)^2/24, depending on whether dv spans one
cell or two **[ours]**. Villasenor et al. found it too strict: it suppressed shock heating in haloes. Expect that failure mode.

## Sources

**Read in part (the sections used above, in full text)**
- Tchekhovskoy et al. 2007, WHAM, [doi](https://doi.org/10.1111/j.1365-2966.2007.11876.x), [arXiv](https://arxiv.org/abs/0704.2608)
- Khobalatte & Perthame 1994, pp. 119-127, [doi](https://doi.org/10.1090/s0025-5718-1994-1208223-4)
- Waagan 2009, preprint, [doi](https://doi.org/10.1016/j.jcp.2009.08.020)
- McCorquodale & Colella 2011, [doi](https://doi.org/10.2140/camcos.2011.6.1); Felker & Stone 2018, [arXiv](https://arxiv.org/abs/1711.07439)
- Margolin 2009, [doi](https://doi.org/10.1098/rsta.2008.0290) (poor scan); 2018, [doi](https://doi.org/10.1098/rsta.2017.0235); Margolin & Hunter 2018, [doi](https://doi.org/10.1016/j.mechrescom.2017.10.006)
- Semenov et al. 2022, [arXiv](https://arxiv.org/abs/2107.14240); Semenov 2025, [arXiv](https://arxiv.org/abs/2410.23339); Maier et al. 2009, [arXiv](https://arxiv.org/abs/0909.1800)
- Jiang et al. 2026, [arXiv](https://arxiv.org/abs/2609.37859); Kenamond et al. 2021, [doi](https://doi.org/10.1016/j.jcp.2021.110254); DeBar 1974 (poor scan), [report](https://www.osti.gov/biblio/7227630)
- Gouasmi et al. 2018, [arXiv](https://arxiv.org/abs/1801.10132); Derigs et al. 2016, [arXiv](https://arxiv.org/abs/1605.03572); Boscheri et al. 2023, [arXiv](https://arxiv.org/abs/2306.11651); Herbin et al. 2019, [arXiv](https://arxiv.org/abs/1910.03998)
- Codes: Enzo [arXiv](https://arxiv.org/abs/1307.2265), RAMSES preprint [arXiv](https://arxiv.org/abs/astro-ph/0111367), AREPO [arXiv](https://arxiv.org/abs/0901.4107), GIZMO [arXiv](https://arxiv.org/abs/1409.7395), Castro [arXiv](https://arxiv.org/abs/1005.0114), Cholla [2017](https://arxiv.org/abs/1607.01788) and [2021](https://arxiv.org/abs/2009.06652), GAMER-2 [arXiv](https://arxiv.org/abs/1712.07070), CosmoMHD [arXiv](https://arxiv.org/abs/astro-ph/0611863), Feng et al. [arXiv](https://arxiv.org/abs/astro-ph/0403233)

**Searched by keyword only:** Schaal et al. 2015 [arXiv](https://arxiv.org/abs/1506.06140), Hoch 2024 [doi](https://doi.org/10.5802/crmath.619),
Athena [arXiv](https://arxiv.org/abs/0804.0402), Gadget [arXiv](https://arxiv.org/abs/astro-ph/0111016), Trac & Pen 2004, Chandrashekar 2013, Ranocha 2018.
**Abstract or secondary description only:** Subbareddy & Candler 2009, LeFloch et al. 2002, Ranocha et al. 2019 ([arXiv](https://arxiv.org/abs/1905.09129)),
Jameson 2008, Zhang & Shu 2012, Ryu et al. 1993, Bryan et al. 1995, Teyssier 2015. **No source was read cover to cover.**

**Need the user's help (site refused, or no open copy found)**
- Braeunig 2016, [doi](https://doi.org/10.1016/j.jcp.2016.03.008), and Paulin et al. 2019, [doi](https://doi.org/10.1016/j.camwa.2018.06.039). **Highest priority:** abstracts
  describe cutting entropy production in a conservative Lagrange-remap scheme by correction fluxes, and nullifying it in expansions.
- Teyssier 2015, [doi](https://doi.org/10.1146/annurev-astro-082214-122309), and the published Teyssier 2002; Subbareddy & Candler 2009; Bouchut's 2004 book; Berthon 2005.

## Searched for and not found

About 40 searches (general web, SciSpace), following references out of the closest papers. No tool gave a systematic list
of papers citing WHAM, so later work may have been missed.
- Popoviciu, Bhatia-Davis or Jensen bounds used to recover pressure from cell averages: nothing.
- A pressure chosen *inside* an admissible range, such as a clipped transported adiabat: nothing.
- A theorem giving the smallest possible pressure error from cell averages at high Mach number: nothing.
- A one-term sub-cell correction added to a second-order scheme specifically for cold flow: nothing, though WHAM makes it a small step.
- Kinetic-energy-preserving or entropy-conservative fluxes tested on cold, high-Mach isentropic collapse: nothing.

"Not found" is weak evidence. It does not show that an idea is new.
