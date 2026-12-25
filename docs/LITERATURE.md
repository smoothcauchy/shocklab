# Literature review

Compiled 2026-12-24. Bibliographic details of journal papers were checked against Crossref unless marked †.

**How deeply each source was read:** [R] relevant sections read in full text; [S] full text skimmed or searched;
[A] abstract or summary only; [C] known only because another source cites it. Treat [A] and [C] entries as leads. Read them
before relying on them.

## What this means for the project

| Idea | State of the field | Our opening |
|---|---|---|
| Error against runtime on shocked problems | Done in 2004, rarely since. The closest paper (2019) maps cost only for smooth waves | **Open, and useful even if every other idea fails** |
| Curing adiabat errors in conservative schemes | Cause and a conservative cure known since 2007 (WHAM), with an error that still grows as pressure falls | **Promising**: an exact, switch-free version. See `research/interval/` |
| Learning or tuning limiters | Crowded: at least six groups | Weak, unless judged on runtime and held-out problems |
| Extreme expansions | Unsolved in general, with strong partial solutions | Open but hard |
| Differentiable compressible solver in JAX | Several exist | None. This is a tool, not a contribution |

## 1. Measuring accuracy on shocked problems

- **Greenough & Rider 2004** [R], JCP 196:259, [doi](https://doi.org/10.1016/j.jcp.2003.11.002),
  [open report](https://digital.library.unt.edu/ark:/67531/metadc1407685/). PLMDE had about half WENO5's error on Sod, at
  about one sixth of the cost. WENO5 won only on fine-grid Shu-Osher at equal N. This is the Stage 1 target.
- **Zhao, Sun, Memmolo & Pirozzoli 2019** [R, in full], JCP 376:924, [doi](https://doi.org/10.1016/j.jcp.2018.10.013), open
  access. **The closest prior work to our atlas.** It measures two things separately:
  - *Propagation error* of single sine waves in smooth flow, turned into a map of cost against error from the CPU time per
    point and step.
  - *Shock-capturing error*, from a scalar model in which waves cross a jump in wave speed. The model has an exact solution.

  **It never relates cost to error at shocks.** The authors stress that their cost map assumes smooth solutions, and their
  one Euler test is judged from plots. That is exactly our opening. What we take from it:
  - Every scheme is first order behind a shock, yet the errors differ widely between schemes.
  - WENO5 with monotonicity-preserving bounds (MPWENO5) had among the lowest shock errors for well-resolved waves. It was
    missing from our scheme list.
  - Superbee is weakly anti-diffusive. The same test exposes an over-sharpened tuned limiter (`EVIDENCE.md`, item 11).
  - Their warning applies to us too: no finite set of tests fully characterises a nonlinear scheme.
- **Earlier work it builds on** [C]: cost-against-error maps by Colonius & Lele 2004,
  [doi](https://doi.org/10.1016/j.paerosci.2004.09.001), and Pirozzoli 2007, [doi](https://doi.org/10.1016/j.jcp.2006.08.006);
  the wave-and-jump model of Casper & Carpenter 1998, [doi](https://doi.org/10.1137/s1064827595294101); convergence behind
  shocks by Engquist & Sjögreen 1998, [doi](https://doi.org/10.1137/s0036142997317584); post-shock oscillations by Arora &
  Roe 1997, [doi](https://doi.org/10.1006/jcph.1996.5534). Our time-to-error formula follows the same scaling as these maps,
  so it is not new.
- **Rider & Kamm 2006** [A], [doi](https://doi.org/10.1007/3-540-31801-1_56). Asks whether higher order pays off for shocks.
- **Motheau & Wakefield 2020** [A], CAMCoS 15:1, [arXiv](https://arxiv.org/abs/1902.06665). Second-order Godunov with PPM
  matched a fourth-order finite-volume WENO at lower cost.
- **Banks, Aslam & Rider 2008** [A], JCP 227:6985, [doi](https://doi.org/10.1016/j.jcp.2008.04.002). Contacts converge
  below first order. **Banks & Aslam 2013**† [A]: Richardson extrapolation misestimates rates at contacts.
- **Chu, Kovyrkina, Kurganov & Ostapenko 2023** [A], [doi](https://doi.org/10.1002/num.23053), and earlier papers by
  Kovyrkina and Ostapenko. Formally high-order limited schemes lose accuracy *behind* shocks, which is why we measure by region.
- **Liska & Wendroff 2003** [A], [doi](https://doi.org/10.1137/s1064827502402120), and **Pan, Li & Xu 2017** [A],
  [doi](https://doi.org/10.4208/nmtma.2017.0018). Sources of test problems.
- **Rider's blog** [R]: [practical accuracy](http://bill-rider.com/2025/06/15/practical-application-accuracy-is-essential/),
  [open problems](http://bill-rider.com/2026/08/25/lets-try-some-new-things/),
  [Sod survey](http://bill-rider.com/2026/07/21/lets-talk-about-sods-shock-tube/). He reports that about 1 in 20 shock-tube
  papers computes an error, from an AI-assisted survey that he spot-checked.

## 2. Adiabats: conservation against entropy

Full check with exact criteria per code: [NOVELTY_ADIABATS.md](NOVELTY_ADIABATS.md). In short:

- **WHAM: Tchekhovskoy, McKinney & Narayan 2007** [R], [arXiv](https://arxiv.org/abs/0704.2608). **The baseline to beat.** Derives the
  sub-cell term rho (du)^2/24, shows the error grows with Mach number squared, and removes it by converting averages to point
  values in a fifth-order scheme that conserves total energy. **So the sub-cell correction in `EVIDENCE.md` item 8 is not new.** It keeps a
  hand-set switch near shocks and still has an error that grows as pressure falls.
- **Semenov 2025** [R], [arXiv](https://arxiv.org/abs/2410.23339). Stores total minus kinetic minus adiabatic energy as decaying turbulent energy.
  The closest relative of our energy budget, with a different purpose and with the stored energy still exerting pressure.
- **Bryan et al. 1995** [A], [doi](https://doi.org/10.1016/0010-4655(94)00191-4), and **Enzo 2014** [R],
  [doi](https://doi.org/10.1088/0067-0049/211/2/19). The dual-energy method: a second thermal variable and a fixed threshold. As published it does
  not overwrite total energy. Several other codes do, and lose conservation.
- **Teyssier 2002** (RAMSES) [A], [doi](https://doi.org/10.1051/0004-6361:20011817). A truncation-error criterion for that switch is usually
  credited to RAMSES, but it is not in the preprint of this paper.
- **Khobalatte & Perthame 1994, Waagan 2009** [R]. Conservative reconstructions that already carry the sub-cell term, for positivity.
- **McCorquodale & Colella 2011** [R], [doi](https://doi.org/10.2140/camcos.2011.6.1). Contains the term implicitly.
- **Trac & Pen 2004** [A], [doi](https://doi.org/10.1016/j.newast.2004.02.002). A moving frame removes bulk motion but not velocity gradients.
- **Rider's challenge** [R]: [both priorities at once](http://bill-rider.com/2026/03/04/a-methods-challenge-worthy-of-being-called-world-class/).
  He names kinetic energy as the core of the problem and suggests carrying a "bank" of the discrepancy.

**Not found in the search:** choosing the thermal energy inside a range bounded by sub-cell motion (`research/interval/`), or a formal
impossibility result. Medium confidence: papers citing WHAM could not be traced systematically.

## 3. Extreme expansions

- **Tang & Liu 2006** [A], JCP 218:451, [doi](https://doi.org/10.1016/j.jcp.2006.03.035). Conservative schemes give wrong
  shock positions at large pressure ratios.
- **Li & Wang 2017** [R, numerical section], JCP 343:340, [arXiv](https://arxiv.org/abs/1702.02515). First-order and MUSCL
  schemes still show large errors at 10^4:1 on 10,000 cells. Their nonlinear generalized Riemann problem (GRP) solver,
  which includes entropy variation, copes with 300. Judged from plots, without error norms. **The baseline to beat.**
- **Shkoller 2026** [A], [arXiv 2603.22084](https://doi.org/10.48550/arxiv.2603.22084). Reaches near machine precision by
  finding the wave packet and solving for its middle state. One-dimensional, and it relies on constant states around the
  waves, so our tests must include flows without that structure.
- **Gryn, Frolova & Charakhch'yan 2013** [A], [doi](https://doi.org/10.1134/s0965542513110055). Conservative at shocks,
  isentropic in rarefactions. Works, but gives up energy conservation in the fan.
- **Cocchi, Saurel & Loraud 1998** [A], [doi](https://doi.org/10.1007/s001930050105), and **Einfeldt et al. 1991** [A],
  [doi](https://doi.org/10.1016/0021-9991(91)90211-3). Earlier low-density work.
- **Positivity:** Zhang & Shu 2010 [A], [doi](https://doi.org/10.1016/j.jcp.2010.08.016); Hu, Adams & Shu 2013 [A],
  [doi](https://doi.org/10.1016/j.jcp.2013.01.024). Our WENO5 needs one of these.

## 4. Learned and tuned schemes

- **Huang, Sebastian & Viswanathan 2026** [S], Phys. Fluids 38, [arXiv](https://arxiv.org/abs/2503.09625). A neural blend
  of minmod and superbee trained through a differentiable solver. For Burgers' equation it simply learned superbee.
  Compared at equal N; runtime cost was not found in the sections read.
- **Nguyen-Fotiadis et al. 2022** [A], [doi](https://doi.org/10.1063/5.0102939); **Schwarz et al. 2023** (reinforcement
  learning) [A], [doi](https://doi.org/10.1002/pamm.202200207); **Kleinpeter & Shotorban 2026** (KAN limiters)† [A];
  **Stevens & Colonius 2020** [A], [doi](https://doi.org/10.1007/s00162-020-00531-1); **Bezgin et al. 2022** (WENO3-NN)
  [A], [doi](https://doi.org/10.1016/j.jcp.2021.110920); **Feng et al. 2024** (Bayesian optimisation of TENO5) [A],
  [doi](https://doi.org/10.1016/j.jcp.2024.113088).
- **McGreivy & Hakim 2024** [A], Nat. Mach. Intell. 6:1256, [doi](https://doi.org/10.1038/s42256-024-00897-5). Of papers
  claiming machine learning beats a standard solver on fluid PDEs, 79% used a weak baseline. **The reason our protocol
  requires the best hand-made scheme as baseline.**
- **Automated discovery with language models** is starting to appear for PDE solvers (for example AutoNumerics, 2026† [A]).
  None found for shock-capturing schemes.

## 5. Differentiating through shocks

- **Giles & Ulbrich 2010**, parts 1 and 2 [A], [doi](https://doi.org/10.1137/080727464),
  [doi](https://doi.org/10.1137/09078078x). Derivatives with respect to *physical inputs* converge only if the scheme
  smears shocks over enough cells.
- **Schäfer 2026** [S], [arXiv](https://arxiv.org/abs/2608.09759). Limiters cause spurious sensitivities.
- **astronomix 2026** [S], [arXiv](https://arxiv.org/abs/2607.18176). Checks gradients against analytic ones and reports
  exploding gradients on long runs.

**Why this matters less here.** We differentiate a discrete error with respect to scheme parameters at fixed N, so the
discrete gradient is the right one. The probe confirmed this for two parameters.

## 6. Time-step control

- Rider suggests rejecting a step that proves unstable, and says nobody does it. That is only partly true. **Ranocha et al.
  2023** [A], [doi](https://doi.org/10.1007/s42967-023-00264-y), and **Hörnell & Lötstedt 2001** [A],
  [doi](https://doi.org/10.1002/cnm.423), use error-based step control for compressible flow, and `astronomix` retries
  steps that lose positivity.
- **Guermond & Popov 2016** [A], [doi](https://doi.org/10.1016/j.jcp.2016.05.054), and **Toro et al. 2020** [A],
  [doi](https://doi.org/10.1016/j.compfluid.2020.104640). Guaranteed bounds on wave speeds.

## 7. A rival approach: removing shock capturing

**Information geometric regularization (IGR)** replaces shocks with smooth profiles and needs no limiter.
[Original](https://arxiv.org/abs/2308.14127) [A], [finite volume, 2026](https://arxiv.org/abs/2604.06546) [R, results],
[large-scale runs](https://arxiv.org/abs/2505.07392) [A]. The finite-volume paper shows shock tubes as profile plots, and
no error table or runtime comparison was found in the sections read. IGR needs smoothed initial data there. **Measuring it
under our protocol would be new.**

## 8. Schemes to implement (all [A], from the papers and not from GPL code)

Colella 1985 [doi](https://doi.org/10.1137/0906009) · PPM, Colella & Woodward 1984
[doi](https://doi.org/10.1016/0021-9991(84)90143-8) · PPM extrema limiter, Colella & Sekora 2008
[doi](https://doi.org/10.1016/j.jcp.2008.03.034) · MP5, Suresh & Huynh 1997
[doi](https://doi.org/10.1006/jcph.1997.5745) · WENO-JS, Jiang & Shu 1996 [doi](https://doi.org/10.1006/jcph.1996.0130) ·
WENO-Z, Borges et al. 2008 [doi](https://doi.org/10.1016/j.jcp.2007.11.038) · MPWENO5, Balsara & Shu 2000 [C]
[doi](https://doi.org/10.1006/jcph.2000.6443) · TENO, Fu et al. 2016
[doi](https://doi.org/10.1016/j.jcp.2015.10.037) · Hybrids, Rider et al. 2007
[doi](https://doi.org/10.1016/j.jcp.2007.02.023) · GRP, Ben-Artzi et al. 2006
[doi](https://doi.org/10.1016/j.jcp.2006.01.044) · Blast wave, Woodward & Colella 1984
[doi](https://doi.org/10.1016/0021-9991(84)90142-6) · Sod 1978 [doi](https://doi.org/10.1016/0021-9991(78)90023-2) ·
Shu & Osher 1989 [doi](https://doi.org/10.1016/0021-9991(89)90222-2)

## Limits of this review

- Searches ran on SciSpace, arXiv and general web search. OpenAlex and Semantic Scholar refused requests, so there was no
  systematic citation tracing.
- Most entries are [A]. Novelty claims need a fresh, targeted search at the stage where they are made.
