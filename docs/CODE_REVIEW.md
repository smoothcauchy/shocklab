# Review of existing codes

Ten public repositories were cloned on 2026-12-24. Their core numerics and tests were read, not every file, and none
was run. Findings are tied to the commits listed.

## Conclusion

**Write a small core of our own.** We found no error-against-runtime results on discontinuous problems in any of them. The closest
candidate to extend, `astronomix`, fixes its limiter as a compile-time integer, offers piecewise-linear reconstruction
only in its finite-volume solver, and pins an older JAX. It is about 120,000 lines, mostly physics we do not need.

Use the others to cross-check results and as a source of lessons.

## Licences decide what can be reused

| Code | Commit | Licence | May we copy code? |
|---|---|---|---|
| [astronomix](https://github.com/leo1200/astronomix) | f5639bd | MIT | Yes, with notice |
| [ExactPack](https://github.com/lanl/ExactPack) | 9bacc47 | BSD-3 | Yes, with notice |
| [pyro2](https://github.com/python-hydro/pyro2) | adaf5c5 | BSD-3 | Yes, with notice |
| [JathenAX](https://github.com/dfielding14/JathenAX) | da5c2e8 | BSD-3 | Yes, with notice |
| [diffhydro](https://github.com/bhorowitz/DiffHydro_public) | 9e2fdf5 | MIT | Yes, with notice |
| [JAX_shock_capturing](https://github.com/siroceans/JAX_shock_capturing) | 41149b9 | MIT | Yes, with notice |
| [JAX-Fluids](https://github.com/tumaer/JAXFLUIDS) | 8b9c26b | **GPL-3.0-only** | **No** |
| [JAX-FVM](https://github.com/guigzair/jax_fvm) | e5f68a9 | **GPLv3** (stated in the README; no licence file) | **No** |
| [finitevolume-jax](https://github.com/pmocz/finitevolume-jax) | 8e79187 | **GPL** | **No** |
| [JAXFoam](https://github.com/SNJSchepers/JAXFoam) | da870a8 | **GPL** | **No** |

GPL codes may be *run* for comparison. Implement schemes from the papers, not from GPL source.

## What each one offers

**astronomix** (v0.6.6). The most mature of the group, with 73 test files.
- Its finite-volume limiter is chosen by a Python `if` on an integer (`_reconstruction.py:187`), so each choice triggers a
  recompile and its parameters can be neither differentiated nor batched.
- Its paper's error-against-runtime study uses a smooth Alfven wave. Its Sod test only checks that mean error is below
  0.01, which is several times looser than the errors our probe measured at the same 200 cells.
- It can already redo a time step at half size (`step_retry`), triggered by negative or non-finite states and in forward
  runs only. So step rejection exists, though not as the stability check Rider describes.
- Two lessons worth taking: derivatives of WENO weights can overflow to NaN in float32
  (`test_ad_tangent_safety.py`), and limiter kinks need a defined derivative, or gradients depend on rounding
  (`_reconstruction.py:115`).

**JAX-Fluids** (67,000 lines). The widest choice of schemes: WENO3 to WENO9, TENO5 to TENO8, MUSCL3, neural WENO3, eight
Riemann solvers. It has an exact Riemann solver that samples points. The public repository has no tests
directory. Useful as an external check on our WENO and TENO.

**ExactPack.** Exact solutions for Riemann, Noh, Sedov, uniform collapse (`noh2`) and more.
- Its Riemann solver returns point samples, not the cell averages we need. Its bisection uses SciPy's default absolute
  tolerance, so relative accuracy degrades at very low pressures. We need our own solver, checked against this one.
- No Kidder solution was found, despite the test problem being well known.

**pyro2.** A clear teaching code with 2D compressible solvers. A good independent check for Stage 4.

**JathenAX.** A compact port of AthenaK's isothermal solver with PPM4. A good model of a small, readable code.

**JAX-FVM.** 2D triangular meshes, MUSCL with Roe, Rusanov or entropy-conservative flux. No automated tests were found.

**diffhydro.** Only four Python files were present at this commit, so the solver could not be reviewed.

**finitevolume-jax, JAX_shock_capturing.** Single-purpose demonstrations. Neither computes errors.

**JAXFoam.** A laminar, OpenFOAM-style solver with one pressure correction per step. Not relevant to shocks.

## Design rules taken from this review

1. Continuous scheme parameters are traced arrays, so one compilation serves a whole sweep. Only the choice of algorithm
   is static.
2. Exact solutions live in a separate float64 NumPy module that never imports solver code. Root finding is in
   log-pressure.
3. No file assumes global double precision. Tests run in both precisions.
4. Every nonsmooth function has a documented derivative at its kinks and guarded denominators.
5. Test tolerances sit near the expected error, not at a round number.
6. Every run writes enough metadata to be repeated.
