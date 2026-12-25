# Package interface

Fixed so that solver code and its tests can be written independently. Arrays are `(3, n)`: conserved `U = (rho, m, E)`,
primitive `W = (rho, u, p)`. Cell averages everywhere unless a scheme is finite-difference.

## Solver side (JAX, any dtype, never enables x64). Owner: numerics-implementer

```python
# shocklab.euler
cons(W, gamma) -> U        prim(U, gamma) -> W        flux(W, gamma) -> F        max_speed(W, gamma) -> scalar

# shocklab.riemann:  RIEMANN: dict[str, f(WL, WR, gamma) -> F]     names: "llf", "hll", "hllc", "exact"

# shocklab.schemes
@dataclass(frozen=True)
class Scheme: name: str; recon: str; riemann: str; integrator: str; cfl: float; params: tuple | None = None   # static, hashable
SCHEMES: dict[str, Scheme]             # "plm" and "weno5" are required for Stage 1
default_params(scheme) -> jax.Array    # traced continuous parameters, e.g. (th, k4) = (2, 1) for PLM
scalar_edge(scheme, Q, params=None) -> values   # the reconstruction on a scalar: (..., n) cell values, ordered from upwind to downwind, give the
                                                # value at the downwind edge of cells 2 .. n-3, as (..., n - 4). "split" schemes read Q as point values
                                                # of a flux, all others as cell averages. The formula is the same.
# Stage 2 names: plm plm_minmod plm_mc plm_rk2 plm_rk3 plm_llf plm_hll plm_exact ppm84 ppm08 ppm08_rk3 weno5 weno5z teno5 mp5 mpweno5 fv_weno5 fv_weno5z
# Integrators: "trace" (single step), "hancock" (single step for LLF and HLL), "ssprk2", "ssprk3"

# shocklab.march
class Result(NamedTuple): U; t; steps; ok          # ok is False after a NaN, rho <= 0 or p <= 0 (never masked)
run(U0, dx, t_end, gamma, scheme, params=None, bc="outflow", cfl=None, ramp=True) -> Result
    # bc: "outflow" | "periodic" | "reflect".  ramp: first step 0.1 CFL, growing 5% per step (GR04)

# shocklab.bench
time_scheme(problem, scheme, n, dtype, repeats=7) -> dict     # protocol section 3 metadata, compile time separate
append_result(record, path)                                   # one JSON line, append-only
```

## Reference side (NumPy, float64, never imports the solver side). Owner: verifier

```python
# shocklab.exact.riemann
star_state(left, right, gamma) -> (p, u)            # root find in log-pressure; ValueError if a vacuum forms
sample(left, right, gamma, xi) -> W                 # xi = (x - x0)/t
cell_averages(left, right, gamma, faces, x0, t) -> U   # exact averages, cells split at every wave edge

# shocklab.problems
@dataclass(frozen=True)
class Problem: name; gamma; domain; t_end; bc; initial(faces) -> U; exact(faces, t) -> U or None
PROBLEMS: dict[str, Problem]                        # every problem in PROTOCOL.md section 6

# shocklab.metrics
E1(rho, ref)   E_GR(rho, exact_at_centres)   shock_position(...)   conservation_drift(...)   observed_order(errors)
```
