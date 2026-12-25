"""Named schemes: a static choice of algorithms plus a traced array of continuous parameters."""

from dataclasses import dataclass
from functools import partial
from typing import Callable, NamedTuple

import jax
import jax.numpy as jnp

from .euler import prim
from .recon import fifth, plm, positivity, ppm, weno
from .riemann import RIEMANN

SPLIT = "lf-split"  # finite-difference flux splitting: the scheme uses no Riemann solver


class Recon(NamedTuple):
    """How a reconstruction is applied.

    family    "primitive"  face states from cell averages of (rho, u, p), with or without characteristic tracing
              "conserved"  face states from cell averages of the conserved variables, in characteristic form
              "split"      finite-difference flux splitting, on point values
    edge      scalar form f(Q, params): value at the right edge of cells 2 to n - 3 of (..., n) values, from upwind data
    """

    family: str
    ghost: int
    defaults: tuple
    apply: Callable
    edge: Callable


def _five_cells(formula, Q, params):
    return formula(*(Q[..., k : Q.shape[-1] - 4 + k] for k in range(5)), *params)


def _primitive(module, defaults, apply, edge):
    return Recon("primitive", module.GHOST, defaults, apply, edge)


def _split(formula, defaults):
    """Finite-difference scheme. Its last parameter multiplies the splitting speed and has no meaning for a scalar edge."""
    edge = lambda Q, params: _five_cells(formula, Q, params[:-1])
    return Recon("split", weno.GHOST, (*defaults, 1.0), partial(weno.face_flux, reconstruct=formula), edge)


def _conserved(formula, defaults):
    edge = lambda Q, params: _five_cells(formula, Q, params)
    return Recon("conserved", weno.GHOST, defaults, partial(weno.face_states, reconstruct=formula), edge)


RECON = {
    "plm": _primitive(plm, plm.DEFAULTS, plm.face_states, lambda Q, params: Q[..., 2:-2] + 0.5 * plm.limited_slopes(Q, params)),
    "ppm84": _primitive(ppm, ppm.DEFAULTS_1984, partial(ppm.face_states, edges=ppm.edges_1984), lambda Q, params: ppm.edges_1984(Q, params)[1]),
    "ppm08": _primitive(ppm, ppm.DEFAULTS_2008, partial(ppm.face_states, edges=ppm.edges_2008), lambda Q, params: ppm.edges_2008(Q, params)[1]),
    "weno5": _split(weno.weno5, weno.DEFAULTS[:1]),
    "weno5z": _split(fifth.weno5z, fifth.Z_DEFAULTS),
    "teno5": _split(fifth.teno5, fifth.TENO_DEFAULTS),
    "mp5": _split(fifth.mp5, fifth.MP_DEFAULTS),
    "mpweno5": _split(fifth.mpweno5, fifth.MPWENO_DEFAULTS),
    "fv-weno5": _conserved(weno.weno5, weno.DEFAULTS[:1]),
    "fv-weno5z": _conserved(fifth.weno5z, fifth.Z_DEFAULTS),
}
_INTEGRATORS = {"primitive": {"trace", "hancock", "ssprk2", "ssprk3"}, "conserved": {"ssprk2", "ssprk3"}, "split": {"ssprk3"}}


@dataclass(frozen=True)
class Scheme:
    """A static algorithm choice. Hashable, so each distinct scheme is compiled once.

    recon       a key of RECON
    riemann     a key of RIEMANN, or "lf-split" for the finite-difference schemes
    integrator  "trace" (one step, time-centred by characteristic tracing), "hancock" (one step, time-centred with all waves, PLM
                only), "ssprk2" or "ssprk3". LLF and HLL are only first order with "trace", so that pair is refused.
    cfl         default Courant number, based on max(|u| + c)
    params      default continuous parameters, if they differ from those of the reconstruction
    """

    name: str
    recon: str
    riemann: str
    integrator: str
    cfl: float
    params: tuple | None = None

    def __post_init__(self):
        if self.recon not in RECON:
            raise ValueError(f"unknown reconstruction {self.recon!r}")
        family = RECON[self.recon].family
        solvers = {SPLIT} if family == "split" else set(RIEMANN)
        if self.riemann not in solvers:
            raise ValueError(f"{self.recon} needs riemann in {sorted(solvers)}, got {self.riemann!r}")
        if self.integrator not in _INTEGRATORS[family]:
            raise ValueError(f"{self.recon} needs integrator in {sorted(_INTEGRATORS[family])}, got {self.integrator!r}")
        if self.integrator == "hancock" and self.recon != "plm":
            raise ValueError("hancock works with plm only")
        if self.integrator == "trace" and self.riemann in ("llf", "hll"):
            raise ValueError(f"{self.riemann} with characteristic tracing is only first order: use hancock")


SCHEMES = {
    s.name: s
    for s in (
        Scheme("plm", "plm", "hllc", "trace", 0.9),
        Scheme("plm_minmod", "plm", "hllc", "trace", 0.9, (1.0, 0.0)),
        Scheme("plm_mc", "plm", "hllc", "trace", 0.9, (2.0, 0.0)),
        Scheme("plm_rk2", "plm", "hllc", "ssprk2", 0.6),
        Scheme("plm_rk3", "plm", "hllc", "ssprk3", 0.6),
        Scheme("plm_llf", "plm", "llf", "hancock", 0.9),
        Scheme("plm_hll", "plm", "hll", "hancock", 0.9),
        Scheme("plm_exact", "plm", "exact", "trace", 0.9),
        Scheme("ppm84", "ppm84", "hllc", "trace", 0.9),
        Scheme("ppm08", "ppm08", "hllc", "trace", 0.9),
        Scheme("ppm08_rk3", "ppm08", "hllc", "ssprk3", 0.6),
        Scheme("weno5", "weno5", SPLIT, "ssprk3", 0.6),
        Scheme("weno5z", "weno5z", SPLIT, "ssprk3", 0.6),
        Scheme("teno5", "teno5", SPLIT, "ssprk3", 0.6),
        Scheme("mp5", "mp5", SPLIT, "ssprk3", 0.6),
        Scheme("mpweno5", "mpweno5", SPLIT, "ssprk3", 0.6),
        Scheme("fv_weno5", "fv-weno5", "hllc", "ssprk3", 0.6),
        Scheme("fv_weno5z", "fv-weno5z", "hllc", "ssprk3", 0.6),
    )
}


def default_params(scheme) -> jax.Array:
    """Default continuous parameters, for example (th, k4) = (2, 1) for PLM and (eps, boost) = (1e-6, 1) for WENO5."""
    return jnp.array(scheme.params or RECON[scheme.recon].defaults)


def ghost_cells(scheme) -> int:
    return RECON[scheme.recon].ghost


def scalar_edge(scheme, Q, params=None):
    """The scheme's reconstruction applied to a scalar: value at the right edge of cells 2 to n - 3 of (..., n) values."""
    params = default_params(scheme) if params is None else params
    return RECON[scheme.recon].edge(Q, jnp.asarray(params, Q.dtype))


def face_flux(scheme, U, dtdx, gamma, params):
    """Numerical flux at the n + 1 faces of n interior cells. U includes ghost_cells(scheme) cells per side."""
    recon = RECON[scheme.recon]
    if recon.family == "primitive":
        if scheme.integrator == "hancock":
            states = recon.apply(prim(U, gamma), dtdx, gamma, params, upwind=False)
        else:
            states = recon.apply(prim(U, gamma), dtdx if scheme.integrator == "trace" else 0, gamma, params)
        return RIEMANN[scheme.riemann](*states, gamma)
    F = recon.apply(U, gamma, params)
    if recon.family == "conserved":
        F = RIEMANN[scheme.riemann](*F, gamma)
    return positivity.limit(F, U, dtdx, gamma)
