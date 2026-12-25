"""Named schemes: a static choice of algorithms plus a traced array of continuous parameters."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from .euler import prim
from .recon import plm, positivity, weno
from .riemann import RIEMANN

_RECON = {"plm": plm, "weno5": weno}
SPLIT = "lf-split"  # finite-difference flux splitting: the scheme uses no Riemann solver


@dataclass(frozen=True)
class Scheme:
    """A static algorithm choice. Hashable, so each distinct scheme is compiled once.

    recon       "plm" or "weno5"
    riemann     a key of RIEMANN for "plm"; "lf-split" for "weno5"
    integrator  "trace" (one step, time-centred by characteristic tracing) or "ssprk3"
    cfl         default Courant number, based on max(|u| + c)
    """

    name: str
    recon: str
    riemann: str
    integrator: str
    cfl: float

    def __post_init__(self):
        if self.recon not in _RECON:
            raise ValueError(f"unknown reconstruction {self.recon!r}")
        solvers = {SPLIT} if self.recon == "weno5" else set(RIEMANN)
        if self.riemann not in solvers:
            raise ValueError(f"{self.recon} needs riemann in {sorted(solvers)}, got {self.riemann!r}")
        integrators = {"ssprk3"} if self.recon == "weno5" else {"trace", "ssprk3"}
        if self.integrator not in integrators:
            raise ValueError(f"{self.recon} needs integrator in {sorted(integrators)}, got {self.integrator!r}")


SCHEMES = {
    s.name: s
    for s in (
        Scheme("plm", "plm", "hllc", "trace", 0.9),
        Scheme("weno5", "weno5", SPLIT, "ssprk3", 0.6),
    )
}


def default_params(scheme) -> jax.Array:
    """Default continuous parameters: (th, k4) = (2, 1) for PLM, (eps, boost) = (1e-6, 1) for WENO5."""
    return jnp.array(_RECON[scheme.recon].DEFAULTS)


def ghost_cells(scheme) -> int:
    return _RECON[scheme.recon].GHOST


def face_flux(scheme, U, dtdx, gamma, params):
    """Numerical flux at the n + 1 faces of n interior cells. U includes ghost_cells(scheme) cells per side."""
    if scheme.recon == "plm":
        trace = dtdx if scheme.integrator == "trace" else 0
        return RIEMANN[scheme.riemann](*plm.face_states(prim(U, gamma), trace, gamma, params), gamma)
    return positivity.limit(weno.face_flux(U, gamma, params), U, dtdx, gamma)
