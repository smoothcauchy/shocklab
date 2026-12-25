"""Differences between the package solver and second_implementation.py on the same runs.

    PYTHONPATH=src python verification/compare.py runs       # both codes on the same problems
    PYTHONPATH=src python verification/compare.py explain    # which choices cause the PLMDE difference

Only this file imports the package solver, and only to call it: second_implementation.py was written and frozen first.
Both codes start from the same array. The package solver does not report boundary inflow, so "package drift" assumes the
boundary fluxes keep their initial values. Faint numerical tails at the left boundary therefore count as drift: that is the
6e-9 of WENO5 on Shu-Osher at N=200, where the two solutions agree to 3e-15 and ours, with measured inflow, conserves to 4e-15.
"""
import importlib.util
import sys
from math import sqrt

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import second_implementation as second
from numba import njit

from shocklab.march import run
from shocklab.metrics import E1, E_GR, conservation_drift, observed_order
from shocklab.problems import PROBLEMS
from shocklab.schemes import SCHEMES

PACKAGE_NAME = {second.PLMDE: "plm", second.WENO5: "weno5"}


def package(problem, scheme, n, cfl=None, start=None):
    p = PROBLEMS[problem]
    U0 = p.initial(p.faces(n)) if start is None else start
    dx = (p.domain[1] - p.domain[0]) / n
    out = run(jnp.asarray(U0), dx, p.t_end, p.gamma, SCHEMES[PACKAGE_NAME[scheme]], bc=p.bc, cfl=cfl)
    U = np.asarray(out.U)
    assert bool(out.ok) and U.dtype == np.float64 and abs(float(out.t) - p.t_end) < 1e-12 * p.t_end
    ends = [np.array(second.euler_flux(*second.primitive(*U0[:, i], p.gamma), p.gamma)) for i in (0, -1)]
    inflow = (ends[0] - ends[1]) * p.t_end if p.bc == "outflow" else np.zeros(3)
    return U, int(out.steps), conservation_drift(U0, U, dx, inflow)


def runs():
    print("scheme settings in the package:", {k: SCHEMES[k] for k in PACKAGE_NAME.values()})
    print("\n`apart` is E1 between the two density fields and `largest` the largest relative difference in one cell.")
    print("Error: E_GR for Sod and Shu-Osher (muscl reference), E1 for the entropy wave.")
    print(f"{'problem':14}{'scheme':8}{'N':>5}{'second':>12}{'package':>12}{'second/pkg - 1':>16}{'apart':>11}{'largest':>10}"
          f"{'steps':>14}{'package drift':>15}")
    p = PROBLEMS["entropy_wave"]
    for problem, grids in (("sod", second.SOD_N), ("shu_osher", second.SHU_N), ("entropy_wave", (32, 64, 128, 256))):
        for scheme in (second.PLMDE, second.WENO5):
            errors = []
            for n in grids:
                cfl = start = None
                if problem == "sod":
                    error = second.sod_error
                elif problem == "shu_osher":
                    error = lambda rho: E_GR(rho, second.shu_osher_references(n)["muscl"])
                elif scheme == second.PLMDE:
                    error = lambda rho: E1(rho, p.exact(p.faces(n), p.t_end)[0])
                else:
                    x = second.centres(problem, n)
                    cfl, start = 0.6 * (16 / n) ** (2 / 3), second.conserved(p.point(x, 0.0), p.gamma)
                    error = lambda rho: E1(rho, p.point(x, p.t_end)[0])
                A, steps_a, _ = second.solve(problem, scheme, n, cfl, start)
                B, steps_b, drift = package(problem, scheme, n, cfl, start)
                a, b = error(A[0]), error(B[0])
                errors.append((a, b))
                print(f"{problem:14}{second.NAME[scheme]:8}{n:5d}{a:12.3e}{b:12.3e}{100 * (a / b - 1):+15.2f}%"
                      f"{E1(A[0], B[0]):11.1e}{np.max(np.abs(A[0] / B[0] - 1)):10.1e}{f'{steps_a}/{steps_b}':>14}{drift.max():15.1e}")
            if problem == "entropy_wave":
                for name, column in zip(("second", "package"), np.array(errors).T):
                    print(f"{'':14}orders, {name}: " + " ".join(f"{o:.2f}" for o in observed_order(column)))


# ---------------------------------------------------------------- PLMDE with the open choices made differently

@njit
def hllc_flux(rl, ul, pl, rr, ur, pr, gamma):
    """HLLC with pressure-based wave speeds, Toro sections 10.4 to 10.6."""
    cl, cr = sqrt(gamma * pl / rl), sqrt(gamma * pr / rr)
    ps = max(0.0, 0.5 * (pl + pr) - 0.125 * (ur - ul) * (rl + rr) * (cl + cr))
    k = (gamma + 1.0) / (2.0 * gamma)
    SL = ul - cl * (sqrt(1.0 + k * (ps / pl - 1.0)) if ps > pl else 1.0)
    SR = ur + cr * (sqrt(1.0 + k * (ps / pr - 1.0)) if ps > pr else 1.0)
    if SL >= 0.0:
        return second.euler_flux(rl, ul, pl, gamma)
    if SR <= 0.0:
        return second.euler_flux(rr, ur, pr, gamma)
    S = (pr - pl + rl * ul * (SL - ul) - rr * ur * (SR - ur)) / (rl * (SL - ul) - rr * (SR - ur))
    rho, u, p, SK = (rl, ul, pl, SL) if S >= 0.0 else (rr, ur, pr, SR)
    E = p / (gamma - 1.0) + 0.5 * rho * u * u
    star = rho * (SK - u) / (SK - S)
    energy = star * (E / rho + (S - u) * (S + p / (rho * (SK - u))))
    f = second.euler_flux(rho, u, p, gamma)
    return f[0] + SK * (star - rho), f[1] + SK * (star * S - rho * u), f[2] + SK * (energy - E)


def plmde_variant(fastest_reference, hllc):
    """PLMDE fluxes with the reference state moved along the fastest wave towards the face, and/or HLLC.

    Moving the reference state changes only what the waves leaving the face contribute.
    """
    @njit
    def fluxes(q, n, dt_dx, gamma, F):
        G = second.GHOST
        w = np.empty_like(q)
        for i in range(q.shape[0]):
            w[i, 0], w[i, 1], w[i, 2] = second.primitive(q[i, 0], q[i, 1], q[i, 2], gamma)
        edge = np.empty((2, n + 2, 3))  # 0: right face of cells -1..n, 1: left face
        for k in range(n + 2):
            i = k + G - 1
            rho, u, p = w[i]
            c = sqrt(gamma * p / rho)
            d = np.empty(3)
            for v in range(3):
                d[v] = second.colella_slope(w[i - 2, v], w[i - 1, v], w[i, v], w[i + 1, v], w[i + 2, v])
            acoustic, shear = 0.5 * d[2] / (c * c), 0.5 * rho * d[1] / c
            strength = (acoustic - shear, d[0] - d[2] / (c * c), acoustic + shear)
            for face, sign in ((0, 1.0), (1, -1.0)):
                reference = 0.5 * (1.0 - max(sign * u + c, 0.0) * dt_dx) if fastest_reference else 0.0
                edge[face, k] = w[i] + sign * reference * d
                for side, amount in zip((-1.0, 0.0, 1.0), strength):
                    towards = sign * (u + side * c)
                    if towards >= 0.0:
                        s = sign * (0.5 * (1.0 - towards * dt_dx) - reference) * amount
                        edge[face, k] += s * np.array([1.0, side * c / rho, side * side * c * c])
        for k in range(n + 1):
            (rl, ul, pl), (rr, ur, pr) = edge[0, k], edge[1, k + 1]
            if hllc:
                F[k, 0], F[k, 1], F[k, 2] = hllc_flux(rl, ul, pl, rr, ur, pr, gamma)
            else:
                rho, u, p = second.godunov_state(rl, ul, pl, rr, ur, pr, gamma)
                F[k, 0], F[k, 1], F[k, 2] = second.euler_flux(rho, u, p, gamma)

    return fluxes


def explain():
    """Swap the two open choices one at a time. A fresh copy of the frozen module is loaded for each variant."""
    problems = (("sod", second.SOD_N), ("shu_osher", second.SHU_N))
    theirs = {(problem, n): package(problem, second.PLMDE, n)[0] for problem, grids in problems for n in grids}
    print("\nPLMDE with the two open choices swapped. Error is E_GR; `apart` is E1 between it and the package density.")
    print(f"{'reference state':17}{'flux':7}{'problem':11}" + "".join(f"{'error':>12}{'apart':>10}" for _ in range(3)))
    for fastest in (False, True):
        for hllc in (False, True):
            spec = importlib.util.spec_from_file_location("variant", second.__file__)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            module.plmde_fluxes = plmde_variant(fastest, hllc)  # Numba looks this up when it first compiles `march`
            for problem, grids in problems:
                line = f"{'fastest wave' if fastest else 'cell mean':17}{'HLLC' if hllc else 'exact':7}{problem:11}"
                for n in grids:
                    rho = module.solve(problem, second.PLMDE, n)[0][0]
                    error = second.sod_error(rho) if problem == "sod" else E_GR(rho, second.shu_osher_references(n)["muscl"])
                    line += f"{error:12.3e}{E1(rho, theirs[problem, n][0]):10.0e}"
                print(line)
    for problem, _ in problems:
        print(f"{'published (GR04)':24}{problem:11}" + "".join(f"{e:12.3e}{'':10}" for e in second.PUBLISHED[problem, second.PLMDE]))


if __name__ == "__main__":
    sys.stdout.reconfigure(newline="\n")
    {"runs": runs, "explain": explain}[sys.argv[1]]()
