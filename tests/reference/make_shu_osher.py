"""Builds shu_osher.npz: two fine-grid densities for the Shu-Osher problem of docs/PROTOCOL.md, from different scheme families.

    python tests/reference/make_shu_osher.py muscl 25600 part_muscl.npy
    python tests/reference/make_shu_osher.py weno 25600 part_weno.npy
    python tests/reference/make_shu_osher.py join part_muscl.npy part_weno.npy

Written from the papers, independently of src/shocklab. It shares only the initial cell averages, from shocklab.problems.
- muscl: MUSCL-Hancock (Toro, chapter 14), van Leer's MC limiter on characteristic differences, HLLC flux, CFL 0.8.
- weno: finite-volume WENO5 (Jiang & Shu 1996 weights) on characteristic variables, Rusanov flux, SSPRK3, CFL 0.6.
Only [-4.25, 2.75] is computed. The slowest wave behind the initial shock moves right at 0.69 and the shock ends near 2.4, so
the solution outside is still the initial state.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
GAMMA, T_END, COARSE = 1.4, 1.8, 3200
HERE = Path(__file__).parent


def prim(U):
    u = U[1] / U[0]
    return jnp.stack([U[0], u, (GAMMA - 1) * (U[2] - 0.5 * U[1] * u)])


def cons(W):
    return jnp.stack([W[0], W[0] * W[1], W[2] / (GAMMA - 1) + 0.5 * W[0] * W[1] ** 2])


def flux(W):
    m = W[0] * W[1]
    return jnp.stack([m, m * W[1] + W[2], W[1] * (GAMMA / (GAMMA - 1) * W[2] + 0.5 * m * W[1])])


def sound(W):
    return jnp.sqrt(GAMMA * W[2] / W[0])


def pad(U, n):
    return jnp.concatenate([jnp.repeat(U[:, :1], n, 1), U, jnp.repeat(U[:, -1:], n, 1)], 1)


def hold_ends(change):
    """No wave reaches the three cells at either end, so the exact solution there is the initial state."""
    return change.at[:, :3].set(0.0).at[:, -3:].set(0.0)


def hllc(L, R):
    aL, aR = sound(L), sound(R)
    SL, SR = jnp.minimum(L[1] - aL, R[1] - aR), jnp.maximum(L[1] + aL, R[1] + aR)
    qL, qR = L[0] * (SL - L[1]), R[0] * (SR - R[1])
    S = (R[2] - L[2] + L[1] * qL - R[1] * qR) / (qL - qR)

    def star(W, SK, q):
        U = cons(W)
        rho = q / (SK - S)
        energy = rho * (U[2] / W[0] + (S - W[1]) * (S + W[2] / q))
        return flux(W) + SK * (jnp.stack([rho, rho * S, energy]) - U)

    inner = jnp.where(S > 0, star(L, SL, qL), star(R, SR, qR))
    return jnp.where(SL > 0, flux(L), jnp.where(SR < 0, flux(R), inner))


def rusanov(L, R):
    s = jnp.maximum(jnp.abs(L[1]) + sound(L), jnp.abs(R[1]) + sound(R))
    return 0.5 * (flux(L) + flux(R)) - 0.5 * s * (cons(R) - cons(L))


def to_char(dW, rho, a):
    """Characteristic amplitudes of a primitive difference."""
    dr, du, dp = dW
    return jnp.stack([0.5 * (dp / (rho * a) - du), dr - dp / a**2, 0.5 * (dp / (rho * a) + du)])


def from_char(c, rho, a):
    return jnp.stack([rho / a * (c[0] + c[2]) + c[1], c[2] - c[0], rho * a * (c[0] + c[2])])


def muscl_step(U, dt, dx):
    W = prim(pad(U, 2))
    d = W[:, 1:] - W[:, :-1]
    M = W[:, 1:-1]
    a = sound(M)
    l, r = to_char(d[:, :-1], M[0], a), to_char(d[:, 1:], M[0], a)
    mc = jnp.minimum(0.5 * jnp.abs(l + r), 2 * jnp.minimum(jnp.abs(l), jnp.abs(r)))
    s = from_char(jnp.where(l * r > 0, jnp.sign(l) * mc, 0.0), M[0], a)
    rate = jnp.stack([M[1] * s[0] + M[0] * s[1], M[1] * s[1] + s[2] / M[0], M[1] * s[2] + GAMMA * M[2] * s[1]])
    half = M - 0.5 * dt / dx * rate
    F = hllc((half + 0.5 * s)[:, :-1], (half - 0.5 * s)[:, 1:])
    return U - dt / dx * hold_ends(F[:, 1:] - F[:, :-1])


def weno5(a, b, c, d, e):
    """Face value to the right of the middle cell c, from five cell averages."""
    s0 = 13 / 12 * (a - 2 * b + c) ** 2 + 0.25 * (a - 4 * b + 3 * c) ** 2
    s1 = 13 / 12 * (b - 2 * c + d) ** 2 + 0.25 * (b - d) ** 2
    s2 = 13 / 12 * (c - 2 * d + e) ** 2 + 0.25 * (3 * c - 4 * d + e) ** 2
    w0, w1, w2 = 0.1 / (1e-6 + s0) ** 2, 0.6 / (1e-6 + s1) ** 2, 0.3 / (1e-6 + s2) ** 2
    q = w0 * (2 * a - 7 * b + 11 * c) + w1 * (-b + 5 * c + 2 * d) + w2 * (2 * c + 5 * d - e)
    return q / (6 * (w0 + w1 + w2))


def weno_rhs(U, dx):
    P = pad(U, 3)
    A = 0.5 * (P[:, 2:-3] + P[:, 3:-2])  # state at every face, used only for the eigenvectors
    u = A[1] / A[0]
    H = GAMMA * A[2] / A[0] - 0.5 * (GAMMA - 1) * u * u
    a = jnp.sqrt((GAMMA - 1) * (H - 0.5 * u * u))
    b = (GAMMA - 1) / a**2

    def to(V):
        k = b * (0.5 * u * u * V[0] - u * V[1] + V[2])
        s = (V[1] - u * V[0]) / a
        return jnp.stack([0.5 * (k - s), V[0] - k, 0.5 * (k + s)])

    n = P.shape[1]
    c = [to(P[:, i : n - 5 + i]) for i in range(6)]
    back = lambda c: jnp.stack([c.sum(0), (u - a) * c[0] + u * c[1] + (u + a) * c[2], (H - u * a) * c[0] + 0.5 * u * u * c[1] + (H + u * a) * c[2]])
    F = rusanov(prim(back(weno5(*c[:5]))), prim(back(weno5(*c[:0:-1]))))
    return -hold_ends(F[:, 1:] - F[:, :-1]) / dx


def weno_step(U, dt, dx):
    a = U + dt * weno_rhs(U, dx)
    b = 0.75 * U + 0.25 * (a + dt * weno_rhs(a, dx))
    return U / 3 + 2 / 3 * (b + dt * weno_rhs(b, dx))


def solve(step, cfl, n):
    from shocklab.problems import PROBLEMS

    faces = np.linspace(-5, 5, n + 1)
    start = PROBLEMS["shu_osher"].initial(faces)
    lo, hi = round(n * 0.075), round(n * 0.775)
    dx = 10 / n

    @jax.jit
    def advance(U, t):
        def body(carry, _):
            U, t, k = carry
            W = prim(U)
            dt = jnp.minimum(cfl * dx / jnp.max(jnp.abs(W[1]) + sound(W)) * jnp.minimum(1.0, 0.1 * 1.05**k), T_END - t)
            return (jnp.where(dt > 0, step(U, dt, dx), U), t + dt, k + 1), None

        return jax.lax.scan(body, (U, *t), None, length=500)[0]

    U, t, k = jnp.asarray(start[:, lo:hi]), 0.0, 0
    while t < T_END * (1 - 1e-13):
        U, t, k = advance(U, (t, k))
    out = start.copy()
    out[:, lo:hi] = np.asarray(U)
    return out


def E_GR(a, b):
    return np.mean(np.abs(a - b) / b)


if __name__ == "__main__":
    if sys.argv[1] == "join":
        muscl, weno = (np.load(f)[0].reshape(COARSE, -1).mean(1) for f in sys.argv[2:4])
        for n in (200, 400, 800, 1600, 3200):
            print(f"N={n}: mutual difference {E_GR(muscl.reshape(n, -1).mean(1), weno.reshape(n, -1).mean(1)):.2e}")
        np.savez_compressed(HERE / "shu_osher.npz", muscl=muscl, weno=weno)
    else:
        scheme, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
        np.save(out, solve(*{"muscl": (muscl_step, 0.8), "weno": (weno_step, 0.6)}[scheme], n))
