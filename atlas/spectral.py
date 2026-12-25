"""Dispersion guard and the wave-crossing-a-jump test of docs/PROTOCOL.md (sections 5 and 6) for every reconstruction. usage: spectral.py out.jsonl"""
import sys

from common import write

import jax
import jax.numpy as jnp
import numpy as np

from shocklab.metrics import jump_transfer
from shocklab.problems import WaveJump
from shocklab.schemes import RECON, SCHEMES, default_params, scalar_edge


def growth(scheme, n=256, phases=64):
    """Imaginary part of the modified wavenumber for u_t + u_x = 0, at every resolvable wavenumber."""
    x, k = np.arange(n), np.arange(1, n // 2)
    phi, shift = 2 * np.pi * k / n, np.linspace(0, 2 * np.pi, phases, endpoint=False)
    wave = np.sin(phi[:, None, None] * x + shift[None, :, None])
    edge = np.asarray(scalar_edge(scheme, jnp.asarray(np.concatenate([wave[..., -3:], wave, wave[..., :3]], -1))))[..., :-1]
    mode = np.exp(-1j * phi[:, None, None] * x)
    return phi, ((((edge[..., 1:] - edge[..., :-1]) * mode).sum(-1) / (wave * mode).sum(-1)).mean(-1) / 1j)


def jump(scheme, reduced):
    """Transfer of waves through the jump, at one downstream reduced wavenumber. Lax-Friedrichs splitting with speed 2, SSPRK3."""
    half = round(2 * WaveJump.wavenumbers[1] / reduced)
    n, dx = 2 * half, 2 / half
    faces, x = np.linspace(-2, 2, n + 1), -2 + (np.arange(-3, n + 3) + 0.5) * dx
    volume = RECON[scheme.recon].family != "split"  # finite-volume schemes evolve averages
    c = jnp.asarray(np.where(x < 0, *WaveJump.speeds))
    per_period = int(np.ceil(WaveJump.period * max(WaveJump.speeds) / (WaveJump.max_courant * dx)))
    dt, a = WaveJump.period / per_period, WaveJump.splitting_speed
    # Averaging a sine wave over a cell multiplies it by sinc(k dx / 2).
    damp = np.sinc(WaveJump.wavenumbers[0] * dx / (2 * np.pi)) if volume else 1.0
    inflow = lambda t: 1 + 0.1 * damp * jnp.sin(2 * jnp.pi * (jnp.asarray(x[:3]) - 2 * t))
    params = default_params(scheme)

    def rate(u, t):
        u = jnp.concatenate([inflow(t), u, jnp.repeat(u[-1:], 3)])
        plus, minus = 0.5 * (c + a) * u, 0.5 * (c - a) * u
        F = scalar_edge(scheme, plus, params)[:-1] + scalar_edge(scheme, minus[::-1], params)[::-1][1:]
        return -(F[1:] - F[:-1]) / dx

    def step(u, k):
        t = k * dt
        u1 = u + dt * rate(u, t)
        u2 = 0.75 * u + 0.25 * (u1 + dt * rate(u1, t + dt))
        u = u / 3 + 2 / 3 * (u2 + dt * rate(u2, t + 0.5 * dt))
        return u, u[jnp.array([half - 2, half + 1])]

    start = WaveJump.average(faces, 0.0) if volume else WaveJump.point(x[3:-3], 0.0)
    _, seen = jax.jit(lambda u: jax.lax.scan(step, u, jnp.arange(WaveJump.periods * per_period)))(jnp.asarray(start))
    seen = np.asarray(seen)
    return jump_transfer(dt, seen[:, 0], seen[:, 1], -1.5 * dx, 1.5 * dx, dx if volume else 0.0)


if __name__ == "__main__":
    done = set()
    for scheme in SCHEMES.values():
        if (scheme.recon, scheme.params) in done:
            continue
        done.add((scheme.recon, scheme.params))
        phi, value = growth(scheme)
        at = [int(np.argmin(abs(phi - q))) for q in (0.2, 0.5, 1.0, 1.5)]
        row = {"scheme": scheme.name, "recon": scheme.recon, "guard_max_growth": float(value.imag.max()), "guard_ok": bool(value.imag.max() <= 1e-12),
               "worst_phi": float(phi[value.imag.argmax()]), "phi": [float(phi[i]) for i in at], "damping": [float(value.imag[i]) for i in at], "dispersion": [float(value.real[i] / phi[i] - 1) for i in at],
               "jump": {str(q): jump(scheme, q) for q in WaveJump.downstream_reduced_wavenumbers}}
        write([row], sys.argv[1])
        print(f"{scheme.name:12s} guard {'ok ' if row['guard_ok'] else 'FAIL'} max growth {row['guard_max_growth']:+.1e} at phi {row['worst_phi']:.2f} | jump total error", " ".join(f"{q}: {v['total']:.3f}" for q, v in row["jump"].items()), flush=True)
