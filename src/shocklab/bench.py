"""Timing harness following docs/PROTOCOL.md, section 3. Run one timing job at a time on an idle machine."""

import json
import math
import os
import platform
import shutil
import subprocess
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import march
from .schemes import default_params

MAX_BLOCK_STEPS = 200  # steps in one timed block; fewer if the whole run is shorter
MIN_SAMPLE_SECONDS = 1.0  # target length of a repeat, set from one short run, so repeats can be shorter. With 0.2 s, max/min reached 3
MIN_REPEATS, MAX_SPREAD = 7, 1.20  # protocol section 3
PINNED = "--xla_gpu_autotune_level=0"  # without this flag in XLA_FLAGS, the compiled GPU program can differ between processes


@partial(jax.jit, static_argnames=("scheme", "bc", "steps"))
def _block(U0, loops, dx, t_end, gamma, params, cfl, scheme, bc, steps):
    """March `steps` steps from U0, `loops` times over, with the same step function and step control as march.run.

    A leading batch axis on U0 is mapped over, so that many independent runs share each step.
    """

    def march_block(U):
        s = march.initial_state(U, gamma, ramp=True)
        step = lambda s, _: (march.advance(s, dx, t_end, gamma, params, cfl, scheme, bc), None)
        return lax.scan(step, s, None, length=steps)[0].U

    march_all = march_block if U0.ndim == 2 else jax.vmap(march_block)

    def solve(_, previous):
        # Adding 0 * previous makes each pass depend on the last, so the compiler cannot move work out of the loop.
        return march_all(U0 + 0 * previous)

    return lax.fori_loop(0, loops, solve, jnp.zeros_like(U0))


def time_scheme(problem, scheme, n, dtype, repeats=7, batch=None) -> dict:
    """Time one scheme on one problem with n cells, using its default parameters and Courant number.

    With `batch`, that many copies are marched together. step_seconds is then the time per step of the whole batch, and
    ns_per_cell_step is per cell of the whole batch. A GPU spends most of a small single run launching work, so only a large
    batch shows what the arithmetic costs.

    step_seconds is the median over repeats of the time per step inside a compiled block. solve_seconds multiplies it by
    the step count of a full run, so it excludes compilation and data transfer. within_protocol is False if there were
    fewer than 7 repeats, max/min exceeded 1.20, or a GPU run did not pin the compiler (PINNED): do not use such a record.
    """
    dtype = np.dtype(dtype)
    if dtype == np.float64 and not jax.config.jax_enable_x64:
        raise ValueError("float64 timing needs jax_enable_x64, which the caller must set")
    gpu = _gpu_state()  # before this function allocates anything

    faces = np.linspace(*problem.domain, n + 1)
    U0 = jnp.asarray(problem.initial(faces), dtype)
    dx = (problem.domain[1] - problem.domain[0]) / n
    full = march.run(U0, dx, problem.t_end, problem.gamma, scheme, bc=problem.bc)
    total_steps = int(full.steps)
    steps = max(1, min(total_steps, MAX_BLOCK_STEPS))

    if batch is not None:
        U0 = jnp.repeat(U0[None], batch, axis=0)
    params = default_params(scheme)
    traced = [jnp.asarray(v, dtype) for v in (dx, problem.t_end, problem.gamma, params, scheme.cfl)]
    start = time.perf_counter()
    lowered = _block.lower(U0, 1, *traced, scheme=scheme, bc=problem.bc, steps=steps)
    compiled = lowered.compile()
    compile_seconds = time.perf_counter() - start

    def sample(loops):
        start = time.perf_counter()
        compiled(U0, loops, *traced).block_until_ready()
        return time.perf_counter() - start

    sample(1)  # warm up
    loops = max(1, math.ceil(MIN_SAMPLE_SECONDS / sample(1)))
    sample(loops)  # one full-length sample, not recorded, brings the device to its working clock speed
    seconds = np.array([sample(loops) for _ in range(repeats)]) / (loops * steps)
    median, spread = float(np.median(seconds)), float(seconds.max() / seconds.min())
    pinned = jax.devices()[0].platform != "gpu" or PINNED in os.environ.get("XLA_FLAGS", "").split()

    return {
        "problem": problem.name,
        "scheme": scheme.name,
        "recon": scheme.recon,
        "riemann": scheme.riemann,
        "integrator": scheme.integrator,
        "params": np.asarray(params, float).tolist(),
        "cfl": scheme.cfl,
        "n": n,
        "dtype": dtype.name,
        "steps": total_steps,
        "ok": bool(full.ok),
        "step_seconds": median,
        "batch": batch,
        "ns_per_cell_step": median / (n * (batch or 1)) * 1e9,
        "solve_seconds": median * total_steps,
        "max_over_min": spread,
        "repeats": repeats,
        "within_protocol": repeats >= MIN_REPEATS and spread <= MAX_SPREAD and pinned,
        "block_steps": steps,
        "loops": loops,
        "compile_seconds": compile_seconds,
        **_metadata(),
        **gpu,
    }


def append_result(record, path):
    """Append one record as a JSON line. Existing lines are never touched."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, default=lambda v: np.asarray(v).tolist())
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line + "\n")


def _command(*args):
    """Output of a read-only command, or None if it is missing or fails."""
    try:
        done = subprocess.run(args, capture_output=True, text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip()


def _cpu_model():
    """Processor name from /proc/cpuinfo where it exists, otherwise what Python reports."""
    try:
        lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
        return next(line.split(":", 1)[1].strip() for line in lines if line.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def _metadata():
    device = jax.devices()[0]
    here = str(Path(__file__).parent)
    changes = _command("git", "-C", here, "status", "--porcelain")
    return {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _command("git", "-C", here, "rev-parse", "HEAD"),
        "dirty": None if changes is None else bool(changes),
        "jax": jax.__version__,
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "platform": device.platform,
        "device": device.device_kind,
        "os": platform.system(),
        "cpu": _cpu_model(),
        "cpu_threads": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
    }


def _gpu_state():
    """GPU driver and memory in use, from nvidia-smi, or None for each if there is no NVIDIA GPU.

    gpu_memory_used_mib counts every process, including this one. JAX usually reserves most of the GPU on first use, and
    jax_pool_mib is that reservation, so the desktop's share is roughly the difference.
    """
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"
    out = _command(smi, "--query-gpu=driver_version,memory.used", "--format=csv,noheader,nounits")
    driver, used = (v.strip() for v in out.splitlines()[0].split(",")) if out else (None, None)
    stats = jax.devices()[0].memory_stats() or {}
    pool = stats.get("pool_bytes")
    return {
        "driver": driver,
        "gpu_memory_used_mib": None if used is None else int(used),
        "jax_pool_mib": None if pool is None else pool // 2**20,
    }
