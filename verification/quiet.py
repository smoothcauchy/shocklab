"""Runs timing jobs only while the PC is quiet, and voids those that were disturbed (docs/PROTOCOL.md, section 3). For WSL.

usage: quiet.py jobs.jsonl out.jsonl [--limit 5] [--hours 12] [--window 60]
jobs.jsonl has one job per line: {"name": "rule5-gpu1", "cmd": ["verification/gate0.py", "{session}", "{out}", "256,4096,16384"]}. Each is a Python script.

Load of other programs, in percent of all logical processors = processor time of every Windows process except System and the WSL machine, plus what WSL uses beyond the
job itself. Work that Windows does in the System process or in interrupts is left out: most of it is done for the benchmark, about 11% of the PC for a small GPU case, against
about 3% for all other programs on a quiet desktop. The first version of this script counted it and voided every session. So a program that works mostly inside Windows is undercounted.

- A job starts only when that load has averaged less than the limit over the last `window` seconds. A finished job that was not disturbed serves as that check.
- If the load averages more than the limit while the job runs, the job is void, whatever its timings say, and is run again. Nothing here looks at the timings.
- Void records are kept, marked "void": true. After `hours` the script stops, and what is missing stays missing.
"""
import argparse
import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"


class Load(threading.Thread):
    """Samples the load every `every` seconds, through other_load.ps1."""

    def __init__(self, every=10):
        super().__init__(daemon=True)
        self.samples, self.every = [], every  # (time, other, wsl, system, whole)

    def run(self):
        folder = tempfile.mkdtemp(prefix="quiet_")
        atexit.register(shutil.rmtree, folder, ignore_errors=True)  # without this file the sampler ends itself
        alive = Path(folder) / "alive"
        alive.touch()
        windows = lambda path: subprocess.run(["wslpath", "-w", str(path)], capture_output=True, text=True, check=True).stdout.strip()
        script = windows(Path(__file__).with_name("other_load.ps1"))
        cmd = [POWERSHELL, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script, "-Seconds", str(self.every), "-Alive", windows(alive)]
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, errors="ignore")
        for line in p.stdout:
            if line.startswith("load "):
                self.samples.append((time.time(), *map(float, line.split()[1:])))
                alive.touch()

    def between(self, start, end):
        """Samples whose whole interval lies between two times."""
        return [v[1:] for v in self.samples if start + self.every <= v[0] <= end]


def average(samples, column):
    return sum(v[column] for v in samples) / len(samples)


def run_job(job, load):
    """Run one job in its own process. Returns its records and the loads measured meanwhile."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "out.jsonl"
        cmd = [sys.executable, *(a.format(session=job["name"], out=out) for a in job["cmd"])]
        start = time.time()
        child = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        error = child.stderr.read()
        _, status, used = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        end = time.time()
        if child.returncode:
            raise SystemExit(f"{job['name']} failed: {error.strip().splitlines()[-1:]}")
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    seen = load.between(start, end)
    own = 100 * (used.ru_utime + used.ru_stime) / (end - start) / os.cpu_count()
    if len(seen) < 0.7 * (end - start) / load.every - 2 or not seen:
        return rows, {"other_load_percent": float("inf"), "own_load_percent": own}  # samples are missing, so nothing is known: treat as disturbed
    return rows, {
        "other_load_percent": average(seen, 0) + max(0, average(seen, 1) - own),
        "other_load_max": max(v[0] + max(0, v[1] - own) for v in seen),
        "own_load_percent": own,
        "system_load_percent": average(seen, 2),
        "whole_load_percent": average(seen, 3),
    }


def main():
    a = argparse.ArgumentParser()
    a.add_argument("jobs"), a.add_argument("out")
    a.add_argument("--limit", type=float, default=5), a.add_argument("--hours", type=float, default=12), a.add_argument("--window", type=float, default=60)
    a = a.parse_args()
    say = lambda *v: print(time.strftime("%H:%M:%S"), *v, flush=True)
    load, deadline, told = Load(), time.time() + 3600 * a.hours, 0
    load.start()
    quiet = False
    for job in [json.loads(line) for line in Path(a.jobs).read_text(encoding="utf-8").splitlines() if line.strip()]:
        attempt, valid = 0, False
        while not valid:
            waiting_since = time.time()
            while not quiet:
                time.sleep(load.every)
                now = time.time()
                seen = load.between(now - a.window - load.every, now) if now - waiting_since >= a.window + load.every else []
                other = average(seen, 0) + average(seen, 1) if seen else 0  # nothing of ours runs, so all of WSL is other load
                quiet = len(seen) >= 0.7 * a.window / load.every and other < a.limit
                if now > deadline:
                    raise SystemExit(f"stopped after {a.hours:g} hours, before {job['name']}: no quiet period")
                if seen and not quiet and now - told > 1800:
                    say(f"waiting: other programs use {other:.1f}% of the processor, limit {a.limit:g}%")
                    told = now
            attempt += 1
            rows, loads = run_job(job, load)
            valid = quiet = loads["other_load_percent"] <= a.limit
            loads = {k: round(v, 1) for k, v in loads.items()}
            label = job["name"] if valid else f"{job['name']}-void{attempt}"
            with open(a.out, "a", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(r | {"session": label, "void": not valid} | loads) + "\n" for r in rows)
            say(f"{label}: {len(rows)} records,", ", ".join(f"{k.replace('_load', '').replace('_percent', '')} {v}" for k, v in loads.items()), "" if valid else "VOID, will repeat")


if __name__ == "__main__":
    main()
