"""Runs timing jobs only while the PC is quiet, and voids those that were disturbed (docs/PROTOCOL.md, section 3). For WSL.

usage: quiet.py jobs.jsonl out.jsonl [--limit 5] [--hours 12] [--window 60]
jobs.jsonl has one job per line: {"name": "rule5-gpu1", "cmd": ["verification/gate0.py", "{session}", "{out}", "256,4096,16384"]}. Each is a Python script.

Load of other programs = processor load of the whole PC, from the Windows counter, minus the processor time of the job itself, both in percent of all logical
processors. The counter includes work done inside WSL. Overhead that Windows spends on the job's behalf counts as other load, which errs on the strict side.

- A job starts only when that load has averaged less than the limit over the last `window` seconds. A finished job that was not disturbed serves as that check.
- If the load averages more than the limit while the job runs, the job is void, whatever its timings say, and is run again. Nothing here looks at the timings.
- Void records are kept, marked "void": true. After `hours` the script stops, and what is missing stays missing.
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

TYPEPERF = "/mnt/c/Windows/System32/typeperf.exe"


class Load(threading.Thread):
    """Samples the processor load of the whole PC every `every` seconds."""

    def __init__(self, every=5):
        super().__init__(daemon=True)
        self.samples, self.every = [], every  # (time, percent)

    def run(self):
        p = subprocess.Popen([TYPEPERF, r"\Processor(_Total)\% Processor Time", "-si", str(self.every)], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, text=True, errors="ignore")
        for line in p.stdout:
            parts = line.strip().strip('"').split('","')
            if len(parts) == 2 and parts[0][:1].isdigit():
                self.samples.append((time.time(), float(parts[1])))

    def between(self, start, end):
        return [v for t, v in self.samples if start < t <= end]


def run_job(job, load):
    """Run one job in its own process. Returns its records and the load of other programs: average, and largest single sample."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "out.jsonl"
        cmd = [sys.executable, *(a.format(session=job["name"], out=out) for a in job["cmd"])]
        start = time.time()
        child = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        error = child.stderr.read()
        _, status, used = os.wait4(child.pid, 0)
        child.returncode = os.waitstatus_to_exitcode(status)
        end = time.time()
        time.sleep(load.every + 1)  # let the last sample arrive
        if child.returncode:
            raise SystemExit(f"{job['name']} failed: {error.strip().splitlines()[-1:]}")
        rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    seen = load.between(start, end)
    own = 100 * (used.ru_utime + used.ru_stime) / (end - start) / os.cpu_count()
    if len(seen) < 0.7 * (end - start) / load.every - 1:
        return rows, float("inf"), float("inf"), own  # the monitor missed samples, so nothing is known: treat as disturbed
    return rows, sum(seen) / max(1, len(seen)) - own, max(seen, default=float("inf")) - own, own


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
                seen = load.between(now - a.window, now) if now - waiting_since >= a.window else []
                quiet = len(seen) >= 0.7 * a.window / load.every and sum(seen) / len(seen) < a.limit
                if now > deadline:
                    raise SystemExit(f"stopped after {a.hours:g} hours, before {job['name']}: no quiet period")
                if seen and not quiet and now - told > 1800:
                    say(f"waiting: other programs use {sum(seen) / len(seen):.0f}% of the processor, limit {a.limit:g}%")
                    told = now
            attempt += 1
            rows, average, largest, own = run_job(job, load)
            valid = quiet = average <= a.limit
            label = job["name"] if valid else f"{job['name']}-void{attempt}"
            with open(a.out, "a", encoding="utf-8", newline="\n") as f:
                f.writelines(json.dumps(r | {"session": label, "void": not valid, "other_load_percent": round(average, 1), "other_load_max": round(largest, 1)}) + "\n" for r in rows)
            say(f"{label}: {len(rows)} records, other programs {average:.1f}% on average, {largest:.0f}% at most, own {own:.1f}%", "" if valid else "VOID, will repeat")


if __name__ == "__main__":
    main()
