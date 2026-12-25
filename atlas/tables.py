"""Builds every table of the 1D atlas from the raw records. usage: tables.py errors.jsonl timing.jsonl spectral.jsonl > atlas.md
Several files of one kind are separated by commas. With "-" for the timing file, only the tables that need no runtimes are built.

Rules, fixed before the data were taken, with one later change that is marked:
1. Courant number. Each scheme gets one for all problems. A Courant number is out if it fails on any case that another one survives. Of the
   rest, take the one with the lowest geometric-mean work (steps x cells) to reach errors that all of them reach, in float64.
   Changed after the first sweep: the search went up to 1.0 only, and all 18 schemes chose 1.0, the end of the range. It now goes up
   to 2.0 for every scheme, so that the end of the range decides nothing.
2. Time to error. Runtime is steps x time per step (median of three sessions). For each problem the targets are the errors of `plm` at
   N = 200, 400 and 800. Log(time) is interpolated against log(error) where the error first falls below the target. Never extrapolated.
3. Verdict against `plm`. "faster" or "slower" only if the ratio is beyond 1.10 at every target that both reach, under both error
   measures, under every reference, and for single runs and batches alike. Anything else is "undecided". A scheme that does not reach a
   target on the grids used has no ratio there.
"""
import collections
import sys

import numpy as np
from common import CFLS, CLASSES, GRIDS, grids, read, references

from shocklab.metrics import E1
from shocklab.schemes import SCHEMES

TIE, BASE, LEVELS = 1.10, "plm", {"smooth": (50, 100, 200)}
PROBLEMS = [k for ks in CLASSES.values() for k in ks]
MODES, METRICS = ("batch", "single"), ("E1", "E_GR")


def levels(problem):
    return LEVELS["smooth"] if problem in CLASSES["smooth"] else (200, 400, 800)


def first_crossing(errors, cost, target):
    """Cost at which the error first falls to the target, or None if the grids used do not bracket it."""
    e, c = np.log(errors), np.log(cost)
    for i in range(len(e) - 1):
        if e[i] >= np.log(target) >= e[i + 1] and e[i] > e[i + 1]:
            return float(np.exp(c[i] + (np.log(target) - e[i]) / (e[i + 1] - e[i]) * (c[i + 1] - c[i])))
    return None


def geomean(v):
    return float(np.exp(np.mean(np.log(v)))) if len(v) else None


class Atlas:
    def __init__(self, errors, timing):
        self.rows = {}
        for r in errors:
            key = r["scheme"], r["problem"], r["n"], r["cfl"], r["dtype"]
            assert key not in self.rows, f"duplicate {key}"
            self.rows[key] = r
        steps = collections.defaultdict(dict)
        for r in timing:
            if r.get("void"):  # disturbed by other programs, see verification/quiet.py
                continue
            steps[r["platform"], r["dtype"], r["scheme"], r["n"], r["batch"]][r["session"]] = r["step_seconds"], r["max_over_min"]
        self.time = {k: float(np.median([t for t, _ in v.values()])) for k, v in steps.items()}
        self.sessions = steps
        self.cfl = {s: self.choose_cfl(s) for s in SCHEMES}

    def curve(self, scheme, problem, cfl, dtype="float64"):
        """Rows on every grid where the run finished."""
        rows = [self.rows.get((scheme, problem, n, cfl, dtype)) for n in grids(problem)]
        return [r for r in rows if r and r["ok"]]

    def choose_cfl(self, scheme):
        ok = {c: {(p, n) for p in PROBLEMS for n in grids(p) if self.rows[scheme, p, n, c, "float64"]["ok"]} for c in CFLS}
        most = set().union(*ok.values())
        stable = [c for c in CFLS if ok[c] == most]
        if not stable:
            stable = [max(CFLS, key=lambda c: len(ok[c]))]
        score = {c: [] for c in stable}
        for p in PROBLEMS:
            curves = {c: self.curve(scheme, p, c) for c in stable}
            if min(map(len, curves.values())) < 2:
                continue
            high = min(max(r["E1"][0] for r in v) for v in curves.values())
            low = max(min(r["E1"][0] for r in v) for v in curves.values())
            if not low < high:
                continue
            for target in np.geomspace(high, low, 5)[1:-1]:
                work = {c: first_crossing([r["E1"][0] for r in v], [r["steps"] * r["n"] for r in v], target) for c, v in curves.items()}
                if None not in work.values():
                    for c in stable:
                        score[c].append(work[c])
        return min(stable, key=lambda c: geomean(score[c])), stable, {c: geomean(v) for c, v in score.items()}

    def step_seconds(self, scheme, n, mode, dtype, platform="gpu"):
        timed = "plm" if SCHEMES[scheme].params is not None else scheme
        points = {k[3]: v for k, v in self.time.items() if k[:3] == (platform, dtype, timed) and (k[4] is None) == (mode == "single")}
        if mode == "batch":
            (cells, seconds), = points.items()
            batch = next(k[4] for k in self.time if k[4])
            return seconds / (cells * batch) * n
        sizes = sorted(points)
        return float(np.exp(np.interp(np.log(n), np.log(sizes), np.log([points[s] for s in sizes]))))

    def seconds_to(self, scheme, problem, target, metric, ref, mode, dtype="float64"):
        rows = self.curve(scheme, problem, self.cfl[scheme][0], dtype)
        cost = [r["steps"] * self.step_seconds(scheme, r["n"], mode, dtype) for r in rows]
        return first_crossing([r[metric][ref] for r in rows], cost, target) if len(rows) > 1 else None

    def ratios(self, scheme, problem, metric, mode, dtype="float64"):
        """Time relative to `plm` at every target and reference. None where either does not reach the target."""
        out = []
        for level in levels(problem):
            base = self.rows[BASE, problem, level, self.cfl[BASE][0], dtype]
            for ref in range(len(base.get(metric, ()))):
                t = [self.seconds_to(s, problem, base[metric][ref], metric, ref, mode, dtype) for s in (scheme, BASE)]
                out.append(t[0] / t[1] if None not in t else None)
        return out

    def verdict(self, scheme, problem, dtype="float64"):
        r = [v for m in METRICS for mode in MODES for v in self.ratios(scheme, problem, m, mode, dtype) if v is not None]
        if not r:
            return "no overlap"
        return "faster" if max(r) < 1 / TIE else "slower" if min(r) > TIE else "undecided"


def table(head, rows):
    print("| " + " | ".join(head) + " |\n|" + "---|" * len(head))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r) + " |")
    print()


def show(v, form="{:.2f}"):
    return "-" if v is None else form.format(v)


if __name__ == "__main__":
    errors, timing, spectral = ([] if p == "-" else [r for q in p.split(",") for r in read(q)] for p in sys.argv[1:4])
    a = Atlas(errors, timing)
    print("# 1D atlas: tables\n\nGenerated by `atlas/tables.py`, whose header states the rules. Do not edit.\n")

    print("## Courant number chosen for each scheme\n")
    table(["scheme", "chosen", "stable on everything any Courant number survives", "work relative to the chosen one"],
          [[s, c, ", ".join(map(str, stable)), ", ".join(f"{k}: {v / score[c]:.2f}" for k, v in score.items())] for s, (c, stable, score) in a.cfl.items()])

    if timing:
        print("## Cost per step on the GPU\n\nBatch: nanoseconds per cell and step, 512 runs of 1024 cells. Single: microseconds per step. Spread: largest over smallest session.\n")
    for dtype in ("float32", "float64") if timing else ():
        rows = []
        for s in (s for s in SCHEMES if SCHEMES[s].params is None):
            keys = sorted((k for k in a.time if k[:3] == ("gpu", dtype, s)), key=lambda k: (k[4] is None, k[3]))
            t = [a.time[k] for k in keys]
            v = [[x for x, _ in a.sessions[k].values()] for k in keys]
            rows.append([s, f"{t[0] / (keys[0][3] * keys[0][4]) * 1e9:.3f}", *(f"{x * 1e6:.1f}" for x in t[1:]), f"{max(max(x) / min(x) for x in v):.2f}", f"{max(m for k in keys for _, m in a.sessions[k].values()):.2f}", min(map(len, v))])
        print(f"### {dtype}\n")
        table(["scheme", "batch, ns per cell", *(f"single N={k[3]}, us" for k in keys[1:]), "spread", "max/min in a session", "sessions"], rows)

    for metric in METRICS:
        print(f"## Density error {metric} at N = 400 (smooth: 100), float64, chosen Courant number\n\nWhere there is no exact solution, the first of two references.\n")
        table(["scheme", *PROBLEMS], [[s, *(show((a.rows[s, p, 100 if p in CLASSES["smooth"] else 400, a.cfl[s][0], "float64"].get(metric) or [None])[0], "{:.2e}") for p in PROBLEMS)] for s in SCHEMES])

    for dtype in ("float64", "float32") if timing else ():
        print(f"## Verdict against `plm`, {dtype}\n\nBeyond 1.10 at every target, under both error measures, all references, single and batch. Otherwise undecided.\n")
        table(["scheme", *PROBLEMS], [[s, *(a.verdict(s, p, dtype) for p in PROBLEMS)] for s in SCHEMES if s != BASE])
        for mode in MODES:
            for metric in METRICS:
                print(f"### Time relative to `plm` to reach its error at N = 200 / 400 / 800 (smooth: 50 / 100 / 200): {mode}, {metric}, {dtype}\n")
                table(["scheme", *PROBLEMS], [[s, *(" / ".join(show(v) for v in (r[::2] if p in CLASSES["structure"] else r)) for p in PROBLEMS for r in [a.ratios(s, p, metric, mode, dtype)])] for s in SCHEMES if s != BASE])

    print("## Are the reference solutions good enough?\n\nWhere there is no exact solution: smallest E1 of any scheme at its chosen Courant number, over the difference between the two references. The protocol asks for 5.\n")
    good = {(p, n): min(a.rows[s, p, n, a.cfl[s][0], "float64"]["E1"][0] for s in SCHEMES) / E1(*(x for x, _ in references(p, n))) for p in CLASSES["structure"] for n in grids(p)}
    table(["problem", *map(str, GRIDS)], [[p, *(f"{good[p, n]:.1f}" + ("" if good[p, n] >= 5 else " **too low**") for n in GRIDS)] for p in CLASSES["structure"]])

    print("## Observed order of E1 between successive grids, float64\n")
    table(["scheme", *PROBLEMS], [[s, *(" ".join(f"{np.log2(x['E1'][0] / y['E1'][0]):.1f}" for x, y in zip(c, c[1:])) for p in PROBLEMS for c in [a.curve(s, p, a.cfl[s][0])])] for s in SCHEMES])

    print("## Every failure\n\nA run fails if density or pressure stops being positive or finite. Grids are listed for each Courant number.\n")
    bad = collections.defaultdict(lambda: collections.defaultdict(list))
    for (s, p, n, c, d), r in a.rows.items():
        if not r["ok"]:
            bad[s, p, d][c].append(n)
    table(["scheme", "problem", "precision", "Courant number: grids"], [[*k, "; ".join(f"{c}: {', '.join(map(str, v))}" for c, v in sorted(cs.items()))] for k, cs in bad.items()])

    print("## Dispersion guard and waves crossing a jump\n\nDamping and phase-speed error at reduced wavenumbers 0.2, 0.5, 1.0, 1.5. Jump: total transfer error at 0.2, 0.5, 0.8.\n")
    table(["scheme", "guard", "largest growth", "damping", "phase-speed error", "jump"], [[r["scheme"], "ok" if r["guard_ok"] else "**FAILS**", f"{r['guard_max_growth']:+.1e} at {r['worst_phi']:.2f}",
          ", ".join(f"{v:+.1e}" for v in r["damping"]), ", ".join(f"{v:+.1e}" for v in r["dispersion"]), ", ".join(f"{v['total']:.3f}" for v in r["jump"].values())] for r in spectral])
