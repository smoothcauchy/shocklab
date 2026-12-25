"""Evaluate docs/gates/stage-0-timing-rule.md: max/min at most 1.20 in every session, every pair of the three sessions within LIMIT percent. usage: gate0_rule.py file.jsonl LIMIT"""
import collections, itertools, json, sys
R = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]; void = {r["session"]: r["other_load_percent"] for r in R if r.get("void")}; load = {r["session"]: (r["other_load_percent"], r["other_load_max"]) for r in R if r.get("void") is False}; R = [r for r in R if not r.get("void")]; D = collections.defaultdict(list); bad = 0; limit = float(sys.argv[2])
for r in R: D[r["platform"], r["dtype"], r["scheme"], r["n"]].append(r)
print("| platform | precision | scheme | N | us/step in sessions 1, 2, 3 | largest pair difference | largest max/min | verdict |\n|---|---|---|---|---|---|---|---|")
for k, v in D.items():
    t = [r["step_seconds"]*1e6 for r in v]; d = max(100*(max(a, b)/min(a, b)-1) for a, b in itertools.combinations(t, 2)); m = max(r["max_over_min"] for r in v)
    ok = len(v) == 3 and d <= limit and m <= 1.2 and all(r["ok"] and r.get("within_protocol", True) for r in v); bad += not ok; print("|", " | ".join(map(str, k)), "|", ", ".join(f"{x:.1f}" for x in t), f"| {d:.1f}% | {m:.2f} | {'pass' if ok else '**FAIL**'} |")
print(f"\n{len(D)} cases, {bad} failed. Commits {sorted({r['commit'][:7] for r in R})}, dirty {any(r['dirty'] for r in R)}, {R[0]['device']}, driver {R[0]['driver']}, {R[0]['cpu']}, {R[0]['cpu_threads']} threads")
if load: print("Load of other programs in the counted sessions, average and largest sample in %:", load, "| void sessions, not counted:", void or "none")
sys.exit(bad > 0)
