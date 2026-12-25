"""Evaluate gate0.py output against the protocol: max/min at most 1.20 in each session, sessions within 10%. usage: gate0_table.py file.jsonl"""
import collections, json, sys
R = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]; D = collections.defaultdict(dict); bad = 0
old = []
for r in R:
    k = D[r["platform"], r["dtype"], r["scheme"], r["n"]]
    if r["session"][-1] in k: old.append(k[r["session"][-1]])
    k[r["session"][-1]] = r
t = lambda k, s="1": D[k][s]["step_seconds"]*1e6
print("| platform | precision | scheme | N | us/step, session 1 | session 2 | difference | max/min | verdict |\n|---|---|---|---|---|---|---|---|---|")
for k, v in D.items():
    d = 100*(t(k, "2")/t(k)-1); m = max(v[s]["max_over_min"] for s in "12"); ok = abs(d) <= 10 and m <= 1.2 and all(v[s]["ok"] for s in "12"); bad += not ok
    print("|", " | ".join(map(str, k)), f"| {t(k):.1f} | {t(k, '2'):.1f} | {d:+.1f}% | {m:.2f} | {'pass' if ok else 'FAIL'} |")
print(f"\n{len(D)} cases, {bad} outside the limits. Commit {R[0]['commit'][:7]}, dirty: {any(r['dirty'] for r in R)}, {R[0]['device']}, driver {R[0]['driver']}, JAX {R[0]['jax']}")
if old: print(f"Superseded rows, from sessions repeated under the protocol: {len(old)}. Of these, outside max/min 1.20:", [f'{r["session"]} {r["dtype"]} {r["scheme"]} N={r["n"]} {r["max_over_min"]:.2f}' for r in old if r["max_over_min"] > 1.2])
g = [k for k in D if k[0] == "gpu"]
print("GPU float64/float32 time:", {f"{k[2]} {k[3]}": round(t(k)/t((k[0], "float32")+k[2:]), 1) for k in g if k[1] == "float64"})
print("GPU WENO5/PLM cost per unit of simulated time:", {f"{k[1]} {k[3]}": round(1.5*t(k)/t(k[:2]+("plm", k[3])), 1) for k in g if k[2] == "weno5"})
