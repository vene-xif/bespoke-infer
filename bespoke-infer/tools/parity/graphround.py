#!/usr/bin/env python3
"""graphround.py DIR POINT — decode rounds from an nsys --cuda-graph-trace=graph capture (depth.sh NSYS=graph): per graph
exec (by the graph's duration class), launches per round and mean ms; the GPU's busy time (graphs + loose kernels +
copies, union) and idle time per round; the largest idle gaps and what ran right before / after them."""
import collections, json, sqlite3, sys

d, pt = sys.argv[1], sys.argv[2]
x = json.load(open(f"{d}/points.json"))[pt]
ms = x["predicted_ms"]; rounds = x["predicted_n"] - x["draft_n_accepted"]
c = sqlite3.connect(f"{d}/{pt}.sqlite")
names = dict(c.execute("SELECT id, value FROM StringIds"))
g = [("graph%d" % ge, a, b) for a, b, ge in c.execute("SELECT start, end, graphExecId FROM CUPTI_ACTIVITY_KIND_GRAPH_TRACE")]
k = [(names.get(n, str(n)), a, b) for a, b, n in c.execute("SELECT start, end, shortName FROM CUPTI_ACTIVITY_KIND_KERNEL")]
m = [("memcpy", a, b) for a, b in c.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY")]
ev = sorted(g + k + m, key=lambda e: e[1])
t1 = max(e[2] for e in ev); t0 = t1 - ms * 1e6
ev = [e for e in ev if e[1] >= t0]
per = collections.defaultdict(lambda: [0, 0.0])
for n, a, b in ev:
    if n.startswith("graph") or n == "memcpy":
        per[n][0] += 1; per[n][1] += b - a
print(f"{d} {pt}: {rounds} rounds, {ms / rounds:.2f} ms/round")
for n, (cnt, tot) in sorted(per.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"  {n:12s} {cnt / rounds:5.2f}/round  mean {tot / cnt / 1e6:7.3f} ms  {tot / rounds / 1e6:6.2f} ms/round")
loose = sum(b - a for n, a, b in ev if not n.startswith("graph") and n != "memcpy")
print(f"  loose kernels {loose / rounds / 1e6:.2f} ms/round")
busy = 0; cs, ce = ev[0][1], ev[0][2]; gaps = []
prev = ev[0]
for e in ev[1:]:
    if e[1] > ce:
        busy += ce - cs; gaps.append((e[1] - ce, prev[0], e[0])); cs, ce = e[1], e[2]
    else:
        ce = max(ce, e[2])
    if e[2] >= ce: prev = e
busy += ce - cs
print(f"  GPU busy {busy / rounds / 1e6:.2f} ms/round, idle {(ms * 1e6 - busy) / rounds / 1e6:.2f} ms/round")
agg = collections.defaultdict(lambda: [0, 0.0])
for gap, a, b in gaps:
    if gap > 20e3:
        agg[(a, b)][0] += 1; agg[(a, b)][1] += gap
print("  idle gaps > 20 µs by (before → after):")
for (a, b), (cnt, tot) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:12]:
    print(f"    {a:24s} → {b:24s} {cnt / rounds:5.2f}/round  mean {tot / cnt / 1e3:7.1f} µs  {tot / rounds / 1e6:5.2f} ms/round")
