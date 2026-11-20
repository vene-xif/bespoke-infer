#!/usr/bin/env python3
"""gtround.py TRACE.sqlite — decode rounds of an nsys --cuda-graph-trace=graph trace: the verify graphs (one per width,
the five largest > 5 ms) start rounds; per round (verify start .. next verify start) the verify graph's GPU time, other
graphs (drafting), loose kernels, copies, and the time the GPU did nothing (host). Medians per verify graph (width)."""
import sqlite3, sys, statistics, collections
c = sqlite3.connect(sys.argv[1])
G = [(s, e, x) for s, e, x in c.execute("select start, end, graphExecId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE")]
d = collections.defaultdict(list)
for s, e, x in G:
    d[x].append(e - s)
ver = sorted([x for x, v in d.items() if len(v) >= 10 and statistics.median(v) > 5e6], key=lambda x: statistics.median(d[x]))
names = {x: f"T{i + 1}" for i, x in enumerate(ver)}
acts = [(s, e, "graph" if x not in names else "verify") for s, e, x in G]
acts += [(s, e, "kernel") for s, e in c.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL")]
acts += [(s, e, "copy") for s, e in c.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMCPY")]
try:
    acts += [(s, e, "copy") for s, e in c.execute("select start, end from CUPTI_ACTIVITY_KIND_MEMSET")]
except sqlite3.OperationalError:
    pass
acts.sort()
vs = sorted((s, e, x) for s, e, x in G if x in names)
res = collections.defaultdict(lambda: collections.defaultdict(list))
j = 0
for i in range(len(vs) - 1):
    a, b = vs[i][0], vs[i + 1][0]
    if b - a > 200e6:          # a gap between requests, not a round
        continue
    while j < len(acts) and acts[j][1] <= a:
        j += 1
    k, busy, cur_s, cur_e = j, 0, None, None
    parts = collections.Counter()
    while k < len(acts) and acts[k][0] < b:
        s, e, kind = acts[k]
        s, e = max(s, a), min(e, b)
        if e > s:
            parts[kind] += e - s
            if cur_e is None or s > cur_e:
                if cur_e is not None:
                    busy += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        k += 1
    if cur_e is not None:
        busy += cur_e - cur_s
    r = res[names[vs[i][2]]]
    r["round"].append((b - a) / 1e6)
    for kind in ("verify", "graph", "kernel", "copy"):
        r[kind].append(parts[kind] / 1e6)
    r["gpu idle"].append((b - a - busy) / 1e6)
for t in sorted(res):
    r = res[t]
    m = lambda k: statistics.median(r[k])
    print(f"{t} (n={len(r['round'])}): round {m('round'):6.2f} = verify {m('verify'):6.2f} + draft graphs {m('graph'):5.2f} + kernels {m('kernel'):5.2f}"
          f" + copies {m('copy'):5.2f} | GPU idle {m('gpu idle'):5.2f} ms (medians)")
