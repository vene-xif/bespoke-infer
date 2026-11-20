#!/usr/bin/env python3
"""nonmoe.py TRACE.sqlite ENGINE [TOP] — the non-MoE part of each layer (from the previous layer's combine to this
layer's route, within one verify graph) by window rows T: mean interval per layer, and the kernels in it (µs per layer,
all streams). Per-row slopes compare across engines even though node tracing inflates absolute times."""
import sqlite3, sys, collections
f, eng = sys.argv[1], sys.argv[2]
top = int(sys.argv[3]) if len(sys.argv) > 3 else 12
M = {"bespoke": (("route_topk", "route_warp"), ("gg_combine_rows",)), "strata": (("route_multi", "route"), ("combine_k10",))}[eng]
isn = lambda n, p: any(n == x or n.startswith(x) for x in p)
c = sqlite3.connect(f)
K = c.execute("select k.start, k.end, k.streamId, s.value, k.gridX, k.gridY from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
# MoE spans in order: (route idx, combine idx, rows)
spans = []
i = 0
while i < len(K):
    b = K[i]
    if not isn(b[3], M[0]):
        i += 1; continue
    j = i + 1
    while j < len(K) and not (isn(K[j][3], M[1]) and K[j][2] == b[2]):
        if isn(K[j][3], M[0]) and K[j][2] == b[2]: break
        j += 1
    if j >= len(K) or not isn(K[j][3], M[1]):
        i += 1; continue
    rows = K[j][4] // 10 if eng == "bespoke" else K[j][5]
    spans.append((i, j, rows))
    i = j + 1
gap = collections.defaultdict(list)
kern = collections.defaultdict(lambda: collections.Counter())
for (pi, pj, pr), (ci, cj, cr) in zip(spans, spans[1:]):
    t0, t1 = K[pj][1], K[ci][0]
    if pr != cr or t1 - t0 > 2e6 or t1 <= t0:   # another graph / window between them
        continue
    gap[cr].append(t1 - t0)
    for k in K[pj + 1:ci]:
        kern[cr][k[3]] += min(k[1], t1) - max(k[0], t0)
print(f"{eng}: non-MoE interval per layer (combine -> next route) by window rows")
for T in sorted(gap):
    v = gap[T]; n = len(v)
    print(f"  T{T}: {n} layers, mean {sum(v)/n/1e3:.1f} µs, median {sorted(v)[n//2]/1e3:.1f} µs; kernels (µs/layer, all streams):")
    print("     " + ", ".join(f"{k[:26]} {d/n/1e3:.1f}" for k, d in kern[T].most_common(top)))
