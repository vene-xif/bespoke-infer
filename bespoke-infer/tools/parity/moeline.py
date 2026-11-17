#!/usr/bin/env python3
"""moeline.py TRACE.sqlite ENGINE ROWS STAGED(0|1) — the typical timeline of one MoE layer class (window rows, staged
or not; see moespan.py): per kernel (in order of first start), how often per layer, stream (M = the route kernel's
stream), mean start and end offset from the route kernel's start, mean duration. Spans above the class median x 1.5
are left out (tails reported separately by moespan)."""
import sqlite3, sys, collections, bisect, statistics
f, eng, want_rows, want_staged = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4] == "1"
M = {"bespoke": dict(begin=("route_topk",), end=("gg_combine_rows",), staged=("gq_stage_part", "moe_stage", "gq_fetch_full")),
     "strata": dict(begin=("route_multi", "route"), end=("combine_k10",), staged=("fetch_blobs_kernel",))}[eng]
isn = lambda n, p: any(n == x or n.startswith(x) for x in p)
c = sqlite3.connect(f)
K = c.execute("select k.start, k.end, k.streamId, s.value, k.gridX, k.gridY from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
starts = [k[0] for k in K]
spans = []
i = 0
while i < len(K):
    b = K[i]
    if not isn(b[3], M["begin"]):
        i += 1; continue
    j = i + 1
    while j < len(K) and not (isn(K[j][3], M["end"]) and K[j][2] == b[2]):
        if isn(K[j][3], M["begin"]) and K[j][2] == b[2]: break
        j += 1
    if j >= len(K) or not isn(K[j][3], M["end"]):
        i += 1; continue
    t0, t1 = b[0], K[j][1]
    inside = [k for k in K[i:bisect.bisect_right(starts, t1)] if t0 <= k[0] <= t1]
    staged = any(isn(k[3], M["staged"]) and k[1] - k[0] > 10e3 for k in inside)
    rows = b[4] if eng == "bespoke" else K[j][5]
    if rows == want_rows and staged == want_staged:
        spans.append((t1 - t0, b[2], t0, inside))
    i = j + 1
med = statistics.median(s[0] for s in spans)
keep = [s for s in spans if s[0] <= 1.5 * med]
print(f"{eng} rows {want_rows} {'staged' if want_staged else 'unstaged'}: {len(spans)} layers, median {med/1e3:.1f} µs, "
      f"{len(keep)} kept (mean {sum(s[0] for s in keep)/len(keep)/1e3:.1f} µs)")
acc = collections.OrderedDict()
for _, ms, t0, inside in keep:
    seen = collections.Counter()
    for k in inside:
        key = (k[3], "M" if k[2] == ms else "S%d" % k[2], seen[(k[3], k[2])])
        seen[(k[3], k[2])] += 1
        a = acc.setdefault(key, [0, 0.0, 0.0])
        a[0] += 1; a[1] += k[0] - t0; a[2] += k[1] - t0
n = len(keep)
rowsout = sorted(acc.items(), key=lambda kv: kv[1][1] / kv[1][0])
print(f"  {'kernel':36s} {'strm':5s} {'per lay':>7s} {'start':>7s} {'end':>7s} {'dur':>6s}")
for (name, st, occ), (cnt, s0, s1) in rowsout:
    if cnt < 0.2 * n: continue
    print(f"  {name[:36]:36s} {st:5s} {cnt/n:7.2f} {s0/cnt/1e3:7.1f} {s1/cnt/1e3:7.1f} {(s1-s0)/cnt/1e3:6.1f}")
