#!/usr/bin/env python3
"""moetail.py TRACE.sqlite ENGINE ROUNDS — where the long MoE layers' time goes: per (staged, rows) class, layers above
1.5 x the class median vs the rest: count per round, the excess µs per round, and per kernel the mean µs per layer in
slow vs normal layers (kernels sorted by the difference)."""
import sqlite3, sys, collections, bisect, statistics
f, eng, rounds = sys.argv[1], sys.argv[2], float(sys.argv[3])
M = {"bespoke": dict(begin=("route_topk",), end=("gg_combine_rows",), staged=("gq_stage_part", "moe_stage")),
     "strata": dict(begin=("route_multi", "route"), end=("combine_k10",), staged=("fetch_blobs_kernel",))}[eng]
isn = lambda n, p: any(n == x or n.startswith(x) for x in p)
c = sqlite3.connect(f)
K = c.execute("select k.start, k.end, k.streamId, s.value, k.gridX, k.gridY from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
starts = [k[0] for k in K]
cls = collections.defaultdict(list)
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
    kd = collections.Counter()
    for k in inside: kd[k[3]] += min(k[1], t1) - k[0]
    cls[(staged, rows)].append((t1 - t0, kd))
    i = j + 1
tot = 0
for key in sorted(cls):
    v = cls[key]
    med = statistics.median(s for s, _ in v)
    slow = [x for x in v if x[0] > 1.5 * med]; norm = [x for x in v if x[0] <= 1.5 * med]
    excess = sum(s - med for s, _ in slow) / rounds / 1e3
    tot += excess
    print(f"{'staged' if key[0] else 'unstaged'} rows {key[1]}: {len(v)/rounds:.2f}/round, median {med/1e3:.0f} µs, slow {len(slow)/rounds:.2f}/round "
          f"(mean {sum(s for s,_ in slow)/max(len(slow),1)/1e3:.0f} µs), excess {excess:.2f} ms/round")
    if len(slow) < 0.05 * rounds: continue
    names = set().union(*[set(kd) for _, kd in v])
    diff = []
    for n in names:
        a = sum(kd[n] for _, kd in slow) / len(slow) / 1e3
        b = sum(kd[n] for _, kd in norm) / max(len(norm), 1) / 1e3
        diff.append((a - b, n, a, b))
    for d, n, a, b in sorted(diff, reverse=True)[:5]:
        print(f"    {n[:34]:34s} slow {a:7.1f} µs  normal {b:7.1f} µs  (+{d:.1f})")
print(f"total excess over class medians: {tot:.2f} ms/round")
