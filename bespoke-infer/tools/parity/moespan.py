#!/usr/bin/env python3
"""moespan.py TRACE.sqlite ENGINE(bespoke|strata) ROUNDS [TOP] — per MoE layer of a decode node trace (nsys
--cuda-graph-trace=node): span route -> combine, split by staged (PCIe fetch in the span) vs not; per class the mean
span, the main stream's busy / spin-wait / idle time inside it, and each kernel's calls and µs per layer (main stream
vs side streams). Spin-wait kernels (ours gq_cpu_gather, Strata wait_flag_ge_kernel) count as waiting, not work."""
import sqlite3, sys, collections, bisect
f, eng, rounds = sys.argv[1], sys.argv[2], float(sys.argv[3])
top = int(sys.argv[4]) if len(sys.argv) > 4 else 18
M = {"bespoke": dict(begin=("route_topk", "route_warp"), end=("gg_combine_rows",), staged=("gq_stage_part", "moe_stage", "gq_fetch_full"), spin=("gq_cpu_gather",)),
     "strata": dict(begin=("route_multi", "route"), end=("combine_k10",), staged=("fetch_blobs_kernel",), spin=("wait_flag_ge_kernel",))}[eng]
c = sqlite3.connect(f)
K = c.execute("select k.start, k.end, k.streamId, s.value, k.gridX, k.gridY from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName order by k.start").fetchall()
starts = [k[0] for k in K]
def isn(name, pref): return any(name == p or name.startswith(p) for p in pref)
byrows = collections.defaultdict(list)
cls = collections.defaultdict(lambda: dict(n=0, span=0.0, busy=0.0, spin=0.0, kern=collections.defaultdict(lambda: [0, 0.0, 0, 0.0])))
i = 0
while i < len(K):
    b = K[i]
    if not isn(b[3], M["begin"]) or (eng == "strata" and b[3] == "route" and False):
        i += 1; continue
    # end: first combine on the same stream after the begin
    j = i + 1
    while j < len(K) and not (isn(K[j][3], M["end"]) and K[j][2] == b[2]):
        if isn(K[j][3], M["begin"]) and K[j][2] == b[2]: break
        j += 1
    if j >= len(K) or not isn(K[j][3], M["end"]):
        i += 1; continue
    t0, t1, ms = b[0], K[j][1], b[2]
    lo, hi = i, bisect.bisect_right(starts, t1)
    inside = [k for k in K[lo:hi] if k[0] >= t0 and k[0] <= t1]
    # staged: a fetch / stage kernel that copied something (ours runs gq_stage_part in every layer, ~2 µs when idle)
    staged = any(isn(k[3], M["staged"]) and k[1] - k[0] > 10e3 for k in inside)
    rows = K[j][4] // 10 if eng == "bespoke" else K[j][5]   # ours: route_topk2 gridX; Strata: combine_k10 gridY
    byrows[("staged" if staged else "unstaged", rows)].append(t1 - t0)
    d = cls["staged" if staged else "unstaged"]
    d["n"] += 1; d["span"] += t1 - t0
    for k in inside:
        dur = min(k[1], t1) - k[0]
        e = d["kern"][k[3]]
        if k[2] == ms:
            e[0] += 1; e[1] += dur
            if isn(k[3], M["spin"]): d["spin"] += dur
            else: d["busy"] += dur
        else:
            e[2] += 1; e[3] += dur
    i = j + 1
print(f"{eng}: {f}")
print("  by window rows (layers/round, mean span µs):")
for (name, r), v in sorted(byrows.items()):
    print(f"    {name:8s} rows {r}: {len(v)/rounds:5.2f} layers/round, span {sum(v)/len(v)/1e3:6.1f} µs, median {sorted(v)[len(v)//2]/1e3:6.1f}")
for name in ("unstaged", "staged"):
    d = cls[name]; n = d["n"]
    if not n: continue
    sp = d["span"] / n / 1e3
    print(f"  {name}: {n / rounds:.1f} layers/round, span {sp:.1f} µs: main busy {d['busy']/n/1e3:.1f}, spin-wait {d['spin']/n/1e3:.1f}, "
          f"idle {sp - (d['busy'] + d['spin'])/n/1e3:.1f}; {n * sp / rounds / 1e3:.2f} ms/round")
    ks = sorted(d["kern"].items(), key=lambda kv: -(kv[1][1] + kv[1][3]))[:top]
    for kn, (a, ad, s, sd) in ks:
        print(f"    {kn[:34]:34s} main {a/n:5.2f}x {ad/max(a,1)/1e3:7.1f} µs = {ad/n/1e3:6.1f} | side {s/n:5.2f}x {sd/max(s,1)/1e3:7.1f} µs = {sd/n/1e3:6.1f}")
