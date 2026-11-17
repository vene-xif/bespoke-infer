#!/usr/bin/env python3
"""gtgaps.py TRACE.sqlite [T] — the GPU's idle gaps inside decode rounds of width T (default the widest), each by what
ran before and after it on the GPU (graph exec id / kernel / copy kind and size), and the host CUDA calls made during
it; summed per (before -> after) position, ms per round."""
import sqlite3, sys, statistics, collections
c = sqlite3.connect(sys.argv[1])
G = [(s, e, x) for s, e, x in c.execute("select start, end, graphExecId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE")]
d = collections.defaultdict(list)
for s, e, x in G:
    d[x].append(e - s)
ver = sorted([x for x, v in d.items() if len(v) >= 10 and statistics.median(v) > 5e6], key=lambda x: statistics.median(d[x]))
want = ver[int(sys.argv[2]) - 1] if len(sys.argv) > 2 else ver[-1]
nm = lambda x: "VERIFY" if x == want else (f"verify{ver.index(x) + 1}" if x in ver else f"graph{x}")
acts = [(s, e, nm(x)) for s, e, x in G]
acts += [(s, e, "kernel:" + n) for s, e, n in c.execute("select k.start, k.end, s.value from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id = k.shortName")]
kinds = {1: "HtoD", 2: "DtoH", 8: "DtoD", 10: "PtoP"}
acts += [(s, e, f"copy:{kinds.get(k, k)}:{b // 1024}K") for s, e, k, b in c.execute("select start, end, copyKind, bytes from CUPTI_ACTIVITY_KIND_MEMCPY")]
acts.sort()
rt = [(s, e, n) for s, e, n in c.execute("select r.start, r.end, s.value from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on s.id = r.nameId")]
rt.sort()
vs = sorted(s for s, e, x in G if x == want)
pos = collections.Counter()
calls = collections.defaultdict(collections.Counter)
nr = 0
import bisect
astart = [a[0] for a in acts]
rstart = [r[0] for r in rt]
for v in vs:
    nxt = [s for s, e, x in G if x in ver and s > v]
    if not nxt:
        continue
    b = min(nxt)
    if b - v > 200e6:
        continue
    nr += 1
    i = bisect.bisect_left(astart, v)
    cur_e, last = None, None
    while i < len(acts) and acts[i][0] < b:
        s, e, n = acts[i]
        if cur_e is not None and s > cur_e + 2000:
            key = f"{last} -> {n}"
            pos[key] += s - cur_e
            k = bisect.bisect_left(rstart, cur_e)
            while k < len(rt) and rt[k][0] < s:
                calls[key][rt[k][2].split("_v")[0]] += min(rt[k][1], s) - max(rt[k][0], cur_e)
                k += 1
        if cur_e is None or e > cur_e:
            cur_e, last = e, n
        i += 1
print(f"{nr} rounds of the widest verify graph; GPU idle by position (ms per round):")
for key, t in pos.most_common(12):
    print(f"  {t / 1e6 / nr:6.3f}  {key}")
    for cn, ct in calls[key].most_common(4):
        print(f"           {ct / 1e6 / nr:6.3f} in {cn}")
