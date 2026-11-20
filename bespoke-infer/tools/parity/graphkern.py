#!/usr/bin/env python3
"""graphkern.py SQLITE [MIN_MS MAX_MS] — node-mode nsys trace: group kernels into graph launches (graphId plus contiguous
time), keep launches whose span is within [MIN_MS, MAX_MS] (default 0.4-1.6: the draft graphs), and print per kernel name
the mean count and µs per launch, plus the span and the summed kernel time (gaps = span - union of kernels)."""
import collections, sqlite3, sys

f = sys.argv[1]
lo, hi = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.4, 1.6)
c = sqlite3.connect(f)
names = dict(c.execute("SELECT id, value FROM StringIds"))
k = c.execute("SELECT start, end, shortName, graphId, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE graphId IS NOT NULL AND graphId > 0 "
              "ORDER BY start").fetchall()
# a launch = consecutive kernels of one graphId with < 200 µs between them
launches = []
cur = None
for a, b, n, g, s in k:
    if cur and cur["g"] == g and a - cur["end"] < 200e3:
        cur["k"].append((a, b, names.get(n, str(n)))); cur["end"] = max(cur["end"], b)
    else:
        cur = {"g": g, "start": a, "end": b, "k": [(a, b, names.get(n, str(n)))]}; launches.append(cur)
sel = [L for L in launches if lo <= (L["end"] - L["start"]) / 1e6 <= hi]
if not sel:
    sys.exit("no launches in range")
per = collections.defaultdict(lambda: [0, 0.0])
span = sum(L["end"] - L["start"] for L in sel) / len(sel)
ksum = 0.0
for L in sel:
    iv = sorted((a, b) for a, b, _ in L["k"]); u = 0; cs, ce = iv[0]
    for a, b in iv[1:]:
        if a > ce: u += ce - cs; cs, ce = a, b
        else: ce = max(ce, b)
    ksum += u + ce - cs
    for a, b, n in L["k"]:
        per[n][0] += 1; per[n][1] += b - a
n = len(sel)
print(f"{f}: {n} launches in [{lo}, {hi}] ms, span {span / 1e3:.0f} µs, kernels (union) {ksum / n / 1e3:.0f} µs, "
      f"{sum(v[0] for v in per.values()) / n:.0f} kernels per launch")
for name, (cnt, tot) in sorted(per.items(), key=lambda kv: -kv[1][1])[:30]:
    print(f"  {name[:40]:40s} {cnt / n:5.1f}x  {tot / n / 1e3:7.1f} µs")
