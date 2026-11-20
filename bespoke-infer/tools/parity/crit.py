# crit.py DIR POINT: decode round critical path — per stream busy ms/round; main stream (most kernel time) gaps
# attributed to the kernel that ends each gap (what the main stream waited for), top gap causes.
import sqlite3, json, sys, collections, re
d, pt = sys.argv[1], sys.argv[2]
x = json.load(open(f"{d}/points.json"))[pt]; ms = x["predicted_ms"]; r = x["predicted_n"] - x["draft_n_accepted"]
c = sqlite3.connect(f"{d}/{pt}.sqlite"); names = dict(c.execute("SELECT id,value FROM StringIds"))
k = c.execute("SELECT start,end,shortName,streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
t1 = max(a[1] for a in k); t0 = t1 - ms * 1e6
k = [a for a in k if a[0] >= t0]
busy = collections.Counter()
for a, b, n, s in k: busy[s] += (b - a)
main = busy.most_common(1)[0][0]
print(f"{d} {pt}: {r} rounds, {ms / r:.2f} ms/round")
for s, v in busy.most_common(5): print(f"  stream {s}: busy {v / 1e6 / r:.2f} ms/round")
# union busy across all streams
iv = sorted((a, b) for a, b, n, s in k); u = 0; cs, ce = iv[0]
for a, b in iv[1:]:
    if a > ce: u += ce - cs; cs, ce = a, b
    else: ce = max(ce, b)
u += ce - cs
print(f"  GPU busy (any stream) {u / 1e6 / r:.2f} ms/round, idle {(ms * 1e6 - u) / 1e6 / r:.2f}")
mk = [a for a in k if a[3] == main]; gaps = collections.Counter(); gn = collections.Counter()
for p, q in zip(mk, mk[1:]):
    g = q[0] - p[1]
    if g > 3000:
        nm = re.sub(r"<.*", "", names[q[2]])[:34]; gaps[nm] += g; gn[nm] += 1
tot = sum(gaps.values())
print(f"  main-stream gaps > 3 us: {tot / 1e6 / r:.2f} ms/round; resumed by:")
for nm, v in gaps.most_common(8): print(f"    {nm:34s} {v / 1e6 / r:.2f} ms  ({gn[nm] / r:.1f}/round)")
