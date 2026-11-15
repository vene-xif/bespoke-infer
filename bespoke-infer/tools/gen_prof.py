#!/usr/bin/env python3
"""gen_prof.py REPORT.nsys-rep POINTS.json POINT — per-token kernel budget of a served generation (prof_points capture):
window = the last `predicted_ms` of kernel activity; kernel time per name per token, kernels per token, GPU busy."""
import sqlite3, subprocess, sys, os, collections, json
rep, pj, pt = sys.argv[1], sys.argv[2], sys.argv[3]
x = json.load(open(pj))[pt]
n_tok, ms = x["predicted_n"], x["predicted_ms"]
rounds = n_tok - x.get("draft_n_accepted", 0)
db = rep.replace(".nsys-rep", ".sqlite")
if not os.path.exists(db):
    subprocess.run(["nsys", "export", "--type", "sqlite", "-o", db, rep], check=True, capture_output=True)
c = sqlite3.connect(db)
names = dict(c.execute("SELECT id, value FROM StringIds"))
k = c.execute("SELECT start, end, shortName, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start").fetchall()
t1 = max(r[1] for r in k); t0 = t1 - ms * 1e6
k = [r for r in k if r[0] >= t0]
tabs = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
mem = []
if "CUPTI_ACTIVITY_KIND_MEMCPY" in tabs:
    mem = [r for r in c.execute("SELECT start, end, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY") if r[0] >= t0]
by = collections.Counter(); cnt = collections.Counter(); st = collections.Counter()
for s, e, nm, sid in k:
    by[names[nm]] += e - s; cnt[names[nm]] += 1; st[sid] += e - s
iv = sorted((s, e) for s, e, _, _ in k)
busy, cs, ce = 0, iv[0][0], iv[0][1]
for s, e in iv[1:]:
    if s > ce: busy += ce - cs; cs, ce = s, e
    else: ce = max(ce, e)
busy += ce - cs
print(f"{rep.split('/')[-2]}: {n_tok} tokens, {rounds} rounds, {ms/n_tok:.2f} ms/token, {ms/rounds:.1f} ms/round; kernels {len(k)/rounds:.0f}/round; "
      f"GPU busy (any stream) {busy/1e6/rounds:.1f} ms/round; kernel time sum {sum(by.values())/1e6/rounds:.1f} ms/round")
for sid, v in st.most_common(4): print(f"   stream {sid}: {v/1e6/rounds:.2f} ms/round")
if mem: print(f"   memcpy: {sum(r[1]-r[0] for r in mem)/1e6/rounds:.2f} ms/round, {sum(r[2] for r in mem)/1e6/rounds:.1f} MB/round")
for nm, v in by.most_common(int(sys.argv[4]) if len(sys.argv) > 4 else 30):
    print(f"  {v/1e6/rounds:6.3f} ms/round {cnt[nm]/rounds:7.1f}/round {v/cnt[nm]/1e3:7.1f} us  {nm[:90]}")
