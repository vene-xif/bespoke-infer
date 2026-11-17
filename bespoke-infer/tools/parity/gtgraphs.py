#!/usr/bin/env python3
"""gtgraphs.py TRACE.sqlite — graph inventory of an nsys --cuda-graph-trace=graph trace: per graphExecId the launches,
median / mean GPU time (ms) and stream, ordered by total time."""
import sqlite3, sys, statistics, collections
c = sqlite3.connect(sys.argv[1])
g = collections.defaultdict(list)
for s, e, x, st in c.execute("select start, end, graphExecId, streamId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"):
    g[(x, st)].append((e - s) / 1e6)
rows = sorted(g.items(), key=lambda kv: -sum(kv[1]))
for (x, st), d in rows[:30]:
    print(f"exec {x:6d} stream {st:4d}: n {len(d):5d}  median {statistics.median(d):8.3f}  mean {statistics.mean(d):8.3f}  total {sum(d):9.1f}")
