#!/usr/bin/env python3
"""cache_sim.py TRACE PROFILE — replay a vene-hy4-cuda HY4_TRACE routing trace (per window: i32 t, i32 p0, then
i32 [layers][t][16]) through per-layer expert caches of N slots and report the decode hit rate (windows of t = 1 after
the prompt) for: static (PROFILE's top N), LRU, and decayed-frequency admission (Flash Next's: score *= decay each
token, +1 on use; a miss replaces the lowest score if its own score is higher), each warm-started from the profile."""
import struct, sys
import numpy as np

L, NE, NU = 42, 512, 16
raw = open(sys.argv[1], "rb").read()
prof = np.fromfile(sys.argv[2], dtype=np.uint32).reshape(-1, NE).astype(np.float64)
wins, o = [], 0
while o < len(raw):
    t, p0 = struct.unpack_from("<ii", raw, o); o += 8
    a = np.frombuffer(raw, np.int32, L * t * NU, o).reshape(L, t, NU); o += 4 * L * t * NU
    wins.append((t, p0, a))
moe = [l for l in range(L) if prof[l].sum() > 0]
dec = [w for w in wins if w[0] == 1]
print(f"{len(wins)} windows, {len(dec)} decode tokens")

def run(N, policy, decay=0.98):
    hits = tot = 0
    for l in moe:
        order = list(np.argsort(-prof[l])[:N])
        res = set(order)
        score = np.zeros(NE); score[order] = prof[l][order] / max(prof[l].sum(), 1) * 50
        last = {e: 0 for e in order}
        clock = 0
        for (t, p0, a) in wins:
            for r in range(t):
                clock += 1
                picks = a[l, r]
                if t == 1:
                    tot += len(picks); hits += sum(int(e) in res for e in picks)
                if policy == "static":
                    continue
                if policy == "lru":
                    for e in picks:
                        e = int(e)
                        if e not in res:
                            victim = min(res, key=lambda x: last[x]); res.remove(victim); res.add(e)
                        last[e] = clock
                else:
                    score *= decay
                    for e in picks:
                        e = int(e); score[e] += 1
                        if e not in res:
                            victim = min(res, key=lambda x: score[x])
                            if score[e] > score[victim]:
                                res.remove(victim); res.add(e)
    return hits / tot

for N in (54, 108, 160, 216):
    print(f"N={N:3d} ({N/NE:.0%}): static {run(N,'static'):.3f}  lru {run(N,'lru'):.3f}  decay.98 {run(N,'decay'):.3f}  decay.95 {run(N,'decay',0.95):.3f}")
