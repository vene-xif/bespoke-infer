#!/usr/bin/env python3
"""cachesim.py ROUTES.bin PROFILE.bin SLOTS [ROWS_PER_WINDOW] — Strata's decode cache (generate.cpp adapt: profile fill,
usage +1 per routed entry, swaps of non-resident usage >= 2.0 over residents by >= 1.5, largest first, <= 160, then
usage x 0.97) replayed on a BESPOKE_ROUTE_TRACE (kind-0 rows), windows of ROWS rows (default 3). Prints the share of
routed entries resident and distinct misses per layer per window, per quarter of the trace."""
import struct, sys, numpy as np
b = open(sys.argv[1], "rb").read()
rows = []
i = 0
while i < len(b):
    kind, tag, n = b[i], b[i + 1], struct.unpack_from("<H", b, i + 2)[0]
    i += 4
    w = 4 if kind == 2 else 2
    if kind == 0 and tag == 48:
        rows.append(np.frombuffer(b[i:i + 2 * n], np.uint16).reshape(48, -1).astype(np.int64))
    i += w * n
p = open(sys.argv[2], "rb").read()
nr = struct.unpack_from("<I", p, 20)[0]
pairs = np.frombuffer(p[24:24 + 4 * nr], np.uint16).reshape(-1, 2)
S = int(sys.argv[3]); R = int(sys.argv[4]) if len(sys.argv) > 4 else 3
res = np.zeros((48, 512), bool)
for l, e in pairs[:S]:
    res[l, e] = True
usage = np.zeros((48, 512))
stats = []
for w0 in range(0, len(rows) - R + 1, R):
    win = rows[w0:w0 + R]
    ent = hit = 0
    dmiss = 0
    for l in range(48):
        es = np.concatenate([r[l] for r in win])
        ent += len(es); hit += res[l, es].sum()
        dmiss += len(set(es[~res[l, es]].tolist()))
        np.add.at(usage[l], es, 1.0)
    stats.append((hit / ent, dmiss / 48))
    swaps = []
    for l in range(48):
        cand = [(usage[l, e], e) for e in range(512) if not res[l, e] and usage[l, e] >= 2.0]
        if not cand:
            continue
        vict = sorted([(usage[l, e], e) for e in range(512) if res[l, e]])
        cand.sort(reverse=True)
        for c, v in zip(cand, vict):
            if c[0] < v[0] + 1.5:
                break
            swaps.append((c[0] - v[0], l, c[1], v[1]))
    swaps.sort(reverse=True)
    for g, l, ein, eout in swaps[:160]:
        res[l, eout] = False; res[l, ein] = True
    usage *= 0.97
q = len(stats) // 4
for k in range(4):
    s = stats[k * q:(k + 1) * q]
    print(f"quarter {k + 1}: resident share of entries {np.mean([x[0] for x in s]):.3f}, distinct misses / layer / window {np.mean([x[1] for x in s]):.2f}")
