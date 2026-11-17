#!/usr/bin/env python3
"""hitbyt.py ROUTES.bin [...] — STRATA_INSTR_ROUTES / BESPOKE_INSTR_ROUTES records (per layer [layer, rows], ids, classes):
per window width, in the trace's second half, the routed entries' VRAM share, distinct misses and CPU experts per layer."""
import struct, sys, numpy as np, collections
for f in sys.argv[1:]:
    b = open(f, "rb").read(); i = 0; W = []
    while i < len(b):
        l, n = struct.unpack_from("<2i", b, i); i += 8
        ids = np.frombuffer(b[i:i + 2 * n * 10], np.uint16).astype(np.int64); i += 2 * n * 10
        cls = np.frombuffer(b[i:i + n * 10], np.uint8); i += n * 10
        if l == 0:
            W.append({})
        if W:
            W[-1][l] = (ids, cls, n)
    W = [w for w in W if len(w) == 48]
    by = collections.defaultdict(list)
    for w in W[len(W) // 2:]:
        n = w[0][2]
        ent = sum(len(w[l][0]) for l in range(48)); vr = sum((w[l][1] == 0).sum() for l in range(48))
        dm = np.mean([len(set(w[l][0][w[l][1] != 0].tolist())) for l in range(48)])
        cpu = np.mean([len(set(w[l][0][w[l][1] == 2].tolist())) for l in range(48)])
        by[n].append((vr / ent, dm, cpu))
    print(f, "windows", len(W))
    for n in sorted(by):
        a = np.array(by[n])
        print(f"  T{n}: n={len(a):4d} VRAM share {a[:, 0].mean():.3f}, distinct misses/layer {a[:, 1].mean():.2f}, CPU experts/layer {a[:, 2].mean():.2f}")
