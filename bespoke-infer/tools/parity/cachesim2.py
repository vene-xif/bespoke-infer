#!/usr/bin/env python3
"""cachesim2.py STRATA_INSTR_ROUTES.bin PROFILE.bin SLOTS — Strata's decode routing with its windows (layer-0 records start
one) and each entry's real residency class; prints the real VRAM share and the share Strata's adapt rule (cachesim.py's)
gives when replayed from the profile fill, per quarter."""
import struct, sys, numpy as np
b = open(sys.argv[1], "rb").read(); i = 0; wins = []
while i < len(b):
    l, n = struct.unpack_from("<2i", b, i); i += 8
    ids = np.frombuffer(b[i:i + 2 * n * 10], np.uint16).astype(np.int64); i += 2 * n * 10
    cls = np.frombuffer(b[i:i + n * 10], np.uint8); i += n * 10
    if l == 0:
        wins.append({})
    if wins:
        wins[-1][l] = (ids, cls)
wins = [w for w in wins if len(w) == 48]
p = open(sys.argv[2], "rb").read(); nr = struct.unpack_from("<I", p, 20)[0]
pairs = np.frombuffer(p[24:24 + 4 * nr], np.uint16).reshape(-1, 2)
res = np.zeros((48, 512), bool)
for l, e in pairs[:int(sys.argv[3])]:
    res[l, e] = True
usage = np.zeros((48, 512)); real = []; sim = []; dm_real = []; dm_sim = []
for w in wins:
    ent = vr = sh = 0; dr = ds = 0
    for l in range(48):
        ids, cls = w[l]
        ent += len(ids); vr += (cls == 0).sum(); sh += res[l, ids].sum()
        dr += len(set(ids[cls != 0].tolist())); ds += len(set(ids[~res[l, ids]].tolist()))
        np.add.at(usage[l], ids, 1.0)
    real.append(vr / ent); sim.append(sh / ent); dm_real.append(dr / 48); dm_sim.append(ds / 48)
    sw = []
    for l in range(48):
        cand = sorted([(usage[l, e], e) for e in range(512) if not res[l, e] and usage[l, e] >= 2.0], reverse=True)
        if not cand:
            continue
        vict = sorted([(usage[l, e], e) for e in range(512) if res[l, e]])
        for c, v in zip(cand, vict):
            if c[0] < v[0] + 1.5:
                break
            sw.append((c[0] - v[0], l, c[1], v[1]))
    sw.sort(reverse=True)
    for g, l, a, o in sw[:160]:
        res[l, o] = False; res[l, a] = True
    usage *= 0.97
q = len(wins) // 4
print(f"{len(wins)} windows")
for k in range(4):
    sl = slice(k * q, (k + 1) * q)
    print(f"quarter {k + 1}: real VRAM share {np.mean(real[sl]):.3f} (misses/layer {np.mean(dm_real[sl]):.2f}) | simulated {np.mean(sim[sl]):.3f} ({np.mean(dm_sim[sl]):.2f})")
