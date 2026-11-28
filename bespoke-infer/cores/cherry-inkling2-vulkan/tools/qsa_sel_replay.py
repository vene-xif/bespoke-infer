#!/usr/bin/env python3
"""Replay the QSA deterministic histogram top-K select (qsa_sel.comp / strata k_qsa_select_topk)
offline from a dumped score row and compare with the dumped sel list. L-024d D-DET: the exact
order is strictly-above ascending, then threshold-tie ascending (lowest block id wins), -1 pad.
usage: qsa_sel_replay.py SCORE.f32 SEL.i32 POS K [NBLK]
"""
import sys
import numpy as np

score_path, sel_path, pos, K = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
nb = int(sys.argv[5]) if len(sys.argv) > 5 else None
sc = np.fromfile(score_path, dtype=np.float32)
sl = np.fromfile(sel_path, dtype=np.int32)
nblk_cap = sc.size if nb is None else nb
nblk_g = min((pos + 1) >> 2, nblk_cap)
if nblk_g <= K:
    exp = list(range(nblk_g)) + [-1] * (K - nblk_g)
else:
    s = sc[:nblk_g]
    k16 = np.where(s > 0, (s.view(np.uint32) >> 16), np.uint32(0)).astype(np.uint32)
    h1 = np.bincount((k16 >> 8).astype(np.int64), minlength=256)
    acc, hi = 0, 0
    for i in range(255, 0, -1):
        if acc + h1[i] >= K:
            hi = i
            break
        acc += h1[i]
    rem = K - acc
    sel_in = k16 >> 8 == hi
    h2 = np.bincount((k16[sel_in] & 0xFF).astype(np.int64), minlength=256)
    acc2, lo = 0, 0
    for i in range(255, 0, -1):
        if acc2 + h2[i] >= rem:
            lo = i
            break
        acc2 += h2[i]
    thr = (hi << 8) | lo
    idx = np.nonzero(k16 > thr)[0]
    eq = np.nonzero(k16 == thr)[0]
    take = min(len(eq), K - len(idx))
    exp = np.concatenate([idx, eq[:take]]).astype(np.int32)
    if len(exp) < K:
        exp = np.concatenate([exp, np.full(K - len(exp), -1, np.int32)])
    exp = list(exp.tolist())
sl = sl[:K].tolist()
exp = list(map(int, exp))[:K]
se, seep = set(x for x in sl if x >= 0), set(x for x in exp if x >= 0)
order_ok = sl == exp
print(f"kernel n={len(se)} replay n={len(seep)} identical={se == seep} order_identical={order_ok}")
if se != seep:
    miss, extra = sorted(seep - se)[:12], sorted(se - seep)[:12]
    print(f"missing(first12)={miss} extra(first12)={extra}")
    for b in (miss + extra)[:6]:
        print(f"  blk {b}: score={sc[b]:.6g} key16=0x{(np.uint32(sc[b].view(np.uint32)[()]) >> 16) if sc[b] > 0 else 0:x}")
print(f"kernel order[:8]={sl[:8]} pad_ok={all(x == -1 for x in sl[len(se):])}")
sys.exit(0 if order_ok else 1)
