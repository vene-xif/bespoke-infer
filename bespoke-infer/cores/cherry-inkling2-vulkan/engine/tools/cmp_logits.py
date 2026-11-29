#!/usr/bin/env python3
"""Compare candidate logits with reference logits (f32 [positions][V]), streamed in blocks:
KL(ref || cand), top-1 agreement, non-finite rows, NLL of both on the next tokens.
Usage: cmp_logits.py ref.f32 cand.f32 V [tokens.u32] [-v] [--blocks N]"""
import sys, numpy as np
V = int(sys.argv[3])
toks = np.fromfile(sys.argv[4], dtype=np.uint32) if len(sys.argv) > 4 and not sys.argv[4].startswith('-') else None
ref = np.memmap(sys.argv[1], dtype=np.float32, mode='r')
cand = np.memmap(sys.argv[2], dtype=np.float32, mode='r')
n = min(ref.size // V, cand.size // V)
ref = ref[:n * V].reshape(n, V); cand = cand[:n * V].reshape(n, V)
def lsm(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))
kls, tops, bad, nr, nc = [], [], 0, [], []
B = 64
for i in range(0, n, B):
    r = ref[i:i + B].astype(np.float64); c = cand[i:i + B].astype(np.float64)
    fin = np.isfinite(c).all(axis=1); bad += int((~fin).sum())
    lr, lc = lsm(r), lsm(np.where(np.isfinite(c), c, -1e30))
    kls.append(np.maximum((np.exp(lr) * (lr - lc)).sum(axis=1), 0)); tops.append(r.argmax(1) == c.argmax(1))
    if toks is not None:
        for j in range(r.shape[0]):
            p = i + j
            if p + 1 < min(n, toks.size):
                nr.append(-lr[j, toks[p + 1]]); nc.append(-lc[j, toks[p + 1]])
kl = np.concatenate(kls); top = np.concatenate(tops)
print(f"positions {n}  non-finite rows {bad}  KL mean {kl.mean():.6f}  p50 {np.median(kl):.6f}  p99 {np.quantile(kl, 0.99):.6f}  max {kl.max():.6f} (pos {kl.argmax()})  top1 {top.mean()*100:.2f}%")
if toks is not None and nr:
    print(f"NLL ref {np.mean(nr):.4f}  cand {np.mean(nc):.4f}  (ppl {np.exp(np.mean(nr)):.3f} / {np.exp(np.mean(nc)):.3f})")
if '--blocks' in sys.argv:
    w = int(sys.argv[sys.argv.index('--blocks') + 1])
    print("KL by block:", [round(float(kl[i:i + w].mean()), 4) for i in range(0, n, w)])
if '-v' in sys.argv:
    for i in range(min(n, 12)): print(i, f"{kl[i]:.5f}")
