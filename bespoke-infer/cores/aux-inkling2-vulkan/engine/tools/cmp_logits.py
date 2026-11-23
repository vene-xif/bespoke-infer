#!/usr/bin/env python3
"""Compare candidate logits with reference logits (f32 [positions][V]): KL(ref || cand), top-1 agreement, NaN count.
Usage: cmp_logits.py ref.f32 cand.f32 V [tokens.u32]"""
import sys, numpy as np
V = int(sys.argv[3])
ref = np.fromfile(sys.argv[1], dtype=np.float32)
cand = np.fromfile(sys.argv[2], dtype=np.float32)
n = min(ref.size // V, cand.size // V)
ref = ref[:n * V].reshape(n, V).astype(np.float64)
cand = cand[:n * V].reshape(n, V).astype(np.float64)
bad = ~np.isfinite(cand).all(axis=1)
def lsm(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))
lr, lc = lsm(ref), lsm(np.where(np.isfinite(cand), cand, -1e30))
kl = np.maximum((np.exp(lr) * (lr - lc)).sum(axis=1), 0)
top = (ref.argmax(1) == cand.argmax(1))
print(f"positions {n}  non-finite rows {bad.sum()}  KL mean {kl.mean():.6f}  p50 {np.median(kl):.6f}  p99 {np.quantile(kl, 0.99):.6f}  max {kl.max():.6f} (pos {kl.argmax()})  top1 {top.mean()*100:.2f}%")
if len(sys.argv) > 4 and sys.argv[4] != '-v':
    toks = np.fromfile(sys.argv[4], dtype=np.uint32)
    m = min(n, toks.size) - 1
    nll_r = -lr[np.arange(m), toks[1:m + 1]].mean(); nll_c = -lc[np.arange(m), toks[1:m + 1]].mean()
    print(f"NLL ref {nll_r:.4f}  cand {nll_c:.4f}  (ppl {np.exp(nll_r):.3f} / {np.exp(nll_c):.3f})")
if '-v' in sys.argv:
    for i in range(min(n, 12)): print(i, f"{kl[i]:.5f}", ref[i].argmax(), cand[i].argmax(), f"{ref[i].max():.3f} {cand[i].max():.3f}")
