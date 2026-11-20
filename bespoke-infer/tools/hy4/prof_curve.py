#!/usr/bin/env python3
"""prof_curve.py PROFILE [EVAL] — Hy4 routing profile (u32 [layers][512], vene-hy4-cuda --profile-out) → hit rate when
each MoE layer keeps its N most-routed experts in VRAM (residency chosen from PROFILE, measured on EVAL, default the
same file: in-sample, optimistic). Prints the curve and the per-layer skew."""
import sys
import numpy as np

NE = 512
a = np.fromfile(sys.argv[1], dtype=np.uint32).reshape(-1, NE).astype(np.float64)
b = np.fromfile(sys.argv[2], dtype=np.uint32).reshape(-1, NE).astype(np.float64) if len(sys.argv) > 2 else a
moe = [l for l in range(a.shape[0]) if a[l].sum() > 0]
print(f"{len(moe)} MoE layers, {int(b[moe].sum() / 16)} token-layers of routes")
for frac in (0.05, 0.08, 0.10, 0.15, 0.20, 0.21, 0.25, 0.30, 0.40, 0.50):
    n = int(round(frac * NE))
    hit = sum(b[l][np.argsort(-a[l])[:n]].sum() for l in moe) / b[moe].sum()
    print(f"resident {frac:4.0%} ({n:3d}/layer): hit rate {hit:.3f}")
n = int(0.21 * NE)
per = [(l, b[l][np.argsort(-a[l])[:n]].sum() / b[l].sum()) for l in moe]
print("per-layer hit at 21 %:", " ".join(f"{l}:{h:.2f}" for l, h in per))
