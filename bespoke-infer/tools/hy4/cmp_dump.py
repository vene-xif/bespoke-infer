#!/usr/bin/env python3
"""cmp_dump.py DIR — compare HY4_DUMP_X dumps of the token path (tok_*) and the prompt path (pf_*): relative error of
the hyper-connection streams after each layer half (attention, FFN)."""
import sys, numpy as np
d = sys.argv[1]
for il in range(42):
    for h in "af":
        try:
            a = np.fromfile(f"{d}/tok_{il}_{h}.bin", np.float32); b = np.fromfile(f"{d}/pf_{il}_{h}.bin", np.float32)
        except FileNotFoundError:
            continue
        n = min(len(a), len(b)); a, b = a[:n], b[:n]
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-9)
        print(f"layer {il:2d} {h}: rel err {rel:.4e}  max abs {np.abs(a-b).max():.3e}")
