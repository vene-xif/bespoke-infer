#!/usr/bin/env python3
"""KL divergence between two sets of core logits (the sparse-vs-dense gate).

Reads <case>.f32 + manifest.json from two output dirs, per position computes KL(a||b) over softmax and top-1 agreement.
"""
import json
import sys
from pathlib import Path

import numpy as np


def load(dirpath: Path, case: str, positions: int, vocab: int) -> np.ndarray:
    raw = np.fromfile(dirpath / f"{case}.f32", dtype=np.float32)
    return raw.reshape(positions, vocab)


def main() -> int:
    a_dir, b_dir, cases = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    man_a = {c["id"]: c for c in json.loads((a_dir / "manifest.json").read_text())["cases"]}
    kls, tops = [], []
    for case in cases:
        meta = man_a[case]
        pos, vocab = int(meta["shape"][0]), int(meta["shape"][1])
        a = load(a_dir, case, pos, vocab).astype(np.float64)
        b = load(b_dir, case, pos, vocab).astype(np.float64)
        la = a - a.max(-1, keepdims=True)
        lb = b - b.max(-1, keepdims=True)
        pa = np.exp(la)
        pa /= pa.sum(-1, keepdims=True)
        pb = np.exp(lb)
        pb /= pb.sum(-1, keepdims=True)
        kl = np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30)), axis=-1)
        top = (a.argmax(-1) == b.argmax(-1)).mean()
        kls.append(kl)
        tops.append(top)
        print(f"{case:>18}  KL mean {kl.mean():.6f}  p99 {np.percentile(kl, 99):.6f}  max {kl.max():.6f}  top-1 {top:.4f}")
    allk = np.concatenate(kls)
    print(f"{'TOTAL':>18}  KL mean {allk.mean():.6f}  p99 {np.percentile(allk, 99):.6f}  top-1 {float(np.mean(tops)):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
