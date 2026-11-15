#!/usr/bin/env python3
"""KL divergence between two sets of core logits (the sparse-vs-dense gate).

Reads <case>.f32 + manifest.json from two output dirs and, per position, computes KL(a||b) over softmax plus top-1
agreement. Rows are streamed in blocks: a 4,104-row case is 3.8 GB per side, and loading both as float64 exhausts a
31 GB box.

    tools/sage-kl.py <ref-dir> <candidate-dir> <case>[,<case>...]
"""
import json
import sys
from pathlib import Path

import numpy as np

BLOCK = 64


def kl_rows(a_path: Path, b_path: Path, rows: int, vocab: int) -> tuple[np.ndarray, int]:
    a = np.memmap(a_path, dtype=np.float32, mode="r", shape=(rows, vocab))
    b = np.memmap(b_path, dtype=np.float32, mode="r", shape=(rows, vocab))
    out = np.empty(rows, dtype=np.float64)
    matches = 0
    for s in range(0, rows, BLOCK):
        e = min(s + BLOCK, rows)
        x = np.asarray(a[s:e], dtype=np.float64)
        y = np.asarray(b[s:e], dtype=np.float64)
        px = np.exp(x - x.max(-1, keepdims=True))
        px /= px.sum(-1, keepdims=True)
        py = np.exp(y - y.max(-1, keepdims=True))
        py /= py.sum(-1, keepdims=True)
        out[s:e] = np.sum(px * (np.log(px + 1e-30) - np.log(py + 1e-30)), axis=-1)
        matches += int((x.argmax(-1) == y.argmax(-1)).sum())
    return out, matches


def main() -> int:
    a_dir, b_dir, cases = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3].split(",")
    man_a = {c["id"]: c for c in json.loads((a_dir / "manifest.json").read_text())["cases"]}
    all_kl, tops = [], []
    for case in cases:
        meta = man_a[case]
        rows, vocab = int(meta["shape"][0]), int(meta["shape"][1])
        kl, match = kl_rows(a_dir / f"{case}.f32", b_dir / f"{case}.f32", rows, vocab)
        all_kl.append(kl)
        tops.append(match / rows)
        print(f"{case:>18}  KL mean {kl.mean():.6f}  p99 {np.percentile(kl, 99):.6f}  max {kl.max():.6f}  top-1 {match / rows:.4f}")
    joined = np.concatenate(all_kl)
    print(f"{'TOTAL':>18}  KL mean {joined.mean():.6f}  p99 {np.percentile(joined, 99):.6f}  top-1 {float(np.mean(tops)):.4f}  rows {joined.size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
