#!/usr/bin/env python3
"""L-009 training-free sparse attention evaluation (engine LOG L-009, plan L-009).

Offline scorers for the `sparse-probe` dumps (temp files under /mnt/off/bespoke/g2 only):

  sparse_eval.py kl  --ref dense.f32 --cand mode.f32 [--next tokens-next.u32] [--json]
      paired per-step KL vs the dense pass, top-1 agreement, NLL delta (--next holds the
      teacher-forced next tokens, u32 LE, one per step).

  sparse_eval.py mass --mass mass.f32 --steps steps.txt [--json]
      exact block-mass concentration: per (slot, kv head, query head) the fraction of the
      MID-region blocks (below the 32-aligned recent-window boundary, sink excluded) needed to
      cover 90 / 95 / 99 / 99.9 % of the softmax mass; plus the share of the total mass the
      mid region holds at all.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

V = 200_058  # vocab_used
WRECENT = 1024


def lsm(x):
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def kl_cmd(a):
    ref = np.memmap(a.ref, dtype=np.float32, mode="r").reshape(-1, V)
    cand = np.memmap(a.cand, dtype=np.float32, mode="r").reshape(-1, V)
    n = min(ref.shape[0], cand.shape[0])
    r = np.asarray(ref[:n], dtype=np.float64)
    c = np.asarray(cand[:n], dtype=np.float64)
    bad = int((~np.isfinite(c)).any(axis=1).sum())
    lr = lsm(r)
    lc = lsm(np.where(np.isfinite(c), c, -1e30))
    kl = np.maximum((np.exp(lr) * (lr - lc)).sum(axis=1), 0.0)
    top1 = (r.argmax(1) == c.argmax(1)).mean()
    out = dict(steps=int(n), nonfinite=bad, kl=float(kl.mean()), kl_med=float(np.median(kl)),
               kl_p90=float(np.quantile(kl, 0.90)), kl_max=float(kl.max()), top1=float(top1))
    if a.next:
        nxt = np.fromfile(a.next, dtype=np.uint32)[:n]
        out["nll_ref"] = float(-lr[np.arange(n), nxt].mean())
        out["nll_cand"] = float(-lc[np.arange(n), nxt].mean())
        out["nll_delta"] = out["nll_cand"] - out["nll_ref"]
    print(json.dumps(out) if a.json else "\n".join(f"{k}\t{v}" for k, v in out.items()))


def mass_cmd(a):
    steps = []
    for line in Path(a.steps).read_text().splitlines():
        f = line.split()
        if len(f) >= 2:
            steps.append(int(f[1]))  # pos
    sm = np.memmap(a.mass, dtype=np.float32, mode="r").reshape(-1, 64 * 8192 * 3)
    fr = {0.90: [], 0.95: [], 0.99: [], 0.999: []}
    share = []
    for si, pos in enumerate(steps):
        nk = pos + 1
        nblocks = (nk + 31) // 32
        kme = (max(0, nk - WRECENT)) & ~31  # the masked (mid) region: blocks below it
        mid_lo, mid_hi = 8, kme // 32  # blocks [8, kme/32) are the selectable mid region
        if mid_hi <= mid_lo:
            continue
        m = np.asarray(sm[si], dtype=np.float64).reshape(64, 8192, 3)[:, :nblocks, :]  # (sg, blk, h)
        for sg in range(64):
            for h in range(3):
                v = m[sg, :, h]
                v = np.where(v < -1e29, np.nan, v)  # blocks beyond the sequence
                mx = np.nanmax(v)
                p = np.exp(v - mx)
                tot = p.sum()
                pm = p[:, None]
                pm = np.where(np.isfinite(pm), pm, 0.0)[:, 0]
                p = np.nan_to_num(p * (1 / tot))
                mid = p[mid_lo:mid_hi]
                share.append(mid.sum())
                s = mid.sum()
                if s > 1e-12:
                    q = np.sort(mid)[::-1]
                    c = np.cumsum(q / s)
                    for x in fr:
                        k = np.searchsorted(c, x) + 1
                        fr[x].append(min(1.0, k / mid.size))
    out = dict(steps=len(steps), mid_mass_share=float(np.mean(share)))
    for x, v in fr.items():
        out[f"frac_at_{x:.3f}"] = float(np.mean(v)) if v else float("nan")
    print(json.dumps(out) if a.json else "\n".join(f"{k}\t{v:.5f}" for k, v in out.items()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kl")
    k.add_argument("--ref", required=True)
    k.add_argument("--cand", required=True)
    k.add_argument("--next", default=None)
    k.add_argument("--json", action="store_true")
    k.set_defaults(fn=kl_cmd)
    m = sub.add_parser("mass")
    m.add_argument("--mass", required=True)
    m.add_argument("--steps", required=True)
    m.add_argument("--json", action="store_true")
    m.set_defaults(fn=mass_cmd)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
