#!/usr/bin/env python3
"""long_kl.py — quantization KL at long context (one row of N tokens): the Q4_K_M GGUF run through the quant kit's
harness vs the FP8 reference, both with the softplus KDA gate and query-blocked eager attention; KL per band of 2,048
positions (does the quant error grow with context?). Saves the GGUF harness's log-probs of the last `--tail` rows for
engine comparisons (vene-ling32-cuda logits --last).

  PYTHONPATH=<quant kit dir> python long_kl.py --ids p32k.txt --n 24576 --out DIR
"""
import argparse, os, time
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--ids", required=True)
ap.add_argument("--n", type=int, default=24576)
ap.add_argument("--out", required=True)
ap.add_argument("--tail", type=int, default=2048)
ap.add_argument("--model", default="/mnt/chonker/models/Ling-3.2-air")
ap.add_argument("--gguf", default="/mnt/barbara/bespoke/models/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M.gguf")
ap.add_argument("--only", default=None, help="GGUFCheckpoint --gguf-only regex (ablation); default every tensor from the GGUF")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
from quantkit import ling32
from quantkit.ling32 import Checkpoint, Head
from quantkit.ling32_gguf import GGUFCheckpoint

ids = torch.tensor([int(x) for x in open(a.ids).read().split()[: a.n]])[None]
N = ids.shape[1]


def run(ck, tag):
    ling32._blocked_eager(ck.M)
    ck.blocked_attn = True
    t0 = time.time()
    h = ck.harness(1).forward_ids(ids)
    print(f"{tag}: {N} tokens in {time.time() - t0:.0f} s", flush=True)
    return h[0]


ref_path = f"{a.out}/fp8-h-{N}.pt"
src = Checkpoint(a.model, kda_gate="softplus")
if os.path.exists(ref_path):
    href = torch.load(ref_path)
else:
    href = run(src, "fp8")
    torch.save(href, ref_path)
gck = GGUFCheckpoint(a.gguf, a.model, kda_gate="softplus", only=a.only)
hq = run(gck, "gguf" + (f" only={a.only}" if a.only else ""))
rh, qh = Head(src), Head(gck)
kl = torch.empty(N)
top1 = torch.empty(N)
tail = []
with torch.no_grad():
    for i in range(0, N, 1024):
        lr = F.log_softmax(rh.logits(href[i:i + 1024].cuda()).float(), -1)
        lq = F.log_softmax(qh.logits(hq[i:i + 1024].cuda()).float(), -1)
        kl[i:i + 1024] = (lr.exp() * (lr - lq)).sum(-1).cpu()
        top1[i:i + 1024] = (lr.argmax(-1) == lq.argmax(-1)).float().cpu()
        if i + 1024 > N - a.tail:
            tail.append(lq[max(0, N - a.tail - i):].cpu())
torch.save(torch.cat(tail), f"{a.out}/gguf-lp-tail{a.tail}-{N}.pt")
print("KL(fp8 || q4_k_m) mean %.4f median %.4f top1 %.3f" % (kl.mean(), kl.median(), top1.mean()))
print("by band of 2048:", [round(float(kl[i:i + 2048].mean()), 4) for i in range(0, N, 2048)])
print("top1 by band:   ", [round(float(top1[i:i + 2048].mean()), 3) for i in range(0, N, 2048)])
