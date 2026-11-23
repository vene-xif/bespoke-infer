#!/usr/bin/env python3
"""engine_kl.py — the vene-ling32-cuda engine vs the quant kit's harness on the same GGUF (plan P2 correctness gate).

Runs the harness (inclusionAI's math, every weight dequantized from the GGUF, softplus KDA gate) over rows of the eval
set, runs `vene-ling32-cuda logits` on the same tokens, and reports KL(harness || engine), top-1 agreement and the
per-band KL (so error growth along the sequence shows). Engine error only: quantization is identical on both sides.

  python engine_kl.py --rows 0 --len 512 [--bin target/release/vene-ling32-cuda]
Run on VENE with venv-ling, from the quant kit's directory on PYTHONPATH (it imports quantkit).
"""
import argparse, json, os, subprocess, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--rows", default="0")
ap.add_argument("--len", type=int, default=512)
ap.add_argument("--bin", default="/mnt/barbara/bespoke/wt-plan/target/release/vene-ling32-cuda")
ap.add_argument("--gguf", default="/mnt/barbara/bespoke/models/Ling-3.2-air-Q4_K_M/Ling-3.2-air-Q4_K_M.gguf")
ap.add_argument("--model", default="/mnt/chonker/models/Ling-3.2-air")
ap.add_argument("--ids", default="/mnt/chonker/bespoke-data/quant/ling32/eval/eval-4x4096.npy")
ap.add_argument("--work", default="/mnt/chonker/bespoke-data/quant/ling32/engine")
ap.add_argument("--cached", action="store_true", help="reuse harness logits from an earlier run")
ap.add_argument("--step", type=int, default=0, help="engine: feed one token per forward after this many prompt tokens (0: off)")
ap.add_argument("--tag", default="", help="label in the output")
a = ap.parse_args()
os.makedirs(a.work, exist_ok=True)
ids_all = np.load(a.ids).astype(np.int64)
man = [r["class"] for r in json.load(open(a.ids.replace(".npy", ".json")))["rows"]]
from quantkit.ling32_gguf import GGUFCheckpoint

for r in [int(x) for x in a.rows.split(",")]:
    ids = ids_all[r, :a.len]
    href = f"{a.work}/harness-r{r}-l{a.len}.pt"
    if not (a.cached and os.path.exists(href)):
        ck = GGUFCheckpoint(a.gguf, a.model, kda_gate="softplus")
        hz = ck.harness(1)
        h = hz.forward_ids(torch.from_numpy(ids[None]))
        lps = []
        with torch.no_grad():
            for i in range(0, a.len, 256):
                lps.append(F.log_softmax(hz.head.logits(h[0, i:i + 256].cuda()).float(), -1).cpu())
        torch.save(torch.cat(lps), href)
        del ck, hz, h
        torch.cuda.empty_cache()
    ref = torch.load(href)
    idf = f"{a.work}/ids-r{r}-l{a.len}.txt"
    open(idf, "w").write(" ".join(map(str, ids.tolist())))
    out = f"{a.work}/engine-r{r}-l{a.len}.f32"
    t0 = time.time()
    cmd = [a.bin, "logits", "--gguf", a.gguf, "--ids", idf, "--out", out, "--max-ctx", str(max(a.len, 1024))]
    if a.step:
        cmd += ["--step", "--prompt", str(a.step)]
    p = subprocess.run(cmd,
                       capture_output=True, text=True)
    sys.stderr.write(p.stderr[-2000:])
    if p.returncode:
        sys.exit(p.returncode)
    lg = torch.from_numpy(np.fromfile(out, dtype=np.float32).reshape(a.len, -1))
    le = F.log_softmax(lg.float(), -1)
    kl = (ref.exp() * (ref - le)).sum(-1)
    top1 = (ref.argmax(-1) == le.argmax(-1)).float()
    bands = [round(float(kl[i:i + 128].mean()), 5) for i in range(0, a.len, 128)]
    worst = torch.topk(kl, 5)
    print(json.dumps({"tag": a.tag, "worst_pos_kl": [(int(i), round(float(v), 3)) for v, i in zip(worst.values, worst.indices)], "row": r, "class": man[r], "len": a.len, "kl": float(kl.mean()), "kl_median": float(kl.median()),
                      "kl_max": float(kl.max()), "top1": float(top1.mean()), "kl_bands128": bands,
                      "engine_seconds": round(time.time() - t0, 1)}))
