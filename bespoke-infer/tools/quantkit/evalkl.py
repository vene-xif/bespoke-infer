"""Exact full-vocabulary KL against a cached BF16 reference (plan E0.3, §4.1-4.2).

`make_reference` runs the BF16 model over the eval ids once and stores the final normed hidden states
([n_seq, seq_len, hidden] bf16, ~0.5 GB for 64 × 2048). `kl_against` recomputes the reference logits from them
(lm_head on the GPU) next to a candidate's final hidden states, so KL is exact over the full vocabulary and a
candidate needs only its own forward. `paired_delta` is the bootstrap comparison of two runs on the same positions.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from typing import TYPE_CHECKING

from .models import harness

if TYPE_CHECKING:  # sage needs transformers 5.x; the Ling venv has 4.56
    from .sage import Checkpoint, WeightFn


def load_ids(path: str) -> torch.Tensor:
    return torch.from_numpy(np.load(path).astype(np.int64))


@torch.no_grad()
def make_reference(ck: Checkpoint, ids_path: str, out: str, batch: int = 4, routes: str | None = None) -> dict:
    """routes: also save routing counts int64 [n_layers, n_experts] (.npy) from the GroupedMoE recorder."""
    ids = load_ids(ids_path)
    hz = harness(ck, batch)
    t0 = time.time()
    counts = None
    if routes:
        cfg = ck.cfg
        counts = torch.zeros(cfg.num_hidden_layers, cfg.num_experts, dtype=torch.int64)

        def on_layer(i, layer):
            if hasattr(layer.mlp, "recorder"):
                def rec(li, e, tok, *_):
                    counts[li, e] += tok.numel()
                layer.mlp.recorder = rec
        h = hz.embed(ids)
        hz.run_layers(h, on_layer=on_layer)
        h = hz.final_hidden(h)
    else:
        h = hz.forward_ids(ids)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(h, out)
    if counts is not None:
        np.save(routes, counts.numpy())
    return {"seconds": time.time() - t0, "timings": hz.timings, "shape": list(h.shape)}


@torch.no_grad()
def kl_against(hz, ref: torch.Tensor, cand: torch.Tensor, rows_per_step: int = 1, ref_head=None) -> dict:
    """Per-sequence mean KL(ref || cand) and top-1 agreement over all positions.

    ref_head: the reference model's head when the candidate's head differs (a fully quantized GGUF); default hz.head.
    """
    ref_head = ref_head or hz.head
    n = ref.shape[0]
    kl_seq, top1_seq = [], []
    for s in range(0, n, rows_per_step):
        hr = ref[s:s + rows_per_step].to(hz.device)
        hc = cand[s:s + rows_per_step].to(hz.device)
        lr = F.log_softmax(ref_head.logits(hr).float(), -1)
        lc = F.log_softmax(hz.head.logits(hc).float(), -1)
        kl = (lr.exp() * (lr - lc)).sum(-1)  # [rows, L]
        top1 = (lr.argmax(-1) == lc.argmax(-1)).float()
        kl_seq += kl.mean(-1).tolist()
        top1_seq += top1.mean(-1).tolist()
    return {"kl_seq": kl_seq, "top1_seq": top1_seq,
            "kl": float(np.mean(kl_seq)), "top1": float(np.mean(top1_seq))}


@torch.no_grad()
def evaluate(ck: Checkpoint, ids_path: str, ref_path: str, weight_fn: WeightFn | None, batch: int = 4,
             manifest: str | None = None) -> dict:
    ids = load_ids(ids_path)
    ref = torch.load(ref_path)
    hz = harness(ck, batch)
    t0 = time.time()
    cand = hz.forward_ids(ids, weight_fn=weight_fn)
    ref_head = None
    if getattr(ck, "reader", None) is not None:  # GGUFCheckpoint: reference logits from the source checkpoint's head
        from .ling32 import Checkpoint as Src, Head
        ref_head = Head(Src(ck.path, ck.device, ck.kda_gate), ck.device)
    res = kl_against(hz, ref, cand, ref_head=ref_head)
    res["seconds"] = time.time() - t0
    res["timings"] = hz.timings
    man = manifest or ids_path.replace(".npy", ".json")
    if Path(man).exists():
        classes = [r["class"] for r in json.load(open(man))["rows"]]
        per = {}
        for c, k in zip(classes, res["kl_seq"]):
            per.setdefault(c, []).append(k)
        res["kl_class"] = {c: float(np.mean(v)) for c, v in per.items()}
    return res


def paired_delta(a: list[float], b: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """b − a per sequence; mean, bootstrap 95 % CI over sequences, relative change vs mean(a)."""
    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"delta": float(d.mean()), "ci95": [float(lo), float(hi)], "rel": float(d.mean() / a.mean())}
