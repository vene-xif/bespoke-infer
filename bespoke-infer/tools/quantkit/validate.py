"""Harness validation against HF transformers (plan E0.2).

`layers`: for chosen layers, run our layer (GroupedMoE, per-expert weights) and HF's own Qwen3_5MoeDecoderLayer (its
fused-expert Qwen3_5MoeSparseMoeBlock) on the same real hidden states; report max abs / relative differences.

`full`: compare the harness's final logits with HF's full model (Qwen3_5MoeForConditionalGeneration, device_map auto)
on a few short sequences: KL and top-1 agreement.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M

from .harness import Harness
from .sage import PFX, Checkpoint, load_layer


def hf_layer(ck: Checkpoint, i: int, device: str):
    cfg = ck.cfg
    with torch.device("meta"):
        layer = M.Qwen3_5MoeDecoderLayer(cfg, i)
    pfx = f"{PFX}layers.{i}."
    sd = {}
    for n in ck.names(pfx):
        if ".mlp.experts." in n:
            continue
        sd[n[len(pfx):]] = ck.get(n)
    E = cfg.num_experts
    sd["mlp.experts.gate_up_proj"] = torch.stack([
        torch.cat([ck.get(f"{pfx}mlp.experts.{e}.gate_proj.weight"), ck.get(f"{pfx}mlp.experts.{e}.up_proj.weight")])
        for e in range(E)])
    sd["mlp.experts.down_proj"] = torch.stack([ck.get(f"{pfx}mlp.experts.{e}.down_proj.weight") for e in range(E)])
    sd = {k: v.to(device) for k, v in sd.items()}
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"HF layer {i}: missing {missing}, unexpected {unexpected}")
    return layer.eval()


@torch.no_grad()
def validate_layers(ck: Checkpoint, ids: torch.Tensor, layers: list[int], device: str = "cuda") -> list[dict]:
    hz = Harness(ck, device, batch=ids.shape[0])
    h = hz.embed(ids)
    L = ids.shape[1]
    pos = torch.arange(L, device=device)
    rows = []
    for i in range(max(layers) + 1):
        if i in layers:
            x = h.to(device)
            pos3 = pos.view(1, 1, L).expand(3, x.shape[0], L)
            pe = hz.rotary(x, pos3)
            ours = load_layer(ck, i, device)
            y1 = ours(x, position_embeddings=pe, attention_mask=None, position_ids=pos.view(1, L).expand(x.shape[0], L))
            del ours
            ref = hf_layer(ck, i, device)
            y2 = ref(x, position_embeddings=pe, attention_mask=None, position_ids=pos.view(1, L).expand(x.shape[0], L))
            del ref
            d = (y1.float() - y2.float())
            dl = d - (x.float() * 0)  # residual included in both
            rows.append({
                "layer": i, "type": ck.cfg.layer_types[i],
                "max_abs": d.abs().max().item(),
                "rel_l2": (d.norm() / (y2.float() - x.float()).norm()).item(),  # vs the layer's own update
                "identical_frac": (y1 == y2).float().mean().item(),
            })
            torch.cuda.empty_cache()
        hz.run_layers(h, layers=[i])
    return rows


@torch.no_grad()
def validate_full(ck: Checkpoint, ids: torch.Tensor, device: str = "cuda", gpu_mem: str = "18GiB",
                  experts: str = "eager") -> dict:
    from transformers import Qwen3_5MoeForConditionalGeneration
    hz = Harness(ck, device, batch=ids.shape[0])
    ours = hz.head.logits(hz.forward_ids(ids).to(device)).float().cpu()
    del hz
    torch.cuda.empty_cache()
    model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
        str(ck.path), dtype=torch.bfloat16, device_map="auto",
        max_memory={0: gpu_mem, "cpu": "100GiB"}, attn_implementation="sdpa",
        experts_implementation=experts)
    model.eval()
    ref = model(input_ids=ids.to(model.device)).logits.float().cpu()
    del model
    torch.cuda.empty_cache()
    lp, lq = F.log_softmax(ref, -1), F.log_softmax(ours, -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    top1 = (ref.argmax(-1) == ours.argmax(-1)).float().mean().item()
    return {"hf_experts": experts, "kl_mean": kl.mean().item(), "kl_max": kl.max().item(), "top1": top1,
            "positions": kl.numel()}
