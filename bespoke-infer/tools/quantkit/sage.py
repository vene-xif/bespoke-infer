"""Sage A1.5 (Qwen3.5-MoE text model) loaded one decoder layer at a time.

The attention / Gated DeltaNet / norm code is HF transformers' own (`modeling_qwen3_5_moe`), so the math is the
reference math. The MoE block is replaced by `GroupedMoE`, which holds the routed experts as per-expert weights so a
quantizer can swap any expert weight and a recorder can observe routing, expert inputs and outputs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeConfig

PFX = "model.language_model."

# A weight transform: (name, BF16 weight) -> replacement weight (same shape). Used for fake quantization. Routed
# experts are passed stacked per layer and projection: name "<pfx>layers.{i}.mlp.experts.{gate,up,down}_proj",
# weight [E, out, in] on the GPU.
WeightFn = Callable[[str, torch.Tensor], torch.Tensor]


class Checkpoint:
    """Reads tensors lazily from a sharded safetensors checkpoint."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.map: dict[str, str] = json.load(open(self.path / "model.safetensors.index.json"))["weight_map"]
        self.cfg = Qwen3_5MoeConfig.from_pretrained(self.path).text_config
        self.cfg._attn_implementation = "sdpa"
        self._files: dict[str, object] = {}

    def get(self, name: str) -> torch.Tensor:
        f = self.map[name]
        h = self._files.get(f)
        if h is None:
            h = self._files[f] = safe_open(str(self.path / f), framework="pt", device="cpu")
        return h.get_tensor(name)

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.map if n.startswith(prefix))


class GroupedMoE(nn.Module):
    """Router + routed experts + gated shared expert, numerically as HF's Qwen3_5MoeSparseMoeBlock.

    Experts are processed in ascending index order and accumulated with index_add_ in the activation dtype, as HF
    does, so BF16 results match the reference bit for bit or nearly so.
    """

    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_exp = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.router = nn.Parameter(torch.empty(cfg.num_experts, cfg.hidden_size), requires_grad=False)
        self.shared = M.Qwen3_5MoeMLP(cfg, intermediate_size=cfg.shared_expert_intermediate_size)
        self.shared_gate = nn.Linear(cfg.hidden_size, 1, bias=False)
        # Routed experts, stacked: gate+up fused [E, 2I, H] (gate rows first, as HF), down [E, H, I].
        E, H, I = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.inter = I
        self.wgu = nn.Parameter(torch.empty(E, 2 * I, H), requires_grad=False)
        self.wd = nn.Parameter(torch.empty(E, H, I), requires_grad=False)
        # Optional observer: called as recorder(layer_idx, expert, token_idx, x_in, h_mid, y_out, gate_w, router_probs)
        self.recorder = None

    def route(self, x: torch.Tensor):
        logits = F.linear(x, self.router)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        top_v, top_i = torch.topk(probs, self.top_k, dim=-1)
        top_v = (top_v / top_v.sum(dim=-1, keepdim=True)).to(logits.dtype)
        return probs, top_v, top_i

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        shape = hidden.shape
        x = hidden.reshape(-1, shape[-1])
        shared = self.shared(x)
        probs, top_v, top_i = self.route(x)
        out = torch.zeros_like(x)
        flat = top_i.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.n_exp).tolist()
        tok_all = order // self.top_k
        slot_all = order % self.top_k
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            tok = tok_all[start:start + c]
            slot = slot_all[start:start + c]
            start += c
            xin = x[tok]
            g, u = F.linear(xin, self.wgu[e]).chunk(2, dim=-1)
            h = F.silu(g) * u
            y = F.linear(h, self.wd[e])
            w = top_v[tok, slot, None]
            if self.recorder is not None:
                self.recorder(self.layer_idx, e, tok, xin, h, y, w, probs)
            out.index_add_(0, tok, (y * w).to(out.dtype))
        shared = torch.sigmoid(self.shared_gate(x)) * shared
        return (out + shared).reshape(shape)


def load_layer(ck: Checkpoint, i: int, device: str = "cuda", weight_fn: WeightFn | None = None) -> nn.Module:
    """One decoder layer on `device`, with GroupedMoE; `weight_fn` (if given) transforms each routed-expert weight."""
    cfg = ck.cfg
    with torch.device("meta"):
        layer = M.Qwen3_5MoeDecoderLayer(cfg, i)
        layer.mlp = GroupedMoE(cfg, i)
    pfx = f"{PFX}layers.{i}."
    sd: dict[str, torch.Tensor] = {}
    for n in ck.names(pfx):
        if ".mlp.experts." in n:
            continue
        k = n[len(pfx):]
        k = (k.replace("mlp.gate.weight", "mlp.router")
              .replace("mlp.shared_expert.", "mlp.shared.")
              .replace("mlp.shared_expert_gate.", "mlp.shared_gate."))
        sd[k] = ck.get(n)
    E = cfg.num_experts
    stacks = {}
    for p in ("gate_proj", "up_proj", "down_proj"):
        w = torch.stack([ck.get(f"{pfx}mlp.experts.{e}.{p}.weight") for e in range(E)]).to(device)
        if weight_fn is not None:
            # One call per (layer, projection) with all experts stacked: [E, out, in].
            w = weight_fn(f"{pfx}mlp.experts.{p}", w)
        stacks[p] = w
    sd["mlp.wgu"] = torch.cat([stacks["gate_proj"], stacks["up_proj"]], dim=1)
    sd["mlp.wd"] = stacks["down_proj"]
    sd = {k: v.to(device) for k, v in sd.items()}
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"layer {i}: missing {missing}, unexpected {unexpected}")
    for p in layer.parameters():
        p.requires_grad_(False)
    return layer.eval()


class Head(nn.Module):
    """Final norm + lm_head (on the GPU) and the embedding table (kept on the CPU)."""

    def __init__(self, ck: Checkpoint, device: str = "cuda"):
        super().__init__()
        cfg = ck.cfg
        self.embed = ck.get(f"{PFX}embed_tokens.weight")  # CPU, [V, H] bf16
        self.norm = M.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm.weight = nn.Parameter(ck.get(f"{PFX}norm.weight"), requires_grad=False)
        self.lm_head = ck.get("lm_head.weight").to(device)
        self.norm.to(device)

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed[ids]

    def logits(self, h_final: torch.Tensor) -> torch.Tensor:
        """h_final = output of the final norm."""
        return F.linear(h_final, self.lm_head)
