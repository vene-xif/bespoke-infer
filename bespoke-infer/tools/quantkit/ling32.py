"""Ling-3.2-air (`bailing_moe_v3`, inclusionAI) loaded one decoder layer at a time from its FP8 checkpoint.

Plan: bespoke-infer/cores/vene-ling32-cuda/plans/ling32-core.md (P0.3). The KDA / gated-MLA / norm code is inclusionAI's own
(`modeling_bailing_moe_v3_vl.py`, loaded from the checkpoint directory as transformers remote code), so the math is
the reference math. FP8 E4M3 weights with 128 × 128 block scales (`weight_scale_inv`) are dequantized in F32 and
rounded once to BF16 (`Checkpoint.get`); `get_f32` keeps the exact F32 product for quantizers.

The MoE block is replaced by `GroupedMoE`, numerically as `BailingMoeV3SparseMoeBlock.moe_infer` (separate gate / up
linears, SwiGLU clamps, F32 routing weights, F32 weighted sum over the top-k slots, then the shared expert in BF16),
with per-expert weights so a quantizer can swap them and a recorder can observe routing.

MLA always runs inclusionAI's `eager_attention_forward`, which needs an explicit 4-D causal mask (an SDPA-style
`None` mask would make it non-causal); `Harness` builds one per batch.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import nn

PFX = "model."
FP8_BLOCK = 128

# (name, BF16 weight) -> replacement weight. Routed experts are passed stacked per layer and projection:
# "model.layers.{i}.mlp.experts.{gate,up,down}_proj", weight [E, out, in] on the GPU.
WeightFn = Callable[[str, torch.Tensor], torch.Tensor]


def _remote(path: Path):
    """inclusionAI's modeling module (transformers remote code from the checkpoint directory)."""
    # Loaded as a synthetic package (transformers' own loader breaks on the dots in "Ling-3.2-air").
    import importlib.util
    import sys
    pkg = "ling32_remote"
    if pkg not in sys.modules:
        spec = importlib.util.spec_from_loader(pkg, loader=None, is_package=True)
        mod = importlib.util.module_from_spec(spec)
        mod.__path__ = [str(path)]
        sys.modules[pkg] = mod
    return importlib.import_module(f"{pkg}.modeling_bailing_moe_v3_vl")


def _set_kda_gate(M, kda_gate: str) -> None:
    """Route inclusionAI's KDA calls through the chosen gate form (the module is shared, so this is process-wide)."""
    import fla.ops.kda as K
    if kda_gate == "lowerbound":
        M.chunk_kda, M.fused_recurrent_kda = K.chunk_kda, K.fused_recurrent_kda
        return
    if kda_gate != "softplus":
        raise ValueError(f"kda_gate {kda_gate!r}: softplus or lowerbound")

    def chunk(**kw):
        kw["safe_gate"], kw["lower_bound"] = False, None
        return K.chunk_kda(**kw)

    def recurrent(**kw):
        kw.pop("safe_gate", None)
        kw["lower_bound"] = None
        return K.fused_recurrent_kda(**kw)
    M.chunk_kda, M.fused_recurrent_kda = chunk, recurrent


def _blocked_eager(M, block: int = 1024) -> None:
    """Replace inclusionAI's eager_attention_forward by the same math over blocks of `block` query rows, causal masking
    built per block (q_len == k_len, no cache), so 20k+ token rows fit: bf16 QK^T, + mask, f32 softmax → bf16, PV."""
    import torch.nn as tnn

    def fwd(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        key = M.repeat_kv2(key, module.num_key_value_groups)
        value = M.repeat_kv2(value, module.num_key_value_groups)
        L = query.shape[-2]
        out = torch.empty(query.shape[:-1] + (value.shape[-1],), dtype=query.dtype, device=query.device)
        neg = torch.finfo(query.dtype).min
        for q0 in range(0, L, block):
            q1 = min(L, q0 + block)
            w = torch.matmul(query[..., q0:q1, :], key[..., :q1, :].transpose(2, 3)) * scaling
            mask = torch.full((q1 - q0, q1), neg, dtype=w.dtype, device=w.device).triu(q0 + 1)
            w = w + mask
            w = tnn.functional.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            out[..., q0:q1, :] = torch.matmul(w, value[..., :q1, :])
        return out.transpose(1, 2).contiguous(), None
    M.eager_attention_forward = fwd


def dequant_fp8(w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """FP8 [out, in] with block scales [ceil(out/128), ceil(in/128)] -> F32 (exact product)."""
    out, inn = w.shape
    sc = s.float().repeat_interleave(FP8_BLOCK, 0)[:out].repeat_interleave(FP8_BLOCK, 1)[:, :inn]
    return w.float() * sc


class Checkpoint:
    """Reads tensors lazily from the sharded safetensors checkpoint; FP8 weights come back dequantized."""

    def __init__(self, path: str | Path, device: str = "cuda", kda_gate: str = "softplus"):
        """kda_gate: "softplus" (default) = g = -exp(A_log) * softplus(f + dt_bias), Kimi's original form;
        "lowerbound" = g = -5 * sigmoid(exp(A_log) * (f + dt_bias)), what config.json (kda_safe_gate) and inclusionAI's
        HF / vLLM code use. Evidence for softplus on Ling-3.2-air: bespoke-infer/cores/vene-ling32-cuda/plans/ling32-core.md D7."""
        self.path = Path(path)
        self.kda_gate = kda_gate
        self.map: dict[str, str] = json.load(open(self.path / "model.safetensors.index.json"))["weight_map"]
        self.src_map = self.map  # safetensors name -> shard (subclasses may serve `map` from elsewhere)
        self.M = _remote(self.path)
        _set_kda_gate(self.M, kda_gate)
        full = self.M.BailingMoeV3VLConfig.from_pretrained(self.path)
        self.cfg = full.text_config
        self.cfg._attn_implementation = "eager"
        self.device = device  # dequantization runs here
        self._files: dict[str, object] = {}

    def raw(self, name: str) -> torch.Tensor:
        f = self.src_map[name]
        h = self._files.get(f)
        if h is None:
            h = self._files[f] = safe_open(str(self.path / f), framework="pt", device="cpu")
        return h.get_tensor(name)

    def shape(self, name: str) -> tuple:
        f = self.src_map[name]
        h = self._files.get(f)
        if h is None:
            h = self._files[f] = safe_open(str(self.path / f), framework="pt", device="cpu")
        return tuple(h.get_slice(name).get_shape())

    def is_fp8(self, name: str) -> bool:
        return name.endswith(".weight") and name[:-len("weight")] + "weight_scale_inv" in self.src_map

    def get_f32(self, name: str) -> torch.Tensor:
        """Exact F32 value of a weight (FP8 × block scale, or the stored BF16 / F32), on `self.device`."""
        t = self.raw(name)
        if self.is_fp8(name):
            return dequant_fp8(t.to(self.device), self.raw(name[:-len("weight")] + "weight_scale_inv").to(self.device))
        return t.to(self.device).float()

    def get(self, name: str) -> torch.Tensor:
        """Reference value: FP8 dequantized and rounded once to BF16; BF16 / F32 tensors unchanged."""
        if self.is_fp8(name):
            return self.get_f32(name).to(torch.bfloat16)
        return self.raw(name)

    def names(self, prefix: str) -> list[str]:
        return sorted(n for n in self.map if n.startswith(prefix) and not n.endswith("weight_scale_inv"))

    def harness(self, batch: int = 1) -> "Harness":
        return Harness(self, self.device, batch)


class GroupedMoE(nn.Module):
    """Router + routed experts + shared expert, numerically as inclusionAI's BailingMoeV3SparseMoeBlock (eval)."""

    def __init__(self, M, cfg, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_exp = cfg.num_experts
        self.top_k = cfg.num_experts_per_tok
        self.n_group, self.topk_group = cfg.n_group, cfg.topk_group
        self.scale = cfg.routed_scaling_factor
        lim = M.BailingMoeV3SparseMoeBlock._get_swiglu_limit
        self.limit = lim(getattr(cfg, "expert_swiglu_limit_list", None), layer_idx)
        self.shared = M.BailingMoeV3MLP(cfg, intermediate_size=cfg.moe_shared_expert_intermediate_size
                                        * cfg.num_shared_experts,
                                        swiglu_limit=lim(getattr(cfg, "share_expert_swiglu_limit_list", None),
                                                         layer_idx))
        E, H, I = cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size
        self.router = nn.Parameter(torch.empty(E, H), requires_grad=False)
        self.expert_bias = nn.Parameter(torch.empty(E), requires_grad=False)
        self.wg = nn.Parameter(torch.empty(E, I, H), requires_grad=False)
        self.wu = nn.Parameter(torch.empty(E, I, H), requires_grad=False)
        self.wd = nn.Parameter(torch.empty(E, H, I), requires_grad=False)
        # Optional observer: recorder(layer_idx, expert, token_idx, x_in, h_mid, y_out, weight, scores)
        self.recorder = None

    def route(self, x: torch.Tensor):
        """As BailingMoeV3Gate.forward: F32 logits, sigmoid, biased group-limited top-k, normalized × scale."""
        logits = F.linear(x.float(), self.router.float())
        scores = torch.sigmoid(logits)
        biased = scores + self.expert_bias
        T = x.shape[0]
        gs = biased.view(T, self.n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
        gi = torch.topk(gs, k=self.topk_group, dim=-1, sorted=False)[1]
        gm = torch.zeros_like(gs).scatter_(1, gi, 1)
        mask = gm.unsqueeze(-1).expand(T, self.n_group, self.n_exp // self.n_group).reshape(T, -1)
        _, top_i = torch.topk(biased.masked_fill(~mask.bool(), float("-inf")), k=self.top_k, dim=-1)
        w = torch.gather(scores, 1, top_i)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-20) * self.scale
        return scores, w, top_i

    def expert(self, e: int, xin: torch.Tensor):
        g = F.silu(F.linear(xin, self.wg[e]))
        u = F.linear(xin, self.wu[e])
        if self.limit is not None:
            g = g.clamp(max=self.limit)
            u = u.clamp(min=-self.limit, max=self.limit)
        h = g * u
        return h, F.linear(h, self.wd[e])

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        shape = hidden.shape
        x = hidden.reshape(-1, shape[-1])
        scores, w, top_i = self.route(x)
        T, K = top_i.shape
        ys = torch.empty(T, K, x.shape[-1], dtype=x.dtype, device=x.device)
        flat = top_i.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.n_exp).tolist()
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            idx = order[start:start + c]
            start += c
            tok, slot = idx // K, idx % K
            xin = x[tok]
            h, y = self.expert(e, xin)
            if self.recorder is not None:
                self.recorder(self.layer_idx, e, tok, xin, h, y, w[tok, slot], scores)
            ys[tok, slot] = y
        out = (ys.float() * w.unsqueeze(-1)).sum(dim=1).to(x.dtype)
        return (out + self.shared(x)).reshape(shape)


def load_layer(ck: Checkpoint, i: int, device: str = "cuda", weight_fn: WeightFn | None = None) -> nn.Module:
    """Decoder layer i (0-41) on `device`; MoE layers get GroupedMoE, `weight_fn` transforms routed-expert weights."""
    cfg, M = ck.cfg, ck.M
    moe = i >= cfg.first_k_dense_replace
    with torch.device("meta"):
        layer = M.BailingMoeV3DecoderLayer(cfg, i)
        if moe:
            layer.mlp = GroupedMoE(M, cfg, i)
    pfx = f"{PFX}layers.{i}."
    sd: dict[str, torch.Tensor] = {}
    for n in ck.names(pfx):
        if ".mlp.experts." in n:
            continue
        k = n[len(pfx):]
        k = (k.replace("mlp.gate.weight", "mlp.router").replace("mlp.gate.expert_bias", "mlp.expert_bias")
              .replace("mlp.shared_experts.", "mlp.shared."))
        sd[k] = ck.get(n)
    if moe:
        for p, key in (("gate_proj", "wg"), ("up_proj", "wu"), ("down_proj", "wd")):
            w = torch.stack([ck.get(f"{pfx}mlp.experts.{e}.{p}.weight").to(device)
                             for e in range(cfg.num_experts)])
            if weight_fn is not None:  # 32 experts at a time (a whole layer in F32 does not fit beside the layer)
                w = torch.cat([weight_fn(f"{pfx}mlp.experts.{p}", w[i:i + 32]) for i in range(0, w.shape[0], 32)])
            sd[f"mlp.{key}"] = w
    sd = {k: v.to(device) for k, v in sd.items()}
    # Non-persistent buffers / parameters the checkpoint does not carry must be materialized too.
    missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"layer {i}: missing {missing}, unexpected {unexpected}")
    for p in layer.parameters():
        p.requires_grad_(False)
    return layer.eval()


class Head(nn.Module):
    """Final norm + lm_head (on the GPU, BF16) and the embedding table (CPU)."""

    def __init__(self, ck: Checkpoint, device: str = "cuda"):
        super().__init__()
        cfg = ck.cfg
        self.embed = ck.get(f"{PFX}word_embeddings.weight")  # CPU [V, H] bf16
        self.norm = ck.M.BailingMoeV3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.norm.weight = nn.Parameter(ck.get(f"{PFX}norm.weight"), requires_grad=False)
        self.lm_head = ck.get("lm_head.weight").to(device)
        self.norm.to(device)

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embed[ids]

    def logits(self, h_final: torch.Tensor) -> torch.Tensor:
        return F.linear(h_final, self.lm_head)


class Harness:
    """Layer-streamed forward (same interface as quantkit.harness.Harness): hidden states [N, L, H] bf16 stay in
    pinned host memory, one layer's weights on the GPU at a time."""

    def __init__(self, ck: Checkpoint, device: str = "cuda", batch: int = 1):
        self.ck = ck
        self.device = device
        self.batch = batch
        self.rotary = ck.M.BailingMoeV3VLRotaryEmbedding(ck.cfg).to(device)
        self.head = Head(ck, device)
        self.timings: dict[str, float] = {}

    def _tick(self, key: str, t0: float) -> float:
        t = time.time()
        self.timings[key] = self.timings.get(key, 0.0) + (t - t0)
        return t

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.head.embed_ids(ids)
        return h.pin_memory() if self.device.startswith("cuda") else h

    def causal_mask(self, b: int, L: int) -> torch.Tensor:
        if getattr(self.ck, "blocked_attn", False):
            # the blocked attention masks per block; the KDA layers only need a 4-D tensor of the right shape
            return torch.zeros((1, 1, 1, L), device=self.device, dtype=torch.bfloat16).expand(b, 1, 1, L)
        m = torch.full((L, L), torch.finfo(torch.bfloat16).min, device=self.device, dtype=torch.bfloat16).triu(1)
        return m.view(1, 1, L, L).expand(b, 1, L, L)

    @torch.no_grad()
    def run_layers(self, hidden: torch.Tensor, layers=None, weight_fn: WeightFn | None = None,
                   on_layer=None) -> torch.Tensor:
        n, L, _ = hidden.shape
        layers = range(self.ck.cfg.num_hidden_layers) if layers is None else layers
        pos = torch.arange(L, device=self.device)
        for i in layers:
            t0 = time.time()
            layer = load_layer(self.ck, i, self.device, weight_fn)
            if on_layer is not None:
                on_layer(i, layer)
            t0 = self._tick("load", t0)
            for s in range(0, n, self.batch):
                e = min(s + self.batch, n)
                x = hidden[s:e].to(self.device, non_blocking=True)
                b = e - s
                pid = pos.view(1, L).expand(b, L)
                pe = self.rotary(x, pid)
                y = layer(x, attention_mask=self.causal_mask(b, L), position_ids=pid, position_embeddings=pe)[0]
                hidden[s:e].copy_(y.to("cpu"), non_blocking=False)
            torch.cuda.synchronize()
            t0 = self._tick("compute", t0)
            del layer
            torch.cuda.empty_cache()
        return hidden

    @torch.no_grad()
    def final_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(hidden)
        for s in range(0, hidden.shape[0], self.batch):
            x = hidden[s:s + self.batch].to(self.device)
            out[s:s + self.batch] = self.head.norm(x).to("cpu")
        return out

    @torch.no_grad()
    def forward_ids(self, ids: torch.Tensor, weight_fn: WeightFn | None = None) -> torch.Tensor:
        h = self.embed(ids)
        self.run_layers(h, weight_fn=weight_fn)
        return self.final_hidden(h)


@torch.no_grad()
def validate_layer(ck: Checkpoint, hidden: torch.Tensor, i: int) -> dict:
    """Our layer i (GroupedMoE) vs inclusionAI's BailingMoeV3DecoderLayer with its own MoE block, same BF16 weights.

    hidden: [b, L, H] bf16 input to layer i. Returns max |diff| and the relative RMS difference.
    """
    hz = Harness.__new__(Harness)
    hz.device, hz.ck = ck.device, ck
    hz.rotary = ck.M.BailingMoeV3VLRotaryEmbedding(ck.cfg).to(ck.device)
    b, L, _ = hidden.shape
    x = hidden.to(ck.device)
    pid = torch.arange(L, device=ck.device).view(1, L).expand(b, L)
    pe = hz.rotary(x, pid)
    mask = Harness.causal_mask(hz, b, L)
    ours = load_layer(ck, i, ck.device)
    y_ours = ours(x, attention_mask=mask, position_ids=pid, position_embeddings=pe)[0]
    moe = isinstance(ours.mlp, GroupedMoE)
    del ours
    torch.cuda.empty_cache()
    cfg, M = ck.cfg, ck.M
    with torch.device("meta"):
        ref = M.BailingMoeV3DecoderLayer(cfg, i)
    pfx = f"{PFX}layers.{i}."
    sd = {n[len(pfx):]: ck.get(n).to(ck.device) for n in ck.names(pfx)}
    missing, unexpected = ref.load_state_dict(sd, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"ref layer {i}: missing {missing[:5]}, unexpected {unexpected[:5]}")
    ref.eval()
    y_ref = ref(x, attention_mask=mask, position_ids=pid, position_embeddings=pe)[0]
    d = (y_ours.float() - y_ref.float())
    return {"layer": i, "kind": ref.attention_layer_type, "moe": moe,
            "max_abs": float(d.abs().max()), "rel_rms": float(d.pow(2).mean().sqrt() / y_ref.float().pow(2).mean().sqrt()),
            "identical": bool(torch.equal(y_ours, y_ref))}
