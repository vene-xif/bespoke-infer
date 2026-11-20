"""Layer-streamed forward: all sequences go through layer 0, then layer 1, … — only one layer's weights are on the GPU.

Hidden states for every sequence stay in (pinned) host memory between layers: [n_seq, seq_len, hidden] bf16.
"""
from __future__ import annotations

import time

import torch
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M

from .sage import Checkpoint, Head, WeightFn, load_layer


class Harness:
    def __init__(self, ck: Checkpoint, device: str = "cuda", batch: int = 4):
        self.ck = ck
        self.device = device
        self.batch = batch
        self.rotary = M.Qwen3_5MoeTextRotaryEmbedding(ck.cfg).to(device)
        self.head = Head(ck, device)
        self.timings: dict[str, float] = {}

    def _tick(self, key: str, t0: float) -> float:
        t = time.time()
        self.timings[key] = self.timings.get(key, 0.0) + (t - t0)
        return t

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """ids [N, L] -> hidden [N, L, H] bf16, pinned host memory."""
        h = self.head.embed_ids(ids)
        return h.pin_memory() if self.device.startswith("cuda") else h

    @torch.no_grad()
    def run_layers(self, hidden: torch.Tensor, layers=None, weight_fn: WeightFn | None = None,
                   on_layer=None) -> torch.Tensor:
        """Run `hidden` (host, [N, L, H]) through `layers` (default: all) in place; returns it.

        on_layer(i, layer_module) is called after layer i is loaded and before it runs (to attach recorders).
        """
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
                pos3 = pos.view(1, 1, L).expand(3, b, L)
                pe = self.rotary(x, pos3)
                y = layer(x, position_embeddings=pe, attention_mask=None,
                          position_ids=pos.view(1, L).expand(b, L))
                hidden[s:e].copy_(y.to("cpu"), non_blocking=False)
            torch.cuda.synchronize()
            t0 = self._tick("compute", t0)
            del layer
            torch.cuda.empty_cache()
        return hidden

    @torch.no_grad()
    def final_hidden(self, hidden: torch.Tensor) -> torch.Tensor:
        """Final RMSNorm of the last layer's output, [N, L, H] bf16 on the host."""
        out = torch.empty_like(hidden)
        for s in range(0, hidden.shape[0], self.batch):
            x = hidden[s:s + self.batch].to(self.device)
            out[s:s + self.batch] = self.head.norm(x).to("cpu")
        return out

    @torch.no_grad()
    def forward_ids(self, ids: torch.Tensor, weight_fn: WeightFn | None = None) -> torch.Tensor:
        """Token ids [N, L] -> final normed hidden states [N, L, H] (host bf16)."""
        h = self.embed(ids)
        self.run_layers(h, weight_fn=weight_fn)
        return self.final_hidden(h)
