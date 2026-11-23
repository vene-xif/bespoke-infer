# SPEC: vene-ling32-cuda (Ling-3.2-air on sm_86)

**Version:** 1 · **Status:** draft (P2) · **Owner review:** pending

## Purpose
All GPU work of the `vene` / Ling-3.2-air bundle: K-quant linears (Q4_K / Q6_K, F32 router), KDA (short conv, the
recurrent delta rule with the softplus gate, gated RMSNorm), gated MLA over a q8 latent cache, grouped-routing MoE with
routed experts in a pinned host store (VRAM-resident subset from P3), the head and sampling.

## Scope
- Bundle: `/mnt/barbara/bespoke/models/Ling-3.2-air-Q4_K_M/` — our own GGUF (`quantkit gguf`, arch `ling32`, HF tensor
  names, experts stacked per layer, BF16 embedding, `ling32.kda_gate = softplus`), tokenizer and chat template beside it.
- Device: RTX 3090 (sm_86), CUDA driver API (cudarc); `ling.cu` includes the Hy4 core's `hy4.cu` and the Flash Next
  core's `gguf.cu` unchanged.
- Architecture (plan §1.1): 42 layers (35 KDA + 7 MLA at 5, 11, …, 41), hidden 2,560, 2 dense FFN layers, 40 MoE
  layers (512 experts × 768, top-8 of 4 groups of 8, sigmoid + bias, × 2.5, one shared expert), SwiGLU clamps on
  layers 34-41, vocab 157,184. MTP layer 42 and vision not used (D6).

## Interface
`Model::load(Options)`, `Model::forward(ids, want) -> logits` (appends at `n_past`), `Model::reset()`.

## Correctness
- Oracle: the quant kit's harness on the same GGUF (`quantkit.ling32_gguf.GGUFCheckpoint`, inclusionAI's modeling code,
  softplus gate): `bespoke-infer/tools/ling32/engine_kl.py`. Gate: mean KL ≤ 0.01 and no growth along the sequence.
- Model quality: the GGUF vs the FP8 checkpoint is the quant kit's number (plan P1), not the engine's.

## Performance
Targets (owner 2026-11-23, D1): ≥ 80 tok/s sampled decode, ≥ 2,000 tok/s prefill, 256k context.
