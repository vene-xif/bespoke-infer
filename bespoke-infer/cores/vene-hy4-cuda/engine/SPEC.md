# SPEC: vene-hy4-cuda (Hy4-Flash on sm_86)

**Version:** 1 · **Status:** adopted · **Owner review:** pending

## Purpose
All GPU work of the `vene` / Hy4-Flash bundle: GGUF linears (Q8_0, IQ3_XXS, IQ4_XS, F32), identity hyper-connections,
MLA attention (SWA ring and the compressed indexer's top-2,048 selection) over a q8 latent cache with sinks, LatentMoE
with a VRAM expert cache over a pinned host store (and later a CPU tier), Engram from the on-disk table, the head and
sampling.

## Scope
- Bundle: `vene` / Hy4-Flash / Project Maya's **Maya-M GGUF** (`/mnt/barbara/bespoke/models/Hy4-Flash-Maya-M`, shard 1
  + the Engram table shard); KV q8 at up to 262,144 tokens; config `bespoke-infer/configs/shell-vene-hy4.toml`.
- Device: RTX 3090 (sm_86, gpu-unlock), CUDA 13.2 driver API (cudarc), kernels by nvcc to a cubin; `hy4.cu` includes
  the Flash Next core's `gguf.cu` unchanged.
- Architecture: `hy_v4_flash` (bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md §1.2): 42 layers, hidden 3,072 × 4 HC streams, 12 sparse
  (32 heads, indexer) + 30 SWA (64 heads, window 512) MLA layers, 512 experts top-16 in a 1,536 latent, one shared
  expert, Engram on layers 1/11/21/31, vocab 120,832.

## Interface
`Model::load(Options)`, `Model::forward(ids, p0, want) -> logits` (the caches hold every position before p0).

## Correctness
- Oracle: KL / top-1 against Maya's log-probabilities (`refs/hy4/maya-c16.kld`: Maya's token path; `maya-c4096.kld`:
  its prompt path) on `base-4x4096.kld`, via `vene-hy4-cuda kld`. Gate: mean KL ≤ 1.5 × Maya's own path-to-path KL
  (0.17-0.27 per chunk), median ≤ Maya's median.
- Numerics follow Maya's token path: int8 activations per 32 (gq_quant) for every quantized GEMV, F32 GEMVs for F32
  weights, q8 latent rows (Q8_0 rounding with F16 scales, F16 rope part), F16 indexer rows.

## Performance
Targets (owner 2026-11-20): ≥ 50 tok/s sampled decode and ≥ 1,500 tok/s prefill at 8k / 32k / 128k / 256k. Budget:
bespoke-infer/cores/vene-hy4-cuda/plans/hy4-core.md §1.3-1.5. Measured how: the Maya head-to-head (MTP off on both until P4), interleaved, seeds 11 /
22, GPU lock.
