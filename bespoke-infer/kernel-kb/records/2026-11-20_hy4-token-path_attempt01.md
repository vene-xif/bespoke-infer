---
task: Hy4-Flash token-path kernel set (hy4.cu): iHC pre/post/head, RoPE, q8 latent store, MLA attention over q8 latent rows with sinks (+chunk combine), compressed indexer (pool / score / top-k select), sigmoid router (bitonic top-16), LatentMoE gate/up with SwiGLU clamp (IQ3_XXS / IQ4_XS / Q8_0, MQ 1-8 rows per expert) + gguf.cu gq_moe_dn, per-head Q8_0 GEMV (k_b / v_b), F32 GEMV, Engram rows / mix; windows of T <= 8 rows, f32 activations, int8 activations for quantized GEMVs
platform: sm86
stage: draft
state: unknown
action: Ported Maya's maya-hy4 token-path math into one CUDA file that includes the Flash Next gguf.cu for the GGUF codebooks and int8 GEMVs.
compiled: yes
correct: yes
tolerance: end-to-end KL vs Maya's token path (maya-c16.kld) median <= Maya's own path-to-path median (0.0098); mean <= 1.5 x Maya's floor
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: vene-hy4-cuda kld --base refs/hy4/base-4x4096.kld --ref refs/hy4/maya-c16.kld --chunks 2 (VENE, GPU lock)
verdict: adopted
---

## Evidence
Compiled first time with nvcc 13.2 (-O3 --use_fast_math, sm_86). End-to-end over 4,094 scored positions (2 chunks):
KL mean 0.147, median 0.0047, top-1 92.40 %, PPL 16.14 (Maya token path 16.46). Maya against itself (prompt path vs
token path): mean 0.170, median 0.0098. Per-position KL of ours vs Maya correlates 0.70 with Maya's own path-to-path
KL. Decode 10.5 tok/s end to end (no tuning).

## Why it worked or failed
The kernels reproduce the reference graph's arithmetic step by step (same reduction orders where it matters: q8 row
quantization by warp max, per-chunk online softmax merged with the sink, bitonic router with lower-index ties, radix
top-k with index-order ties). Large-KL positions are near-ties the model resolves differently under any numerics change
(Maya's own paths disagree there too).

## When to apply
Bringing up a new MoE/MLA model: port the reference engine's token-path kernels first and validate end to end against
its own token-path logits before writing fast paths; measure the reference's path-to-path KL as the floor.

## When not to apply
Performance: these are correctness-first (eager launches, f32 activations, a warp per attention head, zero-copy
expert misses). Not measured per kernel yet; ncu per kernel comes with the refine attempts.
