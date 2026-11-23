# bespoke-ling32-cuda LOG

## A-001 · P2 correctness path: token windows, float activations, all experts from the pinned store

- **Date:** 2026-11-23
- **Change:** new core (plan P2). Loader: dense weights to VRAM (~2.6 GB), routed experts of layers 2-41 into one
  pinned, device-mapped host region (72.62 GB, blob per expert = gate rows | up rows | down rows), BF16 embedding
  pinned + mapped, MLA `kv_b` dequantized to F32 and split per head (absorbed attention). Forward over windows of ≤ 8
  tokens: shared float GEMVs (`gg_gemv_q4_k/q6_k`), new kernels in `kernels/ling.cu` (conv + SiLU with a 3-input tail,
  `ling_kda_step` = fla's recurrence with the softplus gate, gated RMSNorm, `ling_route` grouped top-k,
  `ling_moe_gu_f_*` with Ling's post-SiLU clamp, MLA query absorption + rope and value projection with the head-wise
  sigmoid gate), Hy4's `hy_kv_store_q8` / `hy_attn` / `hy_attn_combine` (sinks −inf), `hy_plan` / `hy_moe_dn_f_*` /
  `hy_moe_sum` for the experts. Every expert is read in place over PCIe (no VRAM residency yet).
- **Measured:** load 56 s (54 s expert store). `engine_kl.py --rows 0 --len 512`: KL vs the harness **0.0054**
  (median 0.0013, max 0.175), top-1 0.980, bands of 128: 0.0045 / 0.0035 / 0.0096 / 0.0041 (no growth). 512 tokens in
  15.3 s through the token windows (33 tok/s).
- **Status:** correct; speed work is P3.
- **Long context (4,096 tokens, `engine_kl.py --rows 4,12 --len 4096`):** prose row 4 KL **0.0108** (median 0.0031,
  top-1 0.962), flat over 32 bands of 128. Tool row 12 KL 0.113 (median 0.0096, top-1 0.926), rising to 0.3-0.6 in the
  last ~800 tokens — equal to the harness's own precision floor on that row: harness BF16 vs harness F32 (every weight
  and activation F32, same GGUF) KL **0.105** (median 0.0099, top-1 0.929, last 1k 0.275). Row 12 is chaotic (plan P1:
  0.4 % embedding noise moves the tool class by 0.07); the engine adds nothing beyond precision noise.
- Speed of this path: 4,096 tokens in 130 s (prose) / 203 s (tool) = 20-32 tok/s; every expert over PCIe.
