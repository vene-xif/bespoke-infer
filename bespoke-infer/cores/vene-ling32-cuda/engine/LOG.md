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

## A-002 · Static VRAM residency from a calibration routing profile

- **Date:** 2026-11-23
- **Change:** `--profile` (u32 [layers][experts]; default the quant kit's routes over `calib-8x4096`, 32 × 4,096
  tokens, FP8 reference with the softplus gate → `/mnt/chonker/bespoke-data/quant/ling32/calib/profile-calib.u32`):
  experts ranked by count over all layers, copied into VRAM until 1.5 GB are left (`--reserve-mb`).
- **Measured:** 5,863 of 20,480 experts (28.6 %, 20.8 GB). Out of sample (calib profile → eval routes) a static top
  26 % per layer catches 54 % of routes. Decode (`gen`, hash-map prompt, 160 tokens, greedy) **15.5 → 23.0 tok/s**,
  prefill 30 → 51 tok/s. nsys (`sim/ling/dec1`): expert kernels 77 % of GPU time (misses read in place over PCIe).

## A-003 · Adaptive expert cache (Hy4's hy_plan2 + hy_fetch)

- **Date:** 2026-11-23
- **Change:** ported Hy4's whole mechanism unchanged (kernels from hy4.cu): decayed routing scores per expert (0.95
  per row, warm-started from the profile at 50 per layer), on a miss the lowest-score slot not used by this window is
  taken when the miss scores higher, else a staging slot (64); every miss is copied host → VRAM by `hy_fetch` before
  the expert kernels. `LING_ADAPT=0` keeps the static set.
- **Measured:** same prompt: hit rate **0.828**, decode **23.0 → 43.6 tok/s**, prefill 56 tok/s. nsys
  (`sim/ling/dec2`, per decode token): hy_fetch 8.5 ms (PCIe-bound, ~25 GB/s), dense Q4_K GEMV 5.1 ms (~430 GB/s),
  expert kernels 4.9 ms (~216 GB/s, float path), Q6_K GEMV incl. head 2.6 ms, attention 0.6 ms, rest ~1.5 ms.

## A-004 · Int8-activation GEMVs and expert kernels (gq method with a Q4_K min term)

- **Date:** 2026-11-23
- **Change:** `lq_gemv_*`, `lq_moe_gu_*`, `lq_moe_dn_*` (Q4_K, Q6_K) in ling.cu: activations quantized once per input
  by gguf.cu's `gq_quant` (int8 per 32 + f32 scale), weights unpacked to int8 words and dotted by dp4a; Q4_K's unit
  carries its min (unit · x = dx (s0 a + s1 c − m Σxq), Σxq by dp4a with 0x01010101). Router stays F32. `LING_GQ=0`:
  float path.
- **Measured:** decode **43.6 → 56.4 tok/s**, prefill 69 tok/s, hit rate 0.811. KL vs harness: row 0 (512) 0.0054 →
  **0.0070**, row 4 (4,096) 0.0108 → **0.0129** — the int8 activation cost, well below the quant's 0.089. Kept on.

## A-005 · CPU expert tier (Hy4's protocol, Q4_K / Q6_K CPU dots) — small win, kept at 0.5

- **Date:** 2026-11-23
- **Change:** `cpu_tier.rs` (Hy4's worker with a post buffer for 8 × 2,560 rows, Ling's post-SiLU clamp per layer);
  `crates/cpu`: `T_Q4_K` / `T_Q6_K` dots (Q4_K min term from per-32 activation sums; Q6_K by ggml's offset method),
  `set_swiglu_post` (opt-in; Hy4 / Flash Next unchanged), K-quants skip the type-specialized fast pipe; unit test
  `tests_kquant` (vs sdk/weights' dequantizer, ≤ 1e-4 relative) passes on VENE.
- **Measured** (`gen` hash-map prompt, reserve 700 MB, 32 staging, one run each): CPU off 57.5 tok/s (hit 0.819); PCIe
  share 0.6 → 57.2 (hit 0.747); **0.5 → 59.2** (hit 0.745; 158 µs per CPU expert, 246 µs per post); 0.4 → 51.9; 0.3 →
  44.9. CPU-served misses are not admitted to VRAM, so the hit rate falls; the CPU (~20 GB/s from DDR4 per expert) is
  barely faster than PCIe, and the GPU waits for it each layer.
- **Learned:** decode is bound by ~8 ms/token of miss traffic serially on top of ~9.6 ms of GPU compute; neither PCIe
  nor the CPU tier can absorb ~58 misses/token. Overlap needs more tokens per pass (MTP drafts, P4) or fewer misses.
  Next-layer pre-gating is not worth porting (Hy4 H-013: ~10 % recall).
