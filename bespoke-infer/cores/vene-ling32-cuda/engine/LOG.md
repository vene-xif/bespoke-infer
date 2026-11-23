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

## A-006 · Prompt path: chunked layer-major prefill with tensor-core GEMMs

- **Date:** 2026-11-23
- **Change:** `prefill_chunk` (LING_PF, chunks of LING_PF_CHUNK tokens): every layer over the whole chunk. `lg_gemm_*`
  (gguf.cu's gg_moe_gemm3 structure: 128 × 128 × 32 tiles, mma.m16n8k16, weight tile decoded one K step ahead) with
  Ling's Q4_K unit (min term) and an output-width guard; KDA by the token-path step / conv kernels over the chunk; MoE:
  F32 router GEMM (hy_sgemm), counting sort of the picks by expert, gathered per-expert GEMMs (gate + up as one 1,536-row
  matrix, down), weighted combine. Logits of any trailing rows (engine_kl uses all).
- **Measured:** KL vs harness row 0 (512) **0.0067** (token path 0.0070). Speed: 4,096 tokens 102 tok/s — the expert
  GEMMs read non-resident experts in place over PCIe with 4-byte loads (lg_gemm_q6_k 107 ms per call).

## A-007 · Prefill experts streamed by DMA (copy stream, double-buffered staging ring)

- **Change:** per MoE layer, experts in index order are batched so each batch holds ≤ LING_PF_STAGE (64) non-resident
  experts; a batch's experts are copied (cuMemcpyHtoDAsync on a second stream) into one half of a 2 × 64-blob ring
  while the previous batch computes from the other; events order the two streams. Prompt buffers are now allocated
  before the resident experts (larger chunks used to run out of VRAM).
- **Measured:** 4k prompt 102 → **687 tok/s**, KL bit-identical (0.006749). 16k prompt: chunk 2k 430, 4k 500, 8k 552
  tok/s — nsys (`sim/ling/pf2`, 8k chunks): the windowed MLA attention (hy_attn, 8 queries per launch) 72 % (19.9 of
  27.4 s), GEMMs 3.9 s, KDA step 1.2 s.

## A-008 · MLA prompt flash attention (non-absorbed, tensor cores)

- **Change:** `ling_fa`: causal FA2 (block = 64-query tile × head, 4 warps × 16 rows, 64-key tiles, mma.m16n8k16,
  online softmax, P re-packed in registers, V by ldmatrix.trans); d_k 192 = kv_b's 128 key rows + the shared 64-d rope,
  d_v 128, scale 192^-0.5. Keys in blocks of LING_PF_KB (4,096): q8 latent → f16 (`ling_lat_f16`) → `lg_gemm` with kv_b
  (decompression, ~8 MFLOP per key per chunk) → f16; the running M / L / O per (query, head) in global memory across
  blocks; `ling_fa_fin` divides and applies the head gate. Non-absorbed costs 320 MACs per (query, key, head) vs 1,088
  absorbed.
- **Measured:** KL row 0 (512) **0.0067**; row 4 (4,096, LING_PF_KB=1024: 4 blocks) **0.0104**. 16k prompt, 8k chunks:
  552 → **1,865 tok/s**. The 16k prompt's last-row argmax equals the token path's (14261; the windowed prompt attention of
  A-006/A-007 gave 259 — that path is gone).

## A-009 · Prefill: sync-free dense GEMMs, parallel conv, expert copy pump

- **Change:** `lg_dense_*` (dense GEMMs take the weight address as an argument: no work-list upload / host sync per GEMM);
  `ling_conv_par` + `ling_conv_tail` (the short conv in parallel over (row, channel)); the copy pump: every non-resident
  expert of every MoE layer streamed in (layer, expert) order through a ring of LING_PF_RING (12) × LING_PF_GROUP (32)
  blobs on the copy stream, each copy enqueued after the compute that frees its slot, up to a ring ahead (a stream can
  only wait on an event record already enqueued); per group: gate/up GEMM, `ling_swiglu_items`, down GEMM.
- **Measured** (8k chunks, --max-ctx 262144, 4,151 resident experts): KL row 4 (4,096, KB 1,024) 0.0111 (unchanged).
  16k prompt **2,371 tok/s** (1,865 before), 64k **1,803** (1,447 → 1,489 after the GEMM / conv change alone).
- **Note:** the 16k prompt's last row is a near-tie (" a" 16.27 vs " losing" 15.88 here; the token path has them the other
  way round, 16.70 vs 16.39): f16 GEMM vs int8 GEMV rounding at depth, not a bug.

## A-010 · Prefill: flash attention v2, f16 dense GEMMs, KDA prefetch, staged Q4_K expert GEMM — prefill parked (owner)

- **Change:** `ling_fa2` (128-query tiles, cp.async double-buffered K / V, causal warp skip): 28 → **77 TFLOPS**
  (64k, nsys `sim/ling/pf4`). Dense prompt GEMMs: matrix dequantized to f16 per call (`gg_deq_f16_*`) + Flash Next's
  `gg_hgemm2` (≈ 68 TFLOPS; LING_PF_HG=0: lg_dense). `ling_kda_step2`: next row's inputs prefetched (LING_KDA=1: v1).
  `lg_gemm2_q4_k`: Q4_K expert GEMM with weight super-blocks staged in shared memory by coalesced cp.async
  (LING_LG2=0: lg_gemm). `ling_kda_step3` (column-split, grid H × 4) written but **not validated**, opt-in LING_KDA=3.
  All of these are bit-identical to the previous path (KL row 4, 4,096, KB 1,024: 0.011084 throughout).
- **Measured prefill** (8k chunks, --max-ctx 262144, one run each): 16k 2,371 · 32k **2,695** · 64k **2,739** · 128k
  **2,247** · 256k **1,651** tok/s. The 2,000 target holds through 128k; 256k needs ≈ 131 s, takes 159 s.
- **Remaining for 256k (parked by the owner 2026-11-23, "good enough"):** (1) flash attention 77 → ~95 TFLOPS (exp2 with a
  prescaled log2e, 128-key tiles, 3 stages; ≈ −12 s at 256k); (2) KDA: validate `ling_kda_step3` or a chunked (WY) kernel
  (≈ 12 s → ~2 s); (3) expert GEMMs still ≈ 30 TFLOPS: 16k chunks (needs VRAM lent from the expert cache during prompts,
  Hy4's lending in reverse) or an hg8m-style kernel; Q6_K experts still on lg_gemm (rows not 16-byte aligned);
  (4) decompression GEMM writes f32 then converts: write f16 directly.
- **Regressions found:** (a) prompts of ≥ LING_PF_MIN (32) tokens take the prompt path, whose copy pump streams *every*
  non-resident expert (~52 GB per chunk at any chunk length): a 44-token prompt costs ~3 s (15.9 tok/s). Fix: raise
  LING_PF_MIN to ~1-2k, or pump only the routed experts for short chunks. (b) Decode lost VRAM to the prompt buffers and
  the 1.47 GB copy ring (below).
- **Decode now** (`gen` hash-map prompt, greedy, 160 tokens, short context): max-ctx 8k / chunk 2k: 5,093 resident
  (24.9 %), hit 0.762, **57.3 tok/s**; max-ctx 262k / chunk 2k: 4,760, hit 0.725, **53.1**; max-ctx 262k / chunk 8k:
  4,133, hit 0.704, **51.5** (59.2 in A-005 before the prompt path). Decode *at depth* (a long prompt then decode) is not
  measured yet.
