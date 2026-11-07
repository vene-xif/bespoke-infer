# LOG: vulkan (runtime + shaders for cherry / aux1)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Vulkan runtime + EXL3 reconstruct shader, bit-exact on RDNA2

- **Date:** 2026-11-07
- **Change:** `bespoke-vulkan`: ash 0.38 runtime (device by name, host-visible storage buffers, compute pipelines from
  SPIR-V with N buffers + push constants, synchronous dispatch). `shaders/exl3_reconstruct.comp`: same math as the
  CUDA reference kernel, f16 arithmetic native (`float16_t` fma / add) so rounding matches `__hfma` / `__hadd`.
- **Setup:** cherry, RX 6900 XT (RADV NAVI21, Mesa, Vulkan 1.4.335), 5 Flash-Next tensors (K = 7 dense, K = 3.5
  experts) fetched by range.
- **Result:** 0 mismatching f16 values out of 34.4 M (all 5 tensors).
- **Verdict:** ADOPTED (reference shader; speed irrelevant here)
- **Commit:** (this commit)

## L-002 · Sage decode engine on the 6900 XT: first end-to-end run

- **Date:** 2026-11-07
- **Change:** `rt.rs`: arenas addressed by buffer device address (Device = ReBAR-mapped VRAM, Host = GTT, Readback =
  host-cached), push-constant-only pipelines with required subgroup size 32, a recorder with a compute barrier
  after every dispatch. `sage.rs`: `qwen3_5_moe_text` decode, one command buffer per token. Shaders: batched EXL3
  (rot_in / gemv (port of CUDA batch_gemv4, shuffles, dot4 mul1 decode, f16x2 FMA) / rot_out), rmsnorm, dense f32
  gemv, conv4, GDN step, attention prep / partial / merge, router + on-GPU descriptor build, swiglu, MoE combine.
  Experts: first N per layer in VRAM (uniform, budget 12 GiB → 202/256), the rest in GTT, read zero-copy.
- **Setup:** cherry, RX 6900 XT, `Sage-A1.5-exl3-4.0bpw`, the two xcheck cases (prose 23+46, code 26+48 tokens);
  reference = our CPU forward (model L-002). `tools/xcheck/kl_dirs.py` (full-vocab KL).
- **Result:** KL vs CPU reference mean 1e-5 (prose) / <1e-5 (code), max 2e-4; top-1 100%. Decode median 21.3 /
  19.9 ms/token (46.9 / 50.2 t/s); 884 dispatches per token; experts 8080 VRAM / 2160 host. Load 115 s.
- **Verdict:** ADOPTED (baseline for speed work)
- **Reopen if:** —
- **Commit:** (this)

## L-003 · Profile; expert placement by routing frequency

- **Date:** 2026-11-07
- **Change:** GPU timestamps per dispatch (`BESPOKE_PROF=1`, per-batch labels for the EXL3 gemv). Expert placement
  from a routing-count file (hottest (layer, expert) pairs across all layers go to VRAM). The engine records its
  own routing (`route-counts.json`, VRAM hit rate). `bespoke vk-gen`: greedy generation from a prompt file.
- **Profile (L-002 placement, code case):** GPU 21.3 ms/token: MoE gate/up gemv 5.8, MoE down 3.5, GDN in 2.6,
  head 1.4, GDN out 1.0, attn qkv 0.7, attn o 0.3; gdn step 2.1; the rest < 1 each. Bandwidth: head 268 GB/s,
  GDN in 147 GB/s (of 512). With 6 GiB of experts in VRAM instead of 12, MoE time 9.3 → 22.7 ms: misses (read over
  PCIe 3.0 from GTT) cost ≈ 0.34 ms per 1% of selections — the MoE time is PCIe.
- **Placement results:**
  - JunkInfer's aux1 routing traces (26k tokens): no effect (hit rate unchanged). Their counts correlate 0.23 with
    Sage's own routing: other model or expert order. REJECTED as a source.
  - Own counts from `oracle-sets/sage-calib-prompts.json` (12 prompts × 192 greedy tokens, uniform placement run):
    hit rate 0.784 → 0.973, decode 46.3 → 63.8 t/s (median over all generated tokens, same prompts — in-sample).
- **Verdict:** ADOPTED (frequency placement); counts at `bespoke-data/calib/sage-route-counts-calib12x192.json`.
- **Reopen if:** held-out prompts show a much lower hit rate (then: dynamic cache, CUDA ExpertCache design).
- **Commit:** (this)

## L-004 · gemv v3, GDN in registers, attention per kv head, epilogue fusion

- **Date:** 2026-11-07
- **Change / result** (12 calibration prompts × 64–192 greedy tokens, frequency placement; t/s = median decode):
  - `vk-bench` on real tensors: v1 (LDS-staged x) 35–262 GB/s; v2 (x from global, 2 tiles in flight) and v3
    (4 in flight) best, v4 (8) worse. Head 378 GB/s; small batches ≈ 200 GB/s. Dispatch + barrier = 2.6 µs.
    Engine on v3: **63.8 → 78.9 t/s**, generations identical.
  - GDN step: 512 threads per head, each thread 32 state rows of one column in registers (S read once, written
    once): 2.0 → 0.36 ms/token, **→ 91.5 t/s**; KL vs CPU ref 2e-5.
  - Expert VRAM budget 12 → 13 GiB: 100.6 t/s, hit rate 0.990, but VRAM at 16.7 / 17.2 GB with the desktop and
    ASR service sharing the card (amdgpu spills to GTT beyond that). Default 12.75 GiB (a bundle parameter).
  - Decode attention per kv head (8 q heads share each K/V row read, 64-key chunks): 53 → 32 µs per layer at
    short context.
  - Epilogue fusion: residual add into rot_out, swiglu into the gate/up rotation (`gu_out`), MoE combine into
    the down rotation (`moe_out`), input RMSNorm into rot_in (recomputed per workgroup). 884 → 723 dispatches/token.
    xcheck cases: prose 86.2 → 89.3, code 98.8 → 104.6 t/s. KL vs CPU ref mean 1.4e-4 / 4e-5, max 0.0048, top-1
    100% (summation order; a near-tie routing flip is the likely max — still below our ref vs JunkInfer, 7e-4).
- **Verdict:** ADOPTED (all)
- **Commit:** (this)

## L-005 · gemv v5 (K = 4 fast path); rotation kernels: LDS beats subgroup shuffles

- **Date:** 2026-11-07
- **Finding:** `vk-bench` reads the same tensors repeatedly, so they sit in the 6900 XT's 128 MB Infinity Cache: a
  load-only variant (`stream`) moves 12.6 MB in 13 µs (≈ 970 GB/s) where v3 takes 56 µs. The gemv is
  **ALU-bound**, not memory-bound, on every K = 4 shape (even at DRAM speed, 25 µs would do).
- **Change:** v5 = v3 + K = 4 fast path: a lane's 8 windows lie in its own word and the previous lane's, so one
  shuffle and 32-bit shifts replace 6 shuffles and 64-bit shifts; mul1's 32-bit multiply split into two halves
  with 16-bit operands (full-rate 24-bit multiplies). Bit-identical to v3 (rel. err 0 on all 7 shapes).
  bench gemv time: in_proj 55.8 → 33.1 µs, out/o_proj 17.6 → 13.0, q/k/v 40.0 → 30.0, experts gate/up ×16
  33.1 → 24.1, down ×8 16.8 → 12.8; head (K = 6, generic path) unchanged at ~380 GB/s.
- **Rejected on the way:** Hadamard rotations in registers (one subgroup per 128-block, shuffle-xor stages), as
  4 blocks per workgroup or 1: rot_out 0.58 → 1.27 ms/token, rot_in 0.44 → 1.0. Engine A/B over 12 × 192 tokens:
  register rotations 105.8 t/s vs LDS rotations 119.0. Kept only for `moe_out` (subgroup per expert, LDS
  reduction): 0.46 → 0.15 ms. *Reopen if:* a different shuffle lowering (DPP) is available.
- **Also tried, no effect:** GPU-only (non-host-visible) VRAM for scratch buffers.
- **Result:** **119.0 t/s** (12 calibration prompts × 192 tokens, median); xcheck cases 101.8 / 121.8 t/s; KL vs
  CPU ref 1.3e-4 / 4e-5 (max 0.0058), top-1 100%; deterministic run to run (bit-identical logits).
- **Verdict:** ADOPTED
- **Commit:** (this)

## L-006 · Router in one subgroup; f16 dense weights with fused norm

- **Date:** 2026-11-07
- **Change:** `route`: one subgroup of 32, n/32 logits per lane, top-k by repeated subgroup argmax (no barriers).
  `dense_gemv`: f16 weights (bf16 → f16 is exact in the normal range), 8 weights per lane per step, optional fused
  (1+w) RMSNorm; the router reads `h` with the post-attention norm fused, the expert gate/up rot_in normalizes on
  the fly too, so the separate rmsnorm dispatch is gone (723 → 683 dispatches/token).
- **Rejected on the way:** gemv v6 (previous-lane word by direct load instead of shuffle): no change. v7 (mul1
  constant halves from push constants to stop NIR re-folding the split multiply; it emits v_mad_u32_u16): 5–10%
  slower. RADV ISA dump showed v5's split multiply is folded back into one v_mul_lo_u32.
- **Result:** 12 × 192 tokens: **119.0 → 124.0 t/s**. xcheck 104.2 / 127.3 t/s, KL vs CPU ref 1e-5 / <1e-5, top-1 100%.
- **Verdict:** ADOPTED
- **Commit:** (this)

## L-007 · Batched prefill for Sage; embedding gather on the GPU

- **Date:** 2026-11-07
- **Change:** `SageEngine::prefill`: micro-batches of U tokens (`BESPOKE_UBATCH`, default 256), one submission
  per layer boundary: the host routes layer l's tokens from router logits read back (top-k by repeated argmax,
  same tie rule as decode, rayon over tokens), builds row maps / work lists, then records layer l's MoE together
  with layer l+1's mixer and router. Kernels: `p_rot_in` / `p_rot_out` over row maps (fused norm, residual add,
  swiglu epilogue), `p_gemm` (32 rows × 64 cols per workgroup, 2 k-tiles × 4 n-tiles decoded into LDS per step),
  `p_gemv_rows` (multi-row gemv, 8 rows per item, for experts), `p_dense` (f16 rows), `p_conv_seq`, `p_gdn_seq`
  (T recurrent steps per dispatch, state in registers), `p_attn_prep`, `p_attn` (causal, online softmax over 64-key
  chunks), `p_combine`. Embedding: the BF16 table (1 GB) is copied to GTT at load and gathered by a shader
  (`embed`), for decode too.
- **Setup:** cherry; `design_2048` (2,048 tokens of docs/DESIGN.md, last 16 positions scored); CPU reference run
  on the same case (1,362 s).
- **Result:**
  - Fidelity vs CPU ref at 2k context: prefill (then 16 decode steps) KL mean 3.5e-4, max 0.0053, top-1 100%.
    The pure decode path on the same case: KL 2.1e-3, max 0.015 — decode's f16 x rounding in the gemv costs
    fidelity over long contexts (toggle to measure: f32 x in the decode gemv).
    Short xcheck cases with BESPOKE_UBATCH=8 (several micro-batches): KL 3e-5.
  - Speed, 2,033-token prompt: first version 286–407 t/s. Host time was the embedding (`row_f32` from the mmapped
    checkpoint: 74 ms warm / 1.5 s cold per 256 rows — random page reads). GPU gather: **673 t/s (U=256), 747 t/s
    (U=512)**. Decode also gains slightly (108.5 / 126.4 t/s on the xcheck cases).
  - MoE dominates prefill GPU time (~55%): every micro-batch re-reads the host-resident experts (2.9 GB over
    PCIe 3.0) — the reason a larger U helps. `p_gemm` vs `p_gemv_rows` for experts: same GPU time (PCIe-bound);
    rows kept (default, `BESPOKE_PF_MOE=gemm` switches).
- **Verdict:** ADOPTED. Next: layer-major prefill (experts read once per prompt, not per micro-batch).
- **Commit:** (this)

## L-008 · One source, two builds: RDNA2 (wave32, f16 math) and GCN (wave64, f32 math); first aux1 run

- **Date:** 2026-11-07
- **Change:** shaders written for 32-lane clusters (`LANE`, `VW`, `NVW`, clustered add / max / shuffle), so the
  same code runs on wave32 and wave64. `build.rs` compiles every shader twice (default and `-DGCN`: no f16
  arithmetic — f16 stays storage-only, decode and products in f32; byte sum instead of dot4); `spirv::get(name,
  gcn)`. The engine picks the build and the required subgroup size from the device (`Vk::subgroup_size`); device
  features are enabled only when supported. `--device "580#1"` picks among identical cards. Old gemv variants
  v1–v4 / v6 / v7 deleted (v5 is now `exl3_gemv`).
- **Result:** cherry (RDNA2) logits bit-identical to the previous build. aux1, one RX 580 (PCIe 3.0 x16), experts
  5.25 GiB in VRAM (3,549) and the rest in GTT (6,691): KL vs CPU ref < 1e-5, top-1 100% — first run.
  20.5 / 22.2 t/s, hit rate 0.62 (single card; the target needs both cards).
- **Verdict:** ADOPTED
- **Commit:** (this)

## L-009 · aux1 two-card pipeline: VRAM overcommit, expert loading order

- **Date:** 2026-11-07
- **Change:** routed experts load last (after every dense weight, the head and all buffers), VRAM-resident ones
  first; the engine reports device-heap usage vs budget (VK_EXT_memory_budget) and warns when over.
- **Setup:** aux1, stage 0 = RX 580 @ 05:00.0 (PCIe 2.0 x4) layers 0–16, all experts in VRAM; stage 1 = RX 580
  @ 06:00.0 (PCIe 3.0 x16) layers 17–39 + head; 12 calibration prompts × 32 tokens.
- **Result:** first two-card run 14.8 t/s (KL vs CPU ref < 1e-5): the head (allocated last) had been moved to
  GTT by amdgpu (head gemv 33.7 ms ≈ 11 GB/s). Experts last: **25.7 t/s**; card 1 still at 8.00 / 8.00 GiB.
  Card-1 expert budget 5.5 / 5.8 GiB: within budget (7.0 / 7.97), 26.1 / 26.2 t/s, hit rate 0.956 / 0.965.
- **Profile (5.8 GiB):** compute-bound on Polaris: expert gate/up 7.3 ms, GDN in 6.8 ms (≈ 55 GB/s), head 6.6 ms
  (K = 6, generic path) of 36.9 ms. No dot4, no packed f16, quarter-rate 32-bit multiplies.
- **Gap to JunkInfer (65–70 t/s with MTP, ~46–55 without):** its gfx803 mat-vecs are ~1.7× faster per weight
  (stripe-major layout, CARRYOVER J1), it runs both cards on every layer (TP2, J10) instead of a pipeline
  (~1.6×), and drafts with MTP (J9, ~1.2×). Those three are the aux1 plan.
- **Verdict:** ADOPTED (loading order, budget check). aux1 default stages: "580#0:0-17:6.5,580#1:17-40:5.8".
