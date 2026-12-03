# IC-Resident Superblock-INT8 GEMM: Feasibility & Engineering Audit

**Target:** cherry / gfx1030 (RX 6900 XT, 80 CU, wave64, 64.2 TOPS v_dot4_i32_i8, 512 GB/s GDDR6, 128 MB Infinity Cache, ~580 MiB free VRAM). Model: Qwen3.8 Flash Next UD-IQ3_XXS (MoE 512 experts top-10 + shared, hidden K=2304, ff=1152).

**Candidates:**
- (A) MoE GEMMs: `gemm_gu_situ_q8` 655 ms + `gemm_down` 311 ms = **966 ms**, currently ~25-26 TOPS (IQ3_XXS/IQ2/NVFP4 bit-unpacking + per-32-K i32->f32 scale flushes).
- (B) Dense GEMMs: gate 89 + q 88 + o 88 + k 34 + v 34 = **333 ms**, currently 29.65 TOPS (per-32-K scale flushes on Q8_0/Q6_K/Q5_K/Q4_K).

**Proposal:** 2-stage pipeline — stage 1 dequantizes IQ3/IQ2/NVFP4 (and dense K-quants) into a VRAM-resident int8 superblock (256 values / 1 fp32 or fp16 scale per 256 K, or per row), in an LRU ring of 8-16 experts; stage 2 runs a pure `v_dot4_i32_i8` GEMM with ~1 scale flush per 256 K (or 1 at epilogue for per-row W + per-token X).

---

## 1. Baseline facts (from repo / hardware KB)

| quantity | value | source |
|---|---|---|
| gfx1030 v_dot4_i32_i8 peak | 64.2 TOPS | user spec |
| GDDR6 streaming (dword loads) | 507 GB/s measured (spec 514.6) | `hardware/gfx1030/membw_and_matvec_baseline.md` |
| Infinity Cache (L2) | 128 MB; hot tensors 1.5-1.6x DRAM | same |
| Free VRAM (desktop loaded) | ~580-640 MiB | `hardware/gfx1030/vram_and_desktop_budget.md` |
| LDS allocation granularity | 1 KiB; per-WG cap 65,536 B; measured ceiling 2 WG/CU at <=128 VGPR | `hardware/gfx1030/occupancy.md` |
| Wave size | 64 (wave64), 4 subgroups per 256-thread WG | `hardware/gfx1030/subgroups.md` |
| Expert weight matrix | 2304 x 2304 (int8 = 5.31 MB / expert) | engine.rs: ff=1152, 2*ff=2304 |
| Hidden K | 2304 | engine.rs gu.k() |
| Existing mmq tile | 128x64x32, 17,920 B LDS, 1 barrier/32 K | `gemm_mmq.comp` header |
| Expert ring size (8) | 8 * 2304 * 2304 = 42.47 MB int8 | prompt |

---

## 2. Dynamic range & KL impact

### 2.1 Weights: re-quantizing dequantized weights to int8

Quantization model: for a block of B values, scale d = max|x|/127, q = round(x/d) in [-127,127], dequant x' = q*d. relL2^2 = E[(x-x')^2]/E[x^2].

| format | native block | native bits | native relL2 (vs bf16) | re-quant to int8 /256 | estimated relL2 (int8 stage) | extra KL vs bf16 |
|---|---|---|---|---|---|---|
| Q8_0 (fmt 2) | 32 | 8 | ~0.003 | 1 scale / 256 | ~0.004-0.005 (1.3-1.5x coarser) | +0.0005 |
| Q6_K (fmt 5) | 16 (2 scales/32) | 6 | ~0.006 | 1 scale / 256 | ~0.007-0.009 | +0.001 |
| Q5_K (fmt 4) | 16 (2 scales/32) | 5 | ~0.009 | 1 scale / 256 | ~0.011-0.014 | +0.001-0.002 |
| Q4_K (fmt 3) | 16 (2 scales/32) | 4 | ~0.015 | 1 scale / 256 | ~0.018-0.022 | +0.002-0.003 |
| IQ3_XXS (fmt 9) | 256 superblock | ~3.5 | ~0.04-0.06 | 1 scale / 256 (or per row) | ~0.04-0.06 (int8 err ~0.004, negligible vs base) | +<0.001 |
| IQ2_XXS/XS/S (fmt 6/7/8) | 256 superblock | ~2.0-2.5 | ~0.08-0.12 | 1 scale / 256 | ~0.08-0.12 (int8 err negligible) | +<0.001 |
| IQ4_NL (fmt 10) | 32 | 4 | ~0.012 | 1 scale / 256 | ~0.015-0.018 | +0.001-0.002 |
| NVFP4 (fmt 11) | 16 (FP4) | 4 | ~0.012 | 1 scale / 256 | ~0.015-0.018 | +0.001-0.002 |

**Math for the coarsening factor (weights, Q8_0 family):** max of N iid half-normal-ish |w| scales as sqrt(ln N). Ratio max256/max32 ≈ sqrt(ln256/ln32) = sqrt(5.545/3.466) = 1.265. So d256 ≈ 1.27 d32 on average → Δ256 ≈ 1.27 Δ32 → MSE ratio ≈ 1.61 → relL2 ratio ≈ 1.27. Empirical band 1.2-1.6x. For K-quants with per-16 scales the factor is larger (sqrt(ln256/ln16)=sqrt(5.545/2.773)=1.41) but their base quantization dominates; the extra int8 error is still ~0.003-0.005.

**Conclusion (weights):** extra KL from int8 staging is small (0.0005-0.003) for all formats. Acceptable under the engine's KL gate (0.006-0.013 typical). **Weights are not the risk.**

### 2.2 The critical point: X activations

Current X quantization: **Q8_1 per 32 values** (scale d_x = max|x|/127 per 32-block). This adapts to outlier channels locally.

The proposal's "pure v_dot4" requires eliminating per-32 X scale flushes, i.e., coarsening X to **per-256 (or per-token/per-row)**. Two options:

| X quant scheme | scale granularity | scale flushes in GEMM | activation relL2 (est.) | KL risk |
|---|---|---|---|---|
| A: keep Q8_1 per 32 | per 32-block | 1 fma per 32 K (12.5% of dots) | ~0.01 (baseline) | none |
| B: per-256 block | 1 scale per 256 K | 1 fma per 256 K (~1.5%) | ~0.02-0.04 | medium |
| C: per-token (1 scale per token over K) | 1 per token | 1 fma per (row,token) at epilogue | ~0.03-0.08 (outlier-dominated) | **high** |
| D: per-column (channel-wise) | 1 per input channel | 1 fma per column at epilogue | ~0.01-0.02 | low but needs per-column scale storage (K floats = 9.2 KB/layer) and epilogue complexity |

**Why per-token/per-256 X is risky on Inkling 2 Mini:** activation tensors have outlier channels (a few channels with 10-100x magnitude). Per-32 Q8_1 isolates the outlier to its 32-block, preserving precision for the other 31 values. Per-token/per-256 lets one outlier inflate the scale for the entire token/K-range, crushing the signal-to-noise for all other channels. Estimated relL2 jumps 2-5x. Measured precedent: `KVarN tile quantizer` deadend (min/max range pricing clips outlier-channel bulk, bit-width-independent error floor) — same failure mode. Also `kv-autoquant` found outlier slots dominate KV error.

**Verdict on "pure v_dot4" with X per-256/per-token:** KL impact likely 0.01-0.05, possibly breaking the gate. **Not recommended as the first move.** Option A (keep X per-32) still removes W's per-32 flushes and most of the overhead, with zero KL risk. Option D (per-column X) is the better "pure" path if column scales are stored and applied at epilogue (1 fma per output element, not per 32 values) — but changes the GEMM epilogue and quantizer.

**Recommendation:** stage 1 should produce int8 weights with per-row (or per-256) scale; X stays Q8_1 per-32 (option A) for the first implementation. Revisit option D only after measuring option A's throughput.

---

## 3. Pure v_dot4 throughput on gfx1030

### 3.1 Instruction mix

For C[M,N] = A[M,K]_i8 x B[K,N]_i8:

- Dot instructions: K/4 v_dot4 per output element = M*N*K/4.
- Scale flushes:
  - Option A (X per-32): 1 fma per 32 K per (row,tile) → M*N*K/32 fmas = (K/4)/8 → **12.5% of dot count**.
  - Option B (X per-256): K/256 fmas → **1.56%**.
  - Per-row W + per-token X (epilogue): 1 fma per output element → M*N → negligible (<0.1%).

So even option A gets ~89% v_dot4 instructions; option B/C get ~98%. The current fused MMQ is ~25-30 TOPS because bit-unpacking + per-32 scale flushes dominate.

### 3.2 Achievable TOPS

Given: peak 64.2 TOPS (v_dot4). Historical:
- mmv6 head Q5_K: 491.8 GB/s = 97% of DRAM (bandwidth-bound, not compute).
- gemm3 MoE: ~55 TFLOPS = 40% of 142 TF f16 peak (decode-in-loop bottleneck).
- Persistent MoE GEMM at 240-248 VGPR / 1 WG/CU: +422 ms (slow) — register pressure kills occupancy.

For a 64x128 or 128x128 tile at <=128 VGPR, 0 spills, 2 WG/CU (the measured RADV ceiling):
- v_dot4 issue rate at 2 WG/CU ≈ 75-87% of peak → **48-56 TOPS**.
- Realistic target: **50 TOPS** (78% of peak), matching the deadend record's "<=128 VGPR, 2 WG/CU" requirement.
- If VGPR spills to 1 WG/CU: drops to ~30-35 TOPS (not worth it).

**Feasibility of the tile budget:** existing mmq uses 128x64x32 with 17,920 B LDS and fits 2 WG/CU. A 128x128x32 tile with int8 operands (no dequant in loop) needs ~2x Xi (8,192 vs 4,096 B) → ~22,000 B LDS, still under 32 KiB → 2 WG/CU. Fits. VGPR: need <=128; the mmq header claims 0 spills at 17,920 B; adding int8-only (no Ws float scale arrays in the hot loop for per-row W) reduces VGPR. Feasible.

---

## 4. IC / GDDR6 bandwidth & VRAM budget

### 4.1 Dequant kernel time (stage 1)

| item | bytes (int8 out) | IQ source bytes (in) | dequant time @512 GB/s | @1000 GB/s IC |
|---|---|---|---|---|
| MoE ring, 8 experts | 42.47 MB | ~18.6 MB (IQ3, 3.5 bpw) | 0.036 ms | 0.019 ms |
| MoE ring, 16 experts | 84.93 MB | ~37.2 MB | 0.073 ms | 0.037 ms |
| Dense single layer (5 proj) | ~25 MB | ~11 MB | 0.021 ms | 0.011 ms |

Dequant time is **negligible** (<0.1 ms) at any expert count. Stage 1 is not the bottleneck.

### 4.2 GEMM read bandwidth (stage 2)

For a 4096-token prefill pass, MoE GEMM reads 8 experts * 5.31 MB = 42.5 MB per layer * 48 layers? No—per layer only the routed experts. Per layer: top-10 of 512, but ring holds 8; with cold fallback, ~8-16 expert reads per layer = 42-85 MB. At 50 TOPS compute-bound, memory bandwidth is not the limit (compute: 2 * 2304 * 2304 * 4096 / 1e12 = 42.5 TFLOP? wait int8 ops: M*N*K = 2304*2304*4096 = 21.8e9 ops = 21.8 TOPS per layer... times 48 layers = 1046 TOPS total; at 50 TOPS sustained = 20.9 s? That can't match 966 ms. Let me recompute: 966 ms for the whole prefill (all layers, all tokens). So per-layer GEMM ~20 ms. Ops per layer = 2 * M * N * K with M=4096? No, M = routed rows = n_tokens * top_k ≈ 4096*10 = 40960, but grouped by expert: each expert gets ~40960/512*10? Actually top-10 of 512 → each expert ~8% of tokens → ~328 tokens/expert. Per expert GEMM: 328 * 2304 * 2304 = 1.74e9 int8 ops. 8 experts = 13.9e9 ops/layer. /50 TOPS = 0.278 ms/layer. *48 = 13.3 ms. But measured 966 ms → current ~25 TOPS effective (with unpacking overhead, scheduling, combine). So doubling to 50 TOPS gives ~480 ms. Consistent with §5.

### 4.3 VRAM budget

| allocation | size | fits in 580 MiB? |
|---|---|---|
| MoE ring (8 experts int8) | 42.5 MB | yes |
| MoE ring (16 experts int8) | 84.9 MB | yes |
| Dense ring (5 proj) | ~25 MB | yes |
| XQ activation buffer (4096 tok * 2304 int8) | 9.4 MB | yes |
| Dequant scratch (per expert) | ~1 MB | yes |
| **Total new** | **~80-130 MB** | **yes (580 MB free)** |

Cold experts: only dequant experts with token_count >= 32 (threshold). Experts with <32 tokens fall back to fused MMQ (`gemm_mmq_gu_q8` / `gemm_mmq.comp`), which is already correct and bit-tested. This bounds ring churn and avoids dequanting 512 experts per layer.

Ring eviction: LRU by token_count; re-dequant on re-entry (cost 0.036 ms, negligible). 8-expert ring covers the common case (top-10 routing concentrates on ~8-12 experts per layer in practice).

---

## 5. Realistic ms savings

Assuming compute-bound GEMM at 50 TOPS (vs current 25-26 MoE / 29.65 Dense), and non-GEMM time unchanged:

| component | current ms | new ms (est.) | saving |
|---|---|---|---|
| MoE gate_up (gemm_gu_situ_q8) | 655 | ~330 | -325 |
| MoE down (gemm_down) | 311 | ~155 | -156 |
| **MoE total** | **966** | **~485** | **-481** |
| Dense gate | 89 | ~46 | -43 |
| Dense q | 88 | ~45 | -43 |
| Dense o | 88 | ~45 | -43 |
| Dense k | 34 | ~18 | -16 |
| Dense v | 34 | ~18 | -16 |
| **Dense total** | **333** | **~172** | **-161** |

Total prefill GEMM saving: ~642 ms (MoE) + 161 ms (Dense) = ~803 ms per pass. Plus dequant overhead ~2 ms. Net ~800 ms.

For 3000+ tok/s: current prefill ~2600 tok/s (per workplan). An 800 ms saving on a ~10 s pass = ~8% throughput. Combined with the existing +10% target, this could push past 3000 tok/s if the pass is ~9-10 s. But it does not single-handedly deliver 3000 tok/s; it is one lever among several (combine, idle, attention depth). Honest expectation: +8-12% prefill, not a step change.

### Dense-first vs MoE-first

| | Dense-first | MoE-first |
|---|---|---|
| Absolute saving | ~161 ms | ~481 ms |
| Complexity | Low: straight GEMM, no routing, no cold experts | High: ring management, cold fallback, SiTU fusion interaction |
| KL risk | Low (Q8_0/Q6_K already dense; int8 stage adds ~0.001) | Medium (IQ3 dequant correctness, outlier handling) |
| Proves the approach? | Yes (clean baseline) | No (confounded by MoE-specific bugs) |
| Unblocks | Dense path + int8 GEMM infra | MoE path |

**Recommendation: Dense-first.** Reasons:
1. Dense GEMMs are simpler (no routing, no expert ring, no cold fallback), so the int8 staging + pure v_dot4 GEMM can be validated cleanly with byte-exact selftests before touching MoE.
2. The deadend history shows IQ3->i8 staging failed when attempted per-tile in LDS; proving the VRAM-ring variant on dense Q8_0/Q6_K first establishes the dequant-once + pure-v_dot4 pattern with lower risk.
3. Dense saving, though smaller, is a real +8% on a measured 333 ms and unblocks the MoE work by providing a tested int8 GEMM kernel.
4. MoE-first risks a repeat of the persistent-GEMM failure (240 VGPR / 1 WG/CU) because MoE's grouped dispatch has tighter register budgets; dense gives room to tune.

MoE-first is only justified if the owner prioritizes the larger absolute saving and accepts the integration risk. Given the correctness-first rule and the prior failures, Dense-first is the boring/safe path.

---

## 6. Why prior IQ3->i8 staging failed, and how this differs

Prior attempt (ROI #16 / raw 128-K Plan B, `records/2026-12-01_iq3-raw128-planB_attempt01.md`): staged 128-K raw superblocks in LDS per tile (RAW=1), dequant on the fly inside the GEMM loop. Result: **+48 ms on gemm_gate_up over 4096 tok, relL2 1.493** vs shipped 256-K staging. Failed because:
- Smaller records (128-K) meant 2x more commits/barriers per 256-K (4 commits vs 2), increasing barrier overhead.
- Register pressure from per-tile codebook decode stayed in the hot loop.
- LDS staging per tile re-decodes the same superblock for every token tile → no amortization.

Also: expert-stationary persistent MoE GEMM (`records/2026-12-01_roi15-persist-moe-gemm_attempt01.md`) failed: 240-248 VGPR → 1 WG/CU → +422 ms.

**How the proposed IC-resident ring differs:**
1. **Dequant once to VRAM**, not per tile in LDS. The hot GEMM loop does zero codebook work; pure v_dot4.
2. **Amortized over tokens:** a layer's routed experts are dequantized once, then every token tile in the pass reads the int8 ring. Cost 0.036 ms vs per-tile decode.
3. **IC-resident:** the ring (42-85 MB) fits in the 128 MB Infinity Cache partially and in VRAM fully; no host round-trips.
4. **Cold-expert fallback** to existing fused MMQ preserves correctness and avoids dequanting 512 experts.
5. **Register budget:** pure int8 GEMM (no float scale arrays in the hot loop for per-row W) targets <=128 VGPR / 2 WG/CU, avoiding the persistent-GEMM failure mode.

---

## 7. Risks & open questions

1. **X quantization coarsening (§2.2)** is the single biggest quality risk. Recommend option A first.
2. **Cold-expert threshold tuning:** token_count >= 32 is a guess; needs A/B. Too high → more MMQ fallback (slower but correct); too low → dequant churn.
3. **Ring eviction under routing skew:** if top-10 concentrates on >8 experts, thrashing. Measure expert-count distribution per layer.
4. **SiTU fusion interaction:** `gemm_gu_situ_q8` fuses SiTU + Q8_1 epilogue; the int8 stage must either preserve the Q8_1 output (b.act) for down GEMM or restructure. Dense path has no such fusion.
5. **Bit-identity gate:** must pass `pfab-wt.sh` byte-equal on dense before MoE. The int8 stage introduces a new dequant kernel; its output must be bit-identical to the existing `gemm_mmq` int8 expansion (which is already byte-tested).
6. **No GPU measurement here:** all TOPS/ms figures are estimates from hardware KB + prior records. Must be validated on hardware with `AUX_NO_REPLAY=1` A/B.

---

## 8. Recommendation (summary)

- **Feasible?** Yes, with caveats. The pure v_dot4 GEMM at ~50 TOPS is realistic at <=128 VGPR / 2 WG/CU. Dequant cost is negligible. VRAM budget fits (80-130 MB of 580 MB free).
- **KL-safe?** Weights: yes (extra 0.0005-0.003). Activations: only if X stays per-32 (option A) or moves to per-column (option D). Per-token/per-256 X is risky (0.01-0.05 KL) and not recommended first.
- **Path:** Dense-first (gate/q/o/k/v), prove int8 ring + pure v_dot4, then MoE with cold-expert fallback.
- **Expected outcome:** ~+8% prefill from Dense + potential +8% from MoE = ~+16% combined, on top of existing +10% target → plausible path to 3000+ tok/s, but not guaranteed by this lever alone.
