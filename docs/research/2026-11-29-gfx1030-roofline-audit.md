# gfx1030 roofline audit — `cherry-inkling2-vulkan` (RX 6900 XT)

Date: 2026-11-29. Scope: `bespoke-infer/cores/cherry-inkling2-vulkan`, Inkling-2-Mini
`UD-IQ3_XXS` (the real GGUF is a mixed IQ2/IQ3/NVFP4/Q8_0/Q6_K/Q5_K/Q4_K file, not a single
IQ3_XXS encoding), AMD Radeon RX 6900 XT, `gfx1030`, RADV/ACO Mesa 26.0.8.

All byte and FLOP numbers below are computed from the GGUF tensor table itself
(`/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, 744 tensors) and from the
engine's actual dispatch schedule (`engine/src/engine.rs`), not from nominal model shapes.
Formulas and the extraction method are in §9 so every number can be re-derived.

Nominal hardware (owner-supplied premise, verified where possible):

| resource | value | basis |
|---|---:|---|
| FP32 FMA | 23.04 TFLOPS | 80 CU × 64 lanes × 2 FLOP × 2.25 GHz |
| packed FP16 (`v_pk_fma_f16`, f16 accumulate) | 46.08 TFLOPS | 2× FP32, AMD 2:1 |
| INT8 (`v_dot4_i32_i8`) | 46.08 TOPS | 2× FP32 nominal; see §5.2 for the issue-rate caveat |
| GDDR6 streaming | 507 GB/s measured | `kernel-kb/hardware/gfx1030/membw_and_matvec_baseline.md` (spec 514.6) |
| Infinity Cache (128 MB) | ~771 GB/s measured | same file; applies only to tensors that stay hot |

---

## 1. Execution graph: exactly 48 logical layer passes

`model.rs:83` pins the shape: `n_embd=2304, n_layer=24, n_head=24, n_kv=8, hd=128, n_exp=128,
top_k=8, ff=1152, window=1024, block=6, core_start=6, core_end=18, passes=3, rank=64`.
`Hp::from_gguf` would reject anything else.

`engine.rs:938-951` builds the visit table:

```
slot  0..23  -> (ip = slot,        pass = 1)   24 visits
slot 24..35  -> (ip = 6 + slot-24, pass = 2)   12 visits
slot 36..47  -> (ip = 6 + slot-36, pass = 3)   12 visits
```

Schedule (`engine.rs:3039-3062`):

1. prelude: physical layers 0..17, pass 1;
2. save `pre_out` / loop bank, restore the prelude output;
3. core pass 2: physical 6..17; save bank;
4. core pass 3: physical 6..17;
5. coda: physical 18..23;
6. final depth mix over 4 residual blocks + `x`, then output norm and head.

So: **24 physical layers, core 6..18 = 12 layers executed 3×, 48 logical layer passes.**
Physical layers 5, 11, 17, 23 are full attention; the rest are sliding-window-1024. Counting the
passes, exactly **8 full-attention visits and 40 SWA visits** (`nf == 8 && ns == 40`, asserted at
`engine.rs:953`). Layers 6..17 are the only ones carrying `loop_*_ctrl_*` and `loop_msg_query`
weights, and those are read only on passes 2 and 3 (`messages = v.pass > 1`,
`engine.rs:2012`), i.e. 24 visits.

Quant inventory of the file (types from `sdk/weights/src/gguf.rs`):

| tensor group | formats |
|---|---|
| `ffn_gate_up_exps` | IQ2_XXS (1 layer), IQ2_XS (1), IQ2_S (9), IQ3_XXS (13) |
| `ffn_down_exps` | NVFP4 (20 layers), IQ4_NL (4) |
| `attn_q` | Q8_0 12, Q6_K 6, Q5_K 3, Q4_K 3 |
| `attn_output` | Q8_0 19, Q6_K 5 |
| `attn_gate` | Q8_0 18, Q5_K 5, Q6_K 1 |
| `attn_k` | Q8_0 18, Q5_K 3, Q6_K 3 |
| `attn_v` | Q8_0 20, Q6_K 4 |
| `attn_rel` | Q8_0 13, Q6_K 9, Q5_K 2 |
| `output.weight` | Q5_K, 201024 × 2304 |
| `token_embd.weight` | Q4_K, host-resident (not in the GPU byte budget) |

---

## 2. Decode (n = 1) byte budget — exact

Per logical visit, the active bytes are:

```
dense   = Σ_{t ∈ {q,rel,gate,sink,k,v,o}} row_bytes(t) · rows(t)
          [+ k_conv_proj + v_conv_proj on the 4 full physical layers]
gu      = 8 · expert_bytes(ffn_gate_up_exps)          # top_k = 8 of 128 experts
dn      = 8 · expert_bytes(ffn_down_exps)
router  = 2304 · 128 · 4 B                            # ffn_gate_inp, F32
conv    = 4 conv weight vectors (16/16/36/36 KiB)
ctrl    = 4 · (4608·64 + 64·2304 + 64·2304) · 4 B     # passes 2-3 only
head    = 201024 · row_bytes(output.weight)            # every vocab row, every token
```

### 2.1 Totals by component

| component | MiB | MB | % of bytes | min ms @507 | min ms @771 |
|---|---:|---:|---:|---:|---:|
| MoE gate_up (8/128 experts) | 692.3 | 725.9 | 22.6 % | 1.432 | 0.942 |
| MoE down (8/128) | 546.8 | 573.3 | 17.8 % | 1.131 | 0.744 |
| dense Q/K/V/rel/gate/sink (+full-layer conv proj) | 907.1 | 951.1 | 29.6 % | 1.876 | 1.234 |
| attn_output | 336.1 | 352.4 | 11.0 % | 0.695 | 0.457 |
| lm_head (full 201024-row vocab) | 303.7 | 318.4 | 9.9 % | 0.628 | 0.413 |
| loop ctrl + mix (24 loop visits, 4 controls each) | 216.9 | 227.5 | 7.1 % | 0.449 | 0.295 |
| MoE router | 54.0 | 56.6 | 1.8 % | 0.112 | 0.073 |
| short convolutions (4 per visit) | 4.9 | 5.1 | 0.2 % | 0.010 | 0.007 |
| norms / mix queries | 1.7 | 1.8 | 0.1 % | 0.004 | 0.002 |
| **total** | **3063.4** | **3212.3** | 100 % | **6.336** | **4.166** |

Per-pass split: pass 1 = 1241.6 MiB (24 visits), pass 2 = 759.1 MiB, pass 3 = 759.1 MiB,
head = 303.7 MiB.

**Minimum decode time: 6.34 ms/token at 507 GB/s (157.8 tok/s), 4.17 ms/token at 771 GB/s
(240 tok/s).**

The 771 column is *not* a whole-step ceiling: 3.21 GB cannot live in the 128 MB Infinity Cache and
there is no cross-visit reuse at n=1 (the same physical layer is revisited only after ~1.2 GB of
other traffic). 507 GB/s is the honest decode ceiling. The only 771-class traffic in a decode step
is the 1024-key SWA rings (80 MiB/step across 40 visits, ~0.16 ms), the QSA indexer weights
(23.6 MB, re-read by 8 full visits and hot after the first pass), and duplicate experts in a
speculative verify batch (§3).

Sanity checks against the engine's own accounting: `engine/LOG.md` L-002 states "3.1 GB/token at
~450 GB/s ⇒ ~6.9 ms", i.e. the same budget, and the measured best plain step (10.8 ms/step at
depth 0, L-004/L-005) is **297 GB/s effective**, 58.6 % of the 507 ceiling. Sessions vary
10.8–15.0 ms/step (thermal/clock drift is documented in LOG L-005); 13.4–14.0 ms is the common
current value (L-027), i.e. 229–240 GB/s effective.

### 2.2 Why 9.9 % of the bytes are the head

The head is a full-vocabulary GEMV: 201024 rows × 1584 B = 318.4 MB, **0.628 ms** at 507 GB/s, for
one token. It is measured at 491.8 GB/s by `bench-mmv` (`mmv6 w4`), i.e. it is already at the
streaming roofline (0.64 ms). There is no scheduling fix; only a smaller head (requantization) or a
fundamentally different output layer reduces it.

### 2.3 KV traffic at depth (not in the table)

Full-attention pages use KVarN6: one plane is `16·(2048·6 + 1024) = 212,992 B` per 256-token page
(`pool_plane_bytes`, `engine.rs:275`), K+V = 425,984 B/page = **1,664 B/token per full slot**.
Eight full slots:

| context | full-layer KV read | min ms @507 | min ms @771 |
|---:|---:|---:|---:|
| 8k | 109 MB | 0.215 | 0.141 |
| 32k | 436 MB | 0.860 | 0.566 |
| 131k | 1.744 GB | 3.44 | 2.26 |
| 262k | 3.49 GB | 6.88 | 4.52 |

SWA f16 rings add `pair_bytes(1024) = 2 MiB` per SWA visit → 80 MiB/step → 0.158 ms, depth
independent. QSA replaces most deep full-layer reads with a 512-key/block gather; its chain is
measured at 0.93 ms/step (`kernel-kb/records/2026-11-27_qsa-indexer-chain_attempt03.md`). This is
why decode grows from 13.4 ms at depth 0 to 17.2 ms at 32k (L-027) and ~22 ms at 250k (L-003).

---

## 3. Speculative verify (n = 4, n = 8) byte budget

The engine's spec=2 rule (`engine.rs:2535-2553`, kernel-kb L-012 / 2026-11-26 exemption) is
**ungrouped per-row experts**: each of the `n·8` routed pairs reads its expert slice independently.
Dense projections, ctrl, conv and the head are batched (weights read once; `mmv_l` uses `mmv7`
with NB = n for n ≤ 16, `engine.rs:1369-1403`).

| n | routed pairs | worst-case total (no dedup) | ms/round @507 | ms/round @771 | E[unique experts] | dedup total | ms @507 | ms @771 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 32 | 7.110 GB | 14.02 | 9.22 | 28.4 | 6.527 GB | 12.87 | 8.47 |
| 8 | 64 | 12.307 GB | 24.27 | 15.96 | 50.5 | 10.117 GB | 19.95 | 13.12 |

Notes:

- These are **ms per verify batch** (per verify row: 3.50 / 3.03 ms at n=4/8 at 507; 2.12 / 1.64 ms
  at 771 with dedup). Rejected rows are not emitted tokens, so this is not a tok/s number.
- The ungrouped kernel can still hit the cache: at n=4 the per-visit expert working set is
  ~32 × 1.8 MB ≈ 58 MB < 128 MB, so duplicate experts are L2 hits even though the DRAM-side worst
  case is 7.11 GB. That is consistent with the measured W=3 rounds: 13.6–14.2 ms/round
  (L-006/L-027), between the 507 and 771 columns.
- At n=8 the working set is ~115 MB, at the edge of the Infinity Cache; the measured multi-request
  n=8 grouped arm is 31.9 ms/step (`2026-11-27_mmv7-moe-waves-grid_attempt01.md`), but spec=2 is
  forbidden from using that grouped kernel (bit-identity, §6 dead ends).

---

## 4. Prefill (T = 1024) FLOP budget — exact

Per token, per logical visit: `2·K·N` for every linear. MoE counts 8 experts per token (the same
8 picks across the tile, so per-token FLOPs are expert-count independent; the *weights* are read
once per chunk).

### 4.1 Linear FLOPs

| component | MFLOP/token | GFLOP per T=1024 chunk | % |
|---|---:|---:|---:|
| MoE gate_up (8 experts × 2304×2304) | 4076.9 | 4174.7 | 46.1 % |
| MoE down (8 × 1152×2304) | 2038.4 | 2087.4 | 23.1 % |
| q (2304×3072) | 679.5 | 695.8 | 7.7 % |
| gate (2304×3072) | 679.5 | 695.8 | 7.7 % |
| o (3072×2304) | 679.5 | 695.8 | 7.7 % |
| k (2304×1024) | 226.5 | 231.9 | 2.6 % |
| v (2304×1024) | 226.5 | 231.9 | 2.6 % |
| rel (2304×384) | 84.9 | 87.0 | 1.0 % |
| ctrl_down (4 × 4608×64 on 24 visits) | 56.6 | 58.0 | 0.6 % |
| router (2304×128) | 28.3 | 29.0 | 0.3 % |
| ctrl_gain / ctrl_forget | 28.3 + 28.3 | 29.0 + 29.0 | 0.6 % |
| sink (2304×24), full-layer conv proj | 7.7 | 7.9 | 0.1 % |
| **linear total** | **8840.9** | **9053** | 100 % |

**Linear-only prefill floor (T=1024): 392.9 ms → 2606 tok/s at 23.04 TFLOPS; 196.5 ms →
5212 tok/s at 46.08 TFLOPS/TOPS.**

### 4.2 Attention FLOPs (causal, per 1024-token chunk)

QK + AV = `2 · 2 · 24 heads · 128 dims = 12,288` FLOPs per (query, key). Eight full visits see the
whole prefix, 40 SWA visits see ≤ 1024 keys. Rows of one chunk see `C … C+1024` keys, average
`C+512`.

| context before chunk | full-visit FLOPs | SWA FLOPs | total chunk TFLOP | ms @23.04 | max tok/s | ms @46.08 | max tok/s |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.050 | 0.252 | 9.355 | 406.0 | 2522 | 203.0 | 5044 |
| 1024 | 0.151 | 0.503 | 9.707 | 421.3 | 2430 | 210.7 | 4861 |
| 8192 | 0.856 | 0.503 | 10.412 | 451.9 | 2266 | 226.0 | 4532 |
| 32768 | 3.272 | 0.503 | 12.828 | 556.8 | 1839 | 278.4 | 3678 |
| 131072 | 12.935 | 0.503 | 22.492 | 976.2 | 1049 | 488.1 | 2098 |

### 4.3 Arithmetic intensity and the measured gap

- Decode: `8.84 GFLOP / 3.212 GB = 2.75 FLOP/B`; the FP32 crossover is
  `23.04e12 / 507e9 = 45.4 FLOP/B`. Decode is **16.5× bandwidth-bound**.
- Prefill: per 1024-token chunk the weights of all 128 experts are read once
  (16 × the n=1 MoE bytes = 11.08 GiB gate_up + 8.74 GiB down), plus 1.24 GiB dense, 1.2 GiB head
  (4 × 16 logit rows), 0.21 GiB ctrl ≈ **22.5 GiB / 24.2 GB per chunk**, against 9.05 TFLOP →
  **374 FLOP/B**, 8.2× compute-bound. Compute is the target, not bandwidth.

Measured prefill (`engine/LOG.md` L-004, L-022, L-025):

| cell | tok/s | ideal @23.04 | efficiency |
|---|---:|---:|---:|
| 3462 tokens, chunk 512 | 720–722 | ~2400–2520 | 29–30 % |
| 3462 tokens, chunk 1024 | 857–861 | ~2400–2520 | 34–36 % |
| 32016-token live prefill, chunk 512 | 809 | 1839 (ctx 32k) | 44 % |
| 106.9k live prefill, chunk 512 | 648 | ~1173 (ctx 107k) | 55 % |

Two facts fall out of the table:

1. **Chunk size is a weight-bandwidth lever.** All 128 expert slices are re-read for every chunk.
   Doubling 512 → 1024 halves per-token expert traffic (24.2 GB per 1024 tokens → 47.7 ms at
   507 GB/s) and measured +19 % tok/s. `NMAX = 1024` (`engine.rs:146`) is the hard scratch cap; serving deep
   contexts uses 512 because of the L-022 TDR cap, so the deep numbers pay double expert traffic.
2. **Shallow prefill is the inefficient regime** (34–36 %): dense GEMMs have few tiles and only
   ~2 resident workgroups/CU (§6.3). Deep prefill scores higher because the FLOP mix shifts toward
   attention and the expert GEMMs get more tokens per tile, not because the GEMM itself improves.

---

## 5. Compiler / ISA facts on gfx1030 under Mesa 26 RADV ACO

Verified on this box: `DISPLAY= vulkaninfo` reports
`AMD Radeon RX 6900 XT (RADV NAVI21)`, Mesa 26.0.8, `subgroupSize = 64`,
`minSubgroupSize = 32`, `maxSubgroupSize = 64`, `subgroupSizeControl = true`,
`requiredSubgroupSizeStages = 4`, `shaderFloat16 = true`, `shaderInt8 = true`,
`shaderIntegerDotProduct = true`,
`integerDotProduct4x8BitPackedSignedAccelerated = true`,
`integerDotProduct4x8BitPackedUnsignedAccelerated = true`,
**`integerDotProduct4x8BitPackedMixedSignednessAccelerated = false`**.

### 5.1 FP16: `v_pk_fma_f16` yes, `v_dot2_f32_f16` no (from GLSL)

- **Yes**: an `f16vec2` accumulator with `fma(w, x, acc)` emits `v_pk_fmac_f16`. The engine
  measured **3584 `v_pk_fmac_f16`** in the MoE `gemm2` after L-023b/L-023c
  (`kernel-kb/records/2026-11-28_l023b-unified-prefill-leap_attempt01.md`,
  `2026-11-29_l023c-zero-overhead-f16-moe_attempt01.md`). That is the 46.08 TFLOPS path.
- **Why `deadends.md` (2026-11-28) says zero**: that attempt used f16 only as an *LDS storage*
  format with **f32 accumulators**. ACO lowers it to truncating `v_cvt_pkrtz_f16_f32` on the store
  and `v_cvt_f32_f16` on the load, feeding scalar `v_fma_f32`; it does not re-fuse the pattern into
  `v_dot2_f32_f16`, and it emitted **0** packed FP16 ops. The dead end is "f16 tiles + f32
  accumulate", not "f16 accumulate".
- Mesa ACO *does* have a `v_dot2_f32_f16` selector (`nir_op_f16dot2_fadd` →
  `v_dot2_f32_f16` on gfx10, `src/amd/compiler/instruction_selection/aco_select_nir_alu.cpp`), but
  GLSL arithmetic does not produce that NIR op: `dot(f16vec2,f16vec2)` returns f16 (f16
  accumulator), and writing `float(a.x)*float(b.x)+…` gives converts + f32 FMA. **On Vulkan GLSL,
  f32-accumulate FP16 stays at 23 TFLOPS.**
- The 46 TFLOPS peak is only reachable with a **short f16 accumulation chain + periodic f32
  flush**. The engine's K-tile is TK=16, so it flushes `acc[i][j] += float(acc16.x)+float(acc16.y)`
  every 16 K: 64 accs × 4 ops = 256 f32 ops per 1024 packed FMAs (~25 % overhead), plus a ±64
  clamp and a 1/64 weight scale to stay inside f16 range. Measured net: **+1 %**, not 2× — the
  inner loop is not ALU-bound (§6.3). Correct (KL +0.000326 short, 0.0017 deep) but not yet worth
  a default flip.

### 5.2 INT8: `v_dot4_i32_i8` is emitted, with a signedness trap

- `dotPacked4x8EXT` lowers to SPIR-V `OpSDot`/`OpUDot` with `PackedVectorFormat4x8Bit`
  (verified with `glslc -O --target-env=vulkan1.3` + `spirv-dis`).
- ACO's gfx10 path (`aco_select_nir_alu.cpp`, `nir_op_sdot_4x8_iadd`) emits
  **`v_dot4_i32_i8`**; `nir_op_udot_4x8_uadd` emits `v_dot4_u32_u8`. The mixed variant maps to
  `v_dot4_i32_iu8`, which is **gfx11-only** in ACO and is exactly why RADV reports
  mixed-signedness packed dot as *not accelerated* on gfx1030.
- Constraint for any future kernel: **weights and activations must use the same signedness**
  (signed×signed, or unsigned×unsigned). `dotPacked4x8EXT(int, uint)` is the slow path.
- The gfx1030 ISA lists `v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_dot4_u32_u8`,
  `v_dot8_i32_i4`, `v_dot8_u32_u4` (LLVM GFX1030 ISA reference / `aco_opcodes.py` encodings).
- Issue-rate caveat: AMD's 2:1 marketing ratio gives 46.08 TOPS. Mesa's opcode tables do not
  publish per-instruction throughput, and community microbenchmarks on Navi 21 report ~0.73–0.86
  IPC for the dot family (≈64 TOPS for `v_dot4_i32_i8`). If the dot units are actually full-rate,
  the INT8 ceiling is ~92 TOPS. **No repository measurement exists**, so this report uses the
  conservative 46.08 TOPS and flags the upside. It does not change any conclusion: the current
  prefill GEMM reaches ~35 % of FP32 peak, so a 2× or 4× ALU ceiling has no leverage until the
  pipeline is fixed.

### 5.3 Wave32 vs wave64

- Hardware default in RADV compute: **wave64**. `minSubgroupSize=32` plus
  `VK_EXT_subgroup_size_control` (required-subgroup-size stages include compute) allows a pipeline
  to request 32.
- RDNA2 executes a wave64 as two SIMD32 cycles; peak FLOPs are identical. Wave32 gives finer
  occupancy/tail granularity at half the per-instruction memory width.
- `mmv6.comp` hardcodes the 64-lane layout (`lane = t & 63`, 8 rows/wave, `subgroupShuffleXor`
  by 32 for the fused gate/up SiTU). Running it at 32 lanes would halve rows/wave, double
  workgroups, and break the PAIRED path. **Do not wave32 mmv6.**
- `gemm2.comp` uses `TX=16`; a wave64 spans tx 0..15 × ty 0..3, so every Wt vec4 read is a
  4-lane broadcast. Wave32 would span ty 0..1 → half the broadcast reuse per LDS transaction and
  twice the waves for the same 256-thread workgroup. Expected neutral-to-worse; no repo evidence.
- `conv.comp` has no subgroup ops; wave32 only changes wave granularity, not the 4–9 workgroups
  that are actually the problem.
- `attn_pf.comp` uses 4 lanes/query (16 queries per wave64); wave32 would give 8 queries/wave and
  need portable `wg_sum`. Possible small latency-hiding gain, unmeasured.
- Verdict: a wave32 A/B is worth at most ~3 % and only on `gemm2`/`conv`; it is not a roofline
  lever. Do not spend a session on it before §7.

---

## 6. Where the current kernels actually lose time

Measured stage times are from `engine/LOG.md` L-003/L-004/L-027 at depth 0 (`AUX_PROF=1`).
AUX_PROF tags overlap inside barrier-free groups and the profiler scale is not stable across
sessions (L-004 reports a 12.69 ms sum for a 10.8 ms step), so only same-session deltas are
usable; the wave counts and byte floors are exact.

### 6.1 mmv6 (decode mat-vec: dense, MoE, router, ctrl)

Layout: one wave64 covers 8 rows (RPW=8), 8 lanes per row, a lane per 32-weight group; RPW=16 when
`G % 4 == 0 && G % 8 != 0` and the format is F32/Q8_0/IQ4_NL/NVFP4 (K=1152 experts). Total waves
per dispatch = `M/RPW` (dense) or `pairs·M/RPW` (MoE); workgroup size = 64·WAVES with
WAVES ∈ {1,2,4,8} from the tuner. **Waves/CU is the predictor of achieved bandwidth**:

| dispatch (n=1) | M | RPW | waves/dispatch | waves/CU | bytes/step | floor @507 | measured | eff. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| q (Q8_0/Q6_K/Q5_K/Q4_K) | 3072 | 8 | 384 | 4.8 | 322 MB total (48 disp) | 0.635 ms | 1.66–1.98 ms | 32–38 % |
| gate | 3072 | 8 | 384 | 4.8 | 346 MB | 0.682 ms | (in group) | — |
| o | 2304 | 8 | 288 | 3.6 | 352 MB | 0.695 ms | 1.00–1.06 ms | 66–70 % |
| k / v | 1024 | 8 | 128 | 1.6 | 118/116 MB | 0.233/0.229 | (in group) | — |
| rel | 384 | 8 | 48 | 0.6 | 41.7 MB | 0.082 | (in group) | — |
| MoE gate_up | 2304×8 pairs | 8 | 2304 | 28.8 | 726 MB | 1.432 | 2.17–2.38 | 60–66 % |
| MoE down | 2304×8 | 16 | 1152 | 14.4 | 573 MB | 1.131 | 1.62–1.73 | 65–70 % |
| router | 128 | 8 | 16 | **0.2** | 56.6 MB | 0.112 | 0.60–1.29 | 9–19 % |
| ctrl_down | 64 | 8 | 8 | **0.1** | 113 MB (96 disp) | 0.223 | ~0.61 | 37 % |
| ctrl_gain/forget | 2304 | 32 | 72 | 0.9 | 113 MB (192 disp) | 0.224 | (inside the 1.38 controls total) | — |
| head | 201024 | 8 | 25128 | 314 | 318 MB | 0.628 | 0.64 | **98 %** |

The pattern is unambiguous: at < 5 waves/CU the kernel cannot cover HBM latency with 8 rows/wave
and one group iteration at a time; at > 25 waves/CU it hits 490–550 GB/s (the head is measured at
491.8 GB/s, the grouped MoE at ~550 GB/s effective). The six dense projections are issued
back-to-back inside one barrier-free group (`engine.rs:2071-2085`), so their waves do co-schedule
(q+rel+gate+sink+k+v = 1075 waves ≈ 13/CU), which is why the group is not 3× worse than its floor;
but each individual kernel still leaves most of the machine idle at its own tail.

### 6.2 mmv7 (batched decode, 2–8 rows)

Grouped MoE at n=8: 31.94 ms/step with waves=4, 39.95 ungrouped (1.25×); kernel split
`moe_gate_up 6.29 + moe_down 3.62 + moe_route 0.52`. Effective ~550 GB/s, above the 507 streaming
roofline because ~50 unique experts per tensor per visit fit the 128 MB IC. The grid is already at
the roofline; the remaining win is dedup, not layout. `mmv7` stages activations 256-wide in LDS
with two barriers per chunk; at NB=8 it dequantizes each group once and dots 8 rows, which is why
the grouped path wins — and why it also changes the reduction order and is forbidden on spec=2.

### 6.3 gemm2 (prefill)

Dense: 256 threads, TM=128 (TX=16, RM=8), TN=128 (TY=16, RN=8), TK=16, 16 KiB LDS + 1.6 KiB
tables. MoE gate_up: TM=128, TN=64, TK=16, RAW superblock staging → 20,992 B LDS. MoE down:
TM=256, TN=64 → 26,112 B LDS.

Per K-step: `barrier(); decode TM·TK weights → LDS; barrier(); 16 K × 64 FMA/thread`. That is
**two barriers per 16 K values**, 144 steps for K=2304, and the dequant ALU is serialized against
the FMA phase. At T=1024 the dense tile grid is only `ceil(3072/128) × ceil(1024/128) = 24 × 8 =
192` workgroups for q/gate (2.4 WG/CU); VGPR pressure (~64 FP32 accumulators + addressing) allows
about 2 resident WGs/CU. End-to-end prefill is ~35 % of FP32 peak at shallow T; the GEMM itself is
the limiter there. At depth the end-to-end number rises (44 % at 32k, 55 % at 107k) because the
FLOP mix shifts toward attention, not because the GEMM gets faster.

Evidence that it is **not** ALU-bound: the f16-accumulate build emits the packed FMAs and is
numerically correct, yet is +1 % at best (and +5.7 % slower with the LDS-tile round trip). The
barrier/pipeline structure, not the FMA rate, is the limiter.

### 6.4 conv (short convolutions)

Grid `(ceil(ch/256), n, 1)`: 4 workgroups for ch=1024 (K/V conv) and 9 for ch=2304 (post conv /
FFN combine) at n=1, i.e. **4–9 workgroups for the whole GPU**, one thread per channel, 4 static +
4 dynamic taps. Measured 0.80 ms/step for 5 MB of weights — ~6 GB/s, pure latency/launch. There
are 4 conv dispatches per visit (K, V, post-attn, post-FFN; at n=1 mode 2 computes and
commits the state in the same dispatch) = 192 dispatches/token.

### 6.5 attn_pf (prefill attention) and attn3 (decode attention)

`attn_pf`: one workgroup per (21-row tile, KV head), 63 query vectors, 4 lanes per query, KB=16
keys staged in 18 KiB (f32 K+V), online softmax, f32 dots. 2 WGs/CU. It is the only part of
prefill with a per-key barrier and a serial online-softmax dependency; at 32k it is ~30 % of chunk
FLOPs. The f16 staging attempt halves LDS bytes but emits no packed ops and was rejected (-4.4 % on
a 32k wall, plus the CPU-mirror error band).

`attn3` (decode): 0.36 ms/step at depth 0, 9.04 ms at 250k (L-003) against a 6.88 ms KV floor at
250k — 76 % of streaming, acceptable. `attn_merge` 1.25 ms at 250k (L-003), improved from 2.23.

### 6.6 ctrl / mix

96 controls per token (4 per loop visit × 24 visits), each split into pre-norm, `ctrl_down`
(8 waves), gain and forget (72 waves each, K=64), and post/norm: ~380 dispatches/token. Floor
0.449 ms, measured ~1.29 ms (0.18 ctrl + 0.50 ctrl_post + 0.61 ctrl_down, L-004) plus the depth
mix (mix_a+mix_b, 0.98 ms/step measured in L-002, 60 accumulators per row×slice, subgroup
reduction). This is dispatch-count and small-grid latency, not bytes.

### 6.7 CPU / submit

1621 dispatches/token (L-004). Command buffers are recorded once per shape and replayed
(`dcache`), so host recording is amortized; the host-side cost that remains is the per-step fence,
candidate readback/top-k (fused on-device), and sampling. Where the profiler sum is below the
step (L-003: 14.8 vs 15.7 ms; L-027: 12.73 vs 14.9 ms), **0.9–2.2 ms of launch gaps/tails
(6–15 %)** remain; L-004's inflated 12.69-vs-10.8 pair is not usable for this arithmetic. The replay cache also means
any env-var A/B must use `AUX_NO_REPLAY=1` (dead end, §8).

---

## 7. Options that can actually close the gap (ranked, no dead ends)

Expected values are step-level deltas on this bundle; every one needs its own correctness gate
(selftest + KL + spec-check where routing/logits are touched).

### Decode (floor 6.34 ms; current 10.8–14.0 ms)

| # | change | mechanism | realistic gain | risk / gate |
|---|---|---|---|---|
| D1 | **K-split / deeper MLP for low-wave dense GEMVs** (q, gate, o; optionally k/v) | 384/288 waves = 4.8/3.6 per CU; split K=2304 into 2–4 slices → 8–19 waves/CU, reduce with a fixed-order `ksum` | **3–6 %** (0.4–0.8 ms) | changes q/o accumulation order; must pass KL + spec-check (split identical for all rows); extra reduction dispatch |
| D2 | **MoE gate_up/down grid and tail** | gate_up 28.8 waves/CU at 60–66 %, down 14.4 at 65–70 %; raise down RPW/waves, avoid the 5th-iteration idle at G=72 with LPR=8 | **2–3 %** (0.25–0.4 ms) | bit-identical per-row dot order; the tuner owns WAVES |
| D3 | **Consolidate the 4 conv dispatches and the router** | conv is 4–9 WGs total at 6 GB/s; router is 16 WGs at 9–19 %; fuse K+V conv into one grid.z=2 dispatch, fuse the router into the FFN mix epilogue (it already writes `xn`) | **2–4 %** (0.3–0.6 ms) | router top-k must stay f32 and deterministic; conv combines routed outputs (order fixed) |
| D4 | **Spec verify expert-dedup that preserves per-row dot order** | 32/64 pairs over 128 experts; at n=8 unique-expert traffic is 10.1 vs 12.3 GB (18 % less) | **8–18 % of verify rounds** (0.5–2 ms/round) | requires one workgroup per (expert,row) with the same order; cannot use grouped mmv7 (bit-identity); hard gate = spec-check 0 mismatches |
| D5 | **Deep-context KV/merge** | 32k: 436 MB full KV (0.86 ms floor); 131k: 1.74 GB (3.4 ms); QSA already cuts reads | **5–15 % at ≥ 131k** | KV format changes need the KL suite; 4-bit is already near the floor |
| D6 | **Head requantization** (Q5_K → Q4_K/IQ4_XS) | 318 MB → ~260/240 MB | **1–2 %** (0.1–0.2 ms) | logit-band quality gate; Q5_K head is deliberate |

Do not expect more than ~1.15–1.30× decode from D1–D3. The 3.21 GB must cross DRAM; the only
straight-line wins are raising effective BW from ~240–300 to ~400+ GB/s on the small-grid kernels.

### Prefill (floor 393 ms/1024 tokens linear; current 406–560 ms at shallow/32k)

| # | change | mechanism | realistic gain | risk |
|---|---|---|---|---|
| P1 | **GEMM occupancy + pipeline** (TM/TN/RM/RN sweep, double-buffered Wt/Xt, TK=32) | 2 WG/CU, two barriers per 16 K, 192 WGs for q at T=1024, 35 % of peak | **1.25–1.5× prefill** (biggest lever) | tile sweep must check logits in the same run (the tx=64 NaN is the cautionary tale); LDS/occupancy trade-off |
| P2 | **attn_pf tiling** (KB=32, more query rows/WG, one barrier per KB, keep f32) | per-key barrier + 4-lane softmax dependency; 30 % of 32k FLOPs | **5–10 %** at depth | bit-identical logits for the 32k gate; TDR bounds (48k split) preserved |
| P3 | **f16-accumulate MoE GEMM, after P1** | 46 TF path exists; today +1 % because not ALU-bound | **1.0–1.2× on MoE** once P1 makes it ALU-bound | uniform 1/64 scale + clamp; KL gate already passes |
| P4 | **INT8 `v_dot4_i32_i8` for Q8_0 dense projections** | 2× ALU on the 30 % of FLOPs that are already ~8.5 bpw; same VRAM | ≤ 15 % of the FLOP budget, **≤ 7 % wall until P1** makes the loop ALU-bound | activation quantization per row; same-signedness packing; quality gate |
| P5 | **Chunk 1024 wherever TDR allows** | expert weights are re-read per chunk; 512→1024 measured +19 % | already captured at shallow depth; **~4–8 %** at 32k if the serve cap can move | L-022 TDR cap; `NMAX=1024` scratch |

INT8 for MoE is not on the list: requantizing 3.06 bpw IQ3_XXS/NVFP4 to int8 grows the 11 GB weight
set by ~2.2 GB and does not fit the 16 GB card with a 256k KV pool. FP16 for dense is not on the
list: there is no f32-accumulate FP16 instruction reachable from GLSL (§5.1).

---

## 8. Dead ends — do not re-propose

Full text in `kernel-kb/deadends.md`. This is the complete list as of 2026-11-29, with the
do-not condition. Rows from `sm86` are host-PCIe/model-specific (Hy4) and do not transfer to
cherry, but are included so the list is complete.

### gfx1030 (cherry / RX 6900 XT) — 39 rows

| date | operator | do not retry |
|---|---|---|
| 11-24 | mmv3/mmv4 staged mat-vec | exact-size weight allocations without ≥64 B trailing slack (page-boundary hang) |
| 11-25 | depth mix | single-pass fused mix (1 WG/row at batch 1; 2.22 vs 0.98 ms) |
| 11-25 | autotune | restricting candidates to "streaming" kernels for warm-cache reasons (0.2–0.3 ms slower) |
| 11-25 | F32 dense mmv | vec4-strided weight/x loads (ties on-engine, loses in the warm tuner) |
| 11-25 | prefill expert down GEMM | tx 32→64 / 512-row tiles (writes past the 256-row LDS budget → NaN) |
| 11-25 | dspark q8_0 KV | contiguous i8 from byte 2 with scales at g·34 (scale writes clobber dims) |
| 11-25 | speculative decode | drafting below 64 tokens of context (acceptance ~10 %, 2.5× slower) |
| 11-25 | GGUF conversion | [out,in] dims instead of GGUF [in,out] (wrong row pitch; silent wrong results/OOB) |
| 11-25 | speculative drafting | 2DSD backbone drafter as default (lower acceptance AND 1.5× cost AND 5× KV) |
| 11-25 | KVarN tile quantizer | Sinkhorn-RMS + per-column min/max affine (bit-width-independent error floor) |
| 11-26 | sparse attention metadata | aliasing unread metadata tables onto m1 while the writer still writes all three |
| 11-26 | decode attention | per-step-scored block sparsity on a bandwidth-bound attention (0.83× at 250k) |
| 11-26 | vision tower | NeoX RoPE pairing on ggml mode-0 (NORMAL) models |
| 11-26 | vision tower | full-row q/k/v buffers at np_max=4097 in the 72 MB scratch |
| 11-26 | vit stage dumping | reading ggml node buffers after graph compute (talloc reuse → garbage) |
| 11-26 | spec verify batch | grouped MOE (mmv7_moe) on spec=2 rows (logit noise flips argmax) |
| 11-27 | host-RAM KV pool | u64 chunk-address table read inside `kv.glsl` (wedges the RADV compute ring) |
| 11-27 | QSA decode chain | `qsa_q` as one WG per indexer + lane-strided f16 rows (13.36 ms/step) |
| 11-27 | dense prefill | real prompts ≥ 160k tokens (compute-ring timeout, device reset) |
| 11-27 | qsa_score RMS staging | unparenthesized `t >> 6u * 4u` / LDS OOB pair loop (NaN scores; RADV never faults) |
| 11-27 | kernel A/B | in-process arm sweeps without `AUX_NO_REPLAY=1` (replay cache measures the first arm) |
| 11-27 | KVarN prefill (attn_pf) | one unsplit kernel scanning the full 131k key range (TDR) |
| 11-28 | DSpark on KVarN | lifting the refusal via per-round seal of the accepted prefix (verify drift ≤0.28) |
| 11-28 | attn3 KVarN axis hoist | folding over all `gl_NumSubgroups` slots / uninitialized half-tile LDS |
| 11-28 | DSpark on KVarN | separating spec from committed tail-ring writes ("ghost rows" model is arithmetically ruled out) |
| 11-28 | DSpark on KVarN | capping verify rows to the current sealable tile (moved the failure; needs `spec_rows_cap`/`seal_grid`) |
| 11-28 | gemm2/attn_pf tiles | packed-f16 LDS **storage** with f32 accumulators (0 `v_dot2`/`v_pk_fma`; -4.4 % only) |
| 11-28 | QSA spec=2 attn_qsa | grid-order-only cache reuse for host-pool gathers |
| 11-28 | QSA spec=2 selection | reusing row 0's `sel[]` for verify rows 1..3 (8/12 mismatches, \|dlogit\| 9.3) |
| 11-28 | QSA spec-check | chasing max\|dlogit\| == 0 by tail/exp guards alone (tie order is atomic-order dependent) |
| 11-28 | attn_pf key split | splitting every visit including SWA/shallow full (z-window mismatch, 2.5 logit drift) |
| 11-28 | MoE prefill gemm2 | per-token `Xabs` prescale with the f16 accumulator (KL 7.4) |
| 11-28 | MoE prefill gemm2 | WTf 512-entry pre-unpacked f16 grid table at constant_id 12 (KL 14.5) |
| 11-28 | 32k prefill | flipping `CHERRY_GEMM2_F16` default on after the correctness fix (+5.7 %) |
| 11-28 | QSA D-UNION | one thread serially scanning the 65536-block capacity bitmap (21 ms/round) |
| 11-28 | dense decode mmv6 | `CHERRY_DENSE_WGS_MIN` 80/160 wave floor (attn_gate 0.13→0.59, step +0.3) |
| 11-28 | MoE decode | stable ascending-expert pair order below ~64 pairs (+0.6 ms) |
| 11-28 | DSpark attention | f16 score matrix (24 KiB LDS / 2 WGs/CU; neutral at 32k, worse at 300) |
| 11-29 | qsa_sel/qsa_union | `subgroupAdd` inside `if (subgroupElect())` (undefined non-uniform subgroup call) |

### gfx803 (aux1 / RX 580) — transfers to any GCN/RDNA mat-vec

| date | operator | do not retry |
|---|---|---|
| 11-23 | IQ dequant | IQ codebooks as dynamically indexed GLSL const arrays (per-thread scratch, ~450×) |
| 11-23 | mmv2 | tile-by-tile LDS staging with two barriers/tile (3× slower) |
| 11-23 | mmv3 | staging activations in LDS as well (occupancy) |
| 11-23 | mmv3 | codebooks through L1 instead of LDS |
| 11-23 | decode | command-buffer replay to close the kernel/wall gap (gap is barrier idle, not CPU) |
| 11-23 | bring-up | KV pool sized from nominal VRAM / arena chunk tails (silent eviction, reboot) |
| 11-23 | mmv5 | lane per 32-weight group with unpadded x in LDS (bank conflicts; superseded by mmv6) |
| 11-23 | mmv6 | 256-entry LDS sign-mask table (random 16 B LDS reads; compute masks instead) |
| 11-23 | mmv8 | wave-private superblock staging (33–76 GB/s vs mmv6 91–111) |
| 11-23 | decode | SiTU fused into the down mat-vec's x staging (recomputes transcendentals) |
| 11-23 | mmv6 | unaligned dword loads for 2-byte-aligned IQ fields (load count is not the limit) |
| 11-26 | q8_0 KV attention | quantizing K/V without the Hadamard rotation (q8 error stays basis-aligned) |
| 11-26 | q8_0 KV attention | per-token scratch without a token stride (every slot gets token 0) |
| 11-26 | full forward | one shared KV base for all 14 full-attention executions |
| 11-26 | attention decode | one shared 64-key block for thousands of tokens (no online rescale) |
| 11-26 | attention decode | reducing the per-lane V accumulator across the workgroup (only exp() may be reduced) |
| 11-26 | mHC loop exit | treating executions 27/51 as kind 4 (kind 2 must average both streams) |

### sm86 (VENE / RTX 3090, Hy4) — host-PCIe/model-specific, listed for completeness

1. zero-copy expert GEMVs reading pinned host stores directly; 2. expecting CPU tier + PCIe bandwidth
to add; 3. sizing the fetch grid by staging slots; 4. validating two internal paths over shared
cache state; 5. 8 tokens/block × 17 accumulators (register spill; 4 works); 6. converting a
sub-batch's keys once and slicing V^T; 7. f16 router/indexer GEMMs feeding discrete selection;
8. pre-gating prefetch from the previous layer; 9. more blocks/in-flight loads in the miss fetch
kernel; 10. dropping small-routing-weight misses by threshold.

---

## 9. Method / reproduction

**Bytes.** GGUF v3 header parsed directly: `tensor_count`, per-tensor `dims`, `type`, then
`nbytes = (Πdims / block_elems) · block_bytes` using
`F32 (1,4), BF16/F16 (1,2), Q8_0 (32,34), Q4_K (256,144), Q5_K (256,176), Q6_K (256,210),
IQ2_XXS (256,66), IQ2_XS (256,74), IQ2_S (256,82), IQ3_XXS (256,98), IQ4_NL (32,18),
NVFP4 (64,36)` (`sdk/weights/src/gguf.rs`). Expert slice = `row_bytes · dims[1]`.
Visit table and the 8/40 split from `engine.rs:938-951`; per-visit op list from
`engine.rs:2001-2585`.

**FLOPs.** `2·K·N` per linear; 8 experts per token; attention `2·2·24·128` per (query,key),
causal average `C+512` keys for the 8 full visits and `min(1024, C+512)` for the 40 SWA visits.

**ISA / driver facts.** `DISPLAY= vulkaninfo` (Mesa 26.0.8, RADV NAVI21) for subgroup and
integer-dot properties; `glslc -O --target-env=vulkan1.3` + `spirv-dis` for the `OpSDot/OpUDot`
lowering; Mesa `src/amd/compiler/instruction_selection/aco_select_nir_alu.cpp` for the
`v_dot4_i32_i8` selection on gfx10; LLVM GFX1030 ISA reference and `aco_opcodes.py` for the
instruction encodings. Engine ISA counts (3584 `v_pk_fmac_f16`) come from the kernel-kb records
cited in §5.

**Measured baselines.** `engine/LOG.md` L-002/L-003/L-004/L-005/L-011/L-022/L-025/L-027 and the
kernel-kb records cited inline. Per-stage numbers are `AUX_PROF=1` medians; the step-level numbers
are the ones to trust (AUX tag sums overlap inside barrier-free groups).

**What was not measured here.** No new GPU runs were made for this report: the service
(`inkling2-bespoke.service`) owns the card and perf numbers drift 10–20 % between sessions
(documented in LOG L-005). The byte/FLOP budgets are exact and session-independent; the
"measured" columns are the best current engine measurements and are labelled as such.
