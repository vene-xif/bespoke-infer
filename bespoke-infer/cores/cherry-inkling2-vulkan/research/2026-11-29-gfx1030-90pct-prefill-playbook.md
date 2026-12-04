# gfx1030 prefill at 75–90 % of roofline — engineering playbook

Date: 2026-11-29. Target: `bespoke-infer/cores/cherry-inkling2-vulkan`, Inkling-2-Mini
UD-IQ3_XXS, RX 6900 XT (gfx1030, 80 CU), Mesa 26 RADV/ACO, Vulkan compute.
Baseline: **824–861 tok/s** shallow prefill (chunk 1024), 648 tok/s at 107k (audit §4.3).
Goal: **2,000–4,000+ tok/s**.

Companion: `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md` (byte/FLOP budgets, current
kernel structure, dead ends). This file does not repeat those numbers except where it corrects
them. No Rust/GLSL was edited and no GPU run was made for this report.

---

## 0. Bottom line: two audit premises are wrong, and they were the ceiling

The audit concludes "the f16 46 TFLOPS path is not reachable from GLSL" and "INT8 for MoE is not
on the list". Both are false as stated, and each removes a 2–3× lever.

**(a) `v_dot2_f32_f16` *is* reachable from Vulkan GLSL on RADV, with f32 accumulation.**

- RADV advertises `VK_VALVE_shader_mixed_float_dot_product` whenever
  `compiler_info.has_accelerated_dot_product` is set (`src/amd/vulkan/radv_physical_device.c`,
  `.VALVE_shader_mixed_float_dot_product = pdev->info.compiler_info.has_accelerated_dot_product`),
  and `has_accelerated_dot_product` is true for every family except VEGA20-oddities, NAVI10 and
  GFX1013 (`src/amd/common/ac_gpu_info.c`). `CHIP_NAVI21` is in the enum after `CHIP_MI100`
  (`src/amd/common/amd_family.h`), so gfx1030 qualifies.
- The extension's feature `shaderMixedFloatDotProductFloat16AccFloat32` is hard-coded `true`
  (`radv_physical_device.c:1661`); the 16-bit-accumulate variant is gfx11+ only.
- The SPIR-V instruction `OpFDot2MixAcc32VALVE` (opcode **6916**, capability **6912**) maps through
  `spirv_to_nir.c` to `nir_op_f16dot2_fadd`, and ACO selects `v_dot2_f32_f16` for it
  (`aco_select_nir_alu.cpp:2144`, the `dst.regClass() == v1` arm). The audit already found that
  selector; what it missed is that a shader can *emit* the NIR op directly:
  `GL_EXT_spirv_intrinsics`. llama.cpp does exactly this in production
  (`vulkan-shaders/dot_product_funcs.glsl`):

```glsl
#extension GL_EXT_spirv_intrinsics : require
spirv_instruction(extensions = ["SPV_VALVE_mixed_float_dot_product"],
                  capabilities = [6912], id = 6916)
float v_dot2_f32_f16(f16vec2 a, f16vec2 b, float acc);   // one instruction: 2 MACs, f32 acc
```

Measured on gfx1030 (V620 microbenchmark, same silicon, 2.16 GHz sampled): **38.0 TFLOPS**, 86 % of
the 2×-FP32 nominal and **2.3× the achievable `v_fma_f32` rate (16.7 TFLOPS)**. rocBLAS/Tensile
HGEMM on an RX 6900 XT reaches **38.1 TFLOPS** (1.4093 ms for T=1024, N=10240, K=2560) — i.e. the
38 number is real in a library GEMM, not just a microbenchmark. This is the *accurate* 2× path:
no f16 accumulator, no 1/64 scale, no ±64 clamp, no flush — the failure mode of the 2026-11-28
attempt (`deadends.md`: "f16 tiles + f32 accumulate", 0 packed ops) does not apply. The do-not
there is "f16 arithmetic written in GLSL", and the intrinsic is precisely the way around it.

**(b) INT8 does not require requantizing weights in VRAM, and `v_dot4_i32_i8` is 4× FP32, not 2×.**

- llama.cpp's MMQ expands quantized weights to int8 **in shared memory, per tile**, and dots them
  with int8-quantized activations. VRAM stays at the 3.06 bpw GGUF; LDS grows by `BM×BK` bytes
  (4–8 KiB), which is free. The audit's exclusion ("grows the weight set by 2.2 GB") assumes a
  persistent i8 copy that nobody makes.
- Measured issue rates on gfx1030: `v_fma_f32` 0.754/clk, `v_pk_fma_f16` 0.767, `v_dot2_f32_f16`
  0.860, **`v_dot4_i32_i8` 0.726** — all full-rate, so ops-per-instruction is throughput. At 2.16 GHz
  that is **64.2 TOPS measured** for dot4 against 16.7 TFLOPS for f32: **3.8×**, and the nominal INT8
  ceiling at 2.25 GHz is **92.16 TOPS**, not 46.08. `v_dot8_i32_i4` measures 133.7 TOPS but needs
  int4 activations and is a quality dead end (llama.cpp RDNA2 fork: "Q4_0 DOT8 lossless W4A8:
  neutral to −0.7 %").

So the correct roofline ladder for this card is:

| instruction | ops/instr | measured achievable | nominal @2.25 GHz | real GEMM expectation |
|---|---:|---:|---:|---:|
| `v_fma_f32` | 2 | 16.7 TFLOPS | 23.04 | 12–14 (75–85 %) |
| `v_pk_fmac_f16` (f16 acc) | 4 | 33.9 TFLOPS | 46.08 | avoid (accuracy hacks) |
| `v_dot2_f32_f16` (f32 acc) | 4 | 38.0 TFLOPS | 46.08 | 28–34 (61–74 %) |
| `v_dot4_i32_i8` | 8 | 64.2 TOPS | 92.16 | 35–48 (38–52 %) |
| `v_dot8_i32_i4` | 16 | 133.7 TOPS | 184 | not usable (W4A4) |

"75–90 % of roofline" therefore means **75–90 % of the mixed ceiling**, not of 23.04 TFLOPS: a
GEMM that runs dot4 at 48 TOPS plus attention at 32 TFLOPS is at ~80 % of what the silicon can
issue; end to end that is 4,000+ tok/s shallow and ~2,800 at 32k once the non-GEMM work is counted.

---

## 1. Where the current 861 tok/s actually goes

861 tok/s × 9.16 GFLOP/token (shallow) = **7.9 TFLOPS = 47 % of the achievable f32 rate**, i.e.
the kernel is not 35 % off "peak" by accident — it is ~2.1× off even the scalar path.

Instruction accounting per thread per K-step (dense gemm2, TM=128, TN=128, 256 threads, 64 accs):

| item | instructions | source |
|---|---:|---|
| FMAs | 16 K × 64 acc = 1024 | `gemm2.comp` `acc[i][j] += wv[i] * xv[j]` |
| LDS reads | 16 K × 4 vec4 = 64 | `Wt[k][gq*TX+tx]`, `Xt[k][ty]` |
| dequant (Q6_K, 8 weights/thread/step) | ~8 × 30 = 240 | `dq8()`: 1 f16 + 8 `I8` loads, shifts/masks, 8 cvt, 8 fma |
| dequant LDS stores | 8 × 8 = 64 | `Wt[...][r>>2][r&3] = w[j]` — one b32 per weight |
| barriers | 2 per 16 K | 144 steps for K=2304 |

Dequant-to-f32 is **~240 ops per 1024 FMAs (23 %)** plus 64 single-dword LDS stores (6 %), before
the random-address codebook lookups inside `dq16()` — each `dq_grid8` is an LDS read at a per-lane
index, so those are bank-conflicted, not broadcast. In the IQ formats (the MoE majority) that is
the expensive half of the dequant path, and it is why the f16 experiment measured "+1 %": halving
the FMA instruction count buys almost nothing when the critical path is dequant + LDS + barrier.

**Do this first, before choosing any instruction:** run `gemm2`'s own knock-outs on the real
shapes — `KO=1` (no decode math), `KO=2` (1/TK of the FMA loop), both against `KO=0` — per format.
Three walls give the dequant / FMA / else split directly, and they decide whether P1 (width) or P2
(packed dequant) is the phase that pays. The milestone table in §7 brackets the two readings of the
evidence: on the raw instruction count FMA issue is ~50 % of the inner loop (so P1 halves it), while
L-023b's +1 % says the FMA phase is hidden behind dequant/LDS (so P1 is worth less). One knock-out
run settles it; do not commit to P1 before it.

Corollary: **the dequant tax scales as 1/RN**, and RN cannot grow because 8×8 = 64 accs already
saturates VGPRs. The only way out is to make the dequant produce *packed* data that the dot units
consume at 2–4 MACs per instruction:

| inner loop | instr per 16 outputs / 32 K | MACs | MAC/instr | expected |
|---|---:|---:|---:|---|
| f32 (today) | 512 FMA + ~120 dequant | 512 | 0.8 | 7–11 TFLOPS |
| f16 store + dot2 | 256 dot2 + ~60 cvt/stores | 512 | 1.6 | 17–24 TFLOPS |
| i8 expand + dot4 | 128 dot4 + ~30 expand + 32 scale-FMA | 512 | 2.8 | 25–40 TOPS |

That table is the whole playbook: **every candidate must be judged by instructions per MAC, and
anything that spends one instruction per weight per 8 tokens cannot exceed ~50 % of f32 peak.**

---

## 2. Q1 — How llama.cpp's Vulkan GEMM gets its prefill numbers

### 2.1 The two kernels

- `mul_mm.comp` — dequant-to-f16 tiles in LDS, `dot_product()` over `FLOAT_TYPEV2/V4`. With
  `DOT2_F16` (the RADV path, `device->dot2_f16`) it calls the `v_dot2_f32_f16` intrinsic above, in
  an `ACC_TYPE` (f32) accumulator. `ACC_F16` (f16 accumulate, packed `v_pk_fma_f16`) is a separate,
  older arm.
- `mul_mmq.comp` — int8 weights × int8 activations with `dotPacked4x8EXT` (`v_dot4_i32_i8`).
  `BK = 32`, `BK_STEP = 4` for non-MoE (one barrier per **128 K values**), `BK_STEP = 1` for
  `MUL_MAT_ID` (MoE, small token counts).

### 2.2 Tile configuration actually used on RDNA2

From `ggml-vulkan.cpp` (non-coopmat, non-coopmat2 path, which is what RADV gfx1030 gets):

```
l_warptile_mmq      = {128, 128, 128, 32,  WM=2*subgroup, WN=64, WMITER=2, TM=4, TN=4}
l_warptile_mmq_int  = {128, 128, 128, 32,  WM=2*subgroup, WN=64, WMITER=2, TM=4, TN=4}
l_warptile_mmq_int_k= {128, 128, 128, 32,  WM=2*subgroup, WN=64, WMITER=1, TM=4, TN=4}  // Q2_K..Q6_K, IQ3_S
m_warptile_mmq_int_k= {128,  64,  64, 32,  WM=1*subgroup, WN=32, WMITER=1, TM=2, TN=2}
s_warptile_mmq_int_k= { 32,  32,  32, 32,  WM=32,         WN=32, WMITER=1, TM=2, TN=1}
```

Notes that matter: K-quants get **WMITER=1** explicitly ("K-quants use even more registers,
mitigate by setting WMITER to 1"). The accumulator count is not a constant in the source — it is
`WMITER·TM·WNITER·TN` with `WNITER = WM·WN/(WARP·TM·TN·WMITER)`, so with the host-reported warp of
64 it is 128 f32 accumulators per thread at 128 threads/block, and at 32 it is 64. llama.cpp also
sets `RDNA_DEFAULT_SUBGROUP_SIZE = 32` (`ggml-vulkan-types.h`) and applies it to the matmul
pipelines, i.e. **it requests wave32 for these kernels on RDNA2** even when the tile arithmetic is
written in 64-lane terms. Concretely: 128-thread blocks, 4×4 thread tile, 4–8 N-iterations,
64–128 accumulators, and the medium/small variants for the 64- and 32-token MoE items. There is no
RDNA2-specific tile table upstream (the V620 guide lists that as a known gap), so these are the
generic "AMD, no matrix cores" defaults that still deliver 1,901 tok/s pp512 on a 6900 XT.

### 2.3 The patterns that produce the number

1. **Quantize activations, not weights, on the fly.** `block_b_to_shmem` packs f32 activations into
   q8_1 blocks (32 values + `d` + `Σq`, laid out `packed128` so one thread stores 16 B at a time);
   `block_b_to_registers` caches one block in 8 dwords + `ds`. Weights are expanded to i8 **in
   LDS** by `block_a_to_shmem` (Q4_K: 4 dwords + `dm`; Q6_K: 8 dwords + 2 scales; IQ3_S: 8 dwords
   + `d`).
2. **Everything is `dotPacked4x8EXT` on dwords.** One dot per 4 weights; 8 dots per 32-weight block;
   the per-block scale is applied **once** (`float(q_sum) * d_a * d_b ± bias`), not per weight.
3. **Register caching of the A fragment, reused across TN.** `cache_a[WMITER*TM]` costs 4×(8+1)
   dwords and feeds `TN` dots per element; `cache_b` is one block.
4. **One barrier per `BK_STEP × BK` K values**, not per BK: load 4 K-blocks of A and B into LDS in
   one unrolled burst, `barrier()`, then 4 × (LDS→regs, dots), `barrier()`.
5. **Deterministic block sums for affine quants.** `MMQ_B_SUMS`/`buf_b_qsum` store `Σq` per half
   block so Q4_K/Q5_K/Q6_K min-offsets are applied exactly; `MMQ_SUDOT` (+0x80 bias) is only used
   when the device accelerates *mixed* signedness — which gfx1030 does **not**, so the signed path
   is the one that runs.

### 2.4 What that buys on a 6900 XT

Community scoreboard (`llama.cpp` discussion #10879), Llama-2-7B Q4_0, Vulkan/RADV:

| card | pp512 t/s | effective TFLOPS (13.5 GFLOP/token) |
|---|---:|---:|
| RX 6900 XT | 1,901 (±37) | **25.6** |
| RX 6800 XT | 1,753 | 23.6 |
| RX 7900 XTX (RDNA3) | 3,727 | 50.2 |

25.6 TFLOPS on a dense Q4_0 model is **28 % of the 92 TOPS dot4 nominal, 40 % of the 64 TOPS
achievable** — and that is the bar our GEMM must clear first. Applying it to our FLOP mix at
shallow depth (9.16 GFLOP/token) gives **~2,800 tok/s**; apply it at 32k (12.53 GFLOP/token) and
attention has to improve too or the number is ~2,040.

---

## 3. Q2 — What Tensile/rocBLAS actually ships for gfx1030, and the 38 TFLOPS proof

`rocBLAS`'s gfx1030 HGEMM solutions (`library/src/blas3/Tensile/Logic/asm_full/navi21/
navi21_Cijk_Ailk_Bljk_HHS_BH.yaml`, 308 solutions; `HHS` = half in/out, **`HighPrecisionAccumulate:
true`** i.e. f32 accumulate):

| parameter | distribution | comment |
|---|---|---|
| MacroTile | 128×64 (most), 128×256, 64×64 | never 128×128 as the default pick |
| DepthU | 16 (143), 32 (68), 8 (97) | one barrier per 16–32 K, double-buffered |
| ThreadTile | **8×8** (105), 8×16, 4×4 | 64 f32 accs/thread |
| WorkGroup | **16×8 = 128 threads** (128), 16×16, 32×4 | 128 threads, not 256 |
| PrefetchGlobalRead / PrefetchLocalRead | true / true | **both levels double-buffered** |
| GlobalLoadVectorWidth / LocalReadVectorWidth | 8 / 8 | `f16x8` = 16 B = `ds_read_b128` |
| LdsPadA / LdsPadB | 0 / 0 | M-contiguous tile ⇒ no padding needed |
| VectorWidth | 8 | packed f16 arithmetic |
| ScheduleIterAlg | 1 with InnerUnroll 2 | I$ discipline |

And the measured result on this exact card, from a tuned rocBLAS table
(`StrataMod/bench/results/2026-10-05-rdna2-rocblas-table`): N=10240, K=2560, T=1024 in **1.4093 ms**
= **38.1 TFLOPS = 82.7 % of the 46.08 nominal** (86 % of the 44.2 measured-clock nominal). That is
the existence proof that a gfx1030 library kernel reaches the dot2 unit's practical peak with f32
accumulation.

Two lessons from the same table that apply directly to us:

- **Small-T tile selection is a 7× lever.** The *default* rocBLAS pick at T=799–1024 ran at
  **5.2–5.3 TFLOPS** (10.19 ms); the best of its own 237 solutions ran 1.41 ms. Our chunk sizes
  (512/1024) are exactly in that regime. Any tile decision made at T=8192 does not transfer down.
- **Consequence for the engine:** at T=1024 the dense q/gate GEMMs are 192 workgroups at TN=128
  (2.4 WG/CU) — the same starvation that makes rocBLAS pick a small-M solution. TN=64 doubles the
  grid at the cost of weight reuse that we do not need (weights are re-read per chunk anyway).

### 3.1 VGPR / occupancy arithmetic for gfx1030

- 128 KiB VGPR file per SIMD32 = 1024 dwords × 32 lanes; **32768 VGPRs per workgroup**, so a
  256-thread block caps at **128 VGPR/thread** (this is why the head-dim-256 FA kernel fails to
  launch in llama.cpp).
- Occupancy = `1024 / VGPRs-per-wave` waves/SIMD32: 64 → 16, 96 → 10, 128 → 8, 160 → 6, 256 → 4.
- Sweet spot measured: **8–10 waves/SIMD32** (i.e. 4–5 wave64 per SIMD, 16–20 per CU). At that
  point memory latency is covered by TLP and the dot pipe issues at 0.85. Budget ~96 VGPR per
  thread: 32–64 accumulators, 16–32 fragment registers, 8–12 addressing, 8 scratch.
- With 64 KiB LDS/WG hard cap and 2 WGs/CU the per-WG budget is **32 KiB**; at 1 WG/CU it is 64 KiB
  but you lose the ability to hide a barrier behind the other workgroup.

### 3.2 The double-buffer pattern (both levels)

```glsl
// LDS ping-pong + register-level fragment prefetch. One barrier per BK values.
// prologue: decode/stage block 0 into buf 0; barrier();
for (uint k0 = 0; k0 < K; k0 += BK) {
    uint b = (k0 / BK) & 1u, nb = b ^ 1u;
    // 1) start NEXT block's global loads (addresses into VGPR, no wait) and its dequant/expand
    //    into the other LDS buffer. These instructions interleave with the dots below.
    if (k0 + BK < K) stage_block(k0 + BK, nb);        // loads + cvt/expand + LDS stores
    // 2) register double buffer of the CURRENT block's fragments
    frag_t a0 = ld_frag(A, b, 0), b0 = ld_frag(B, b, 0);   // prefetch k=0
    for (uint k = 0; k < BK; k += U) {                     // U = 2 or 4 values per f16 pair group
        frag_t a1 = ld_frag(A, b, k + U), b1 = ld_frag(B, b, k + U);  // load k+1 BEFORE using k
        dot_block(a0, b0, acc);                            // 32–64 dots, no LDS dependency
        a0 = a1; b0 = b1;
    }
    barrier();                                             // publishes buf nb, retires buf b
}
```

The `a1/b1` load must be written *before* `dot_block` in the source: ACO will not hoist a load
across the dependent dot chain on its own at high register pressure, and the measured symptom is a
~20–25 cycle stall at every K iteration (16 iterations per step at TK=16 — the audit's "not
ALU-bound" observation). This is Tensile's `PrefetchLocalRead`, and it is the single highest-value
change that does not alter numerics.

---

## 4. Q3 — Prefill attention: FA2 on RDNA2 without matrix cores

### 4.1 Why `attn_pf` cannot reach peak as written

`RT=21` rows × 3 heads = 63 queries, **4 lanes per query**, `KB=16` keys staged as f32, per-key:

```glsl
d = 8 x vec4 f32 dot (=32 FMA) + shfl_xor(d,1) + shfl_xor(d,2)   // 2 cross-lane reductions
sc = d*scale + Tb; mn = max(m,sc); corr = exp(m-mn); pp = exp(sc-mn);
acc[e] = acc[e]*corr + pp*V[e]     // 8 vec4 = 32 f32 mul-add per key
```

Per key per lane: 32 MACs of QK as 32 scalar FMAs, 2 shuffles, 2 `exp` (¼ rate ⇒ ~8 cycles), 32 f32
mul-adds of accumulator rescale, 32 MACs of AV. The rescale alone is as expensive as the AV dot, the
two shuffles serialise the score, and `m`/`l`/`acc` form a loop-carried dependency chain — so ILP is
~1 and the 2 WGs/CU cannot cover it. Add a barrier per 16 keys.

### 4.2 The FA2 shape that fits this chip

Block over keys, not per key. One barrier per 32-key KV block, one softmax rescale per block:

- Workgroup **256 threads = 4 wave64 (or 8 wave32)**, **64 queries** × 4 lanes each (lane owns 32
  of the 128 dims), 1–3 KV heads per WG as today.
- KV block **BKv = 32 keys**, K and V staged **f16** into LDS (8 KiB each), ping-pong 2 × 16 KiB =
  32 KiB → 2 WGs/CU.
- Per block per lane: 32 scores (32 VGPR, f32), `rowmax` over 32 in registers, **32 `exp2`**, one
  rescale of the 32-dim accumulator, then AV.
- AV with `v_dot2_f32_f16`: convert `p` to f16 and pack **two keys per dot2**; V is already f16 in
  LDS. 16 dot2 per 32 dims per 2 keys ⇒ same instruction count as QK.
- QK with `v_dot2_f32_f16`: q in f16 registers (32 dims = 16 VGPR), K f16 from LDS.

Cost per lane per 32 keys: 512 dot2 (QK) + 512 dot2 (AV) + 32 exp2 (128 cycles) + 63 max/add + 32
rescale ≈ **1,250 cycles for 2,048 MACs = 1.64 MAC/cycle = 82 % of the 2 MAC/cycle dot2 rate**,
against ~1.1 today. That is the 1.5–2× attention win; at 32k (attention ≈ 30 % of chunk FLOPs)
it is worth 20–30 % of the chunk wall.

Register budget: acc 32 + scores 32 + q 16 + fragments 16 + addressing 10 ≈ **106 VGPR** → 9
waves/SIMD32, fine at 256 threads.

Causal masking stays cheap: a 64-query block spans 64 of 32k positions, so block-granular skipping
buys <1 % at depth (it matters only in the first chunk, where the current kernel already wastes
~2× by scanning to `khi`). Do not spend a phase on sparsity; spend it on the per-key dependency.

**Do not** widen the query tile or accumulate `BLOCK_M × 128` f32 per thread: measured uniformly
worse on gfx1030 (`rdna2-v620-architecture-guide/08-vllm.md` §8.4: "wider query tiles lose…
register pressure beats amortization"), and Triton `num_stages=1` beat 2–3 stages by ~2× on prefill
attention because of the 64 KiB LDS cap.

**Numerics gate:** f16 K/V/q changes results at the 1–2e-3 relative level (already measured on
2026-11-28: `l` rel 1.0–1.6e-3, acc rel 2.1e-3). That broke the *CPU-mirror* contract, not the KL
band. The mirror must emulate f16 conversion (round-to-nearest-even on store, f16→f32 widening on
load, f32 accumulation), or the test will keep rejecting a correct kernel.

---

## 5. Q4 — INT8 vs K-paired f16 for quantized weights: the decision

| | `v_pk_fmac_f16` | `v_dot2_f32_f16` | `v_dot4_i32_i8` |
|---|---|---|---|
| operand prep | dequant→f16, scale 1/64, clamp ±64 | dequant→f16, no scaling | expand→i8 in LDS, q8_1 activations |
| accumulator | f16 (overflow-prone) | **f32** | i32 per 32-block, f32 combine |
| measured achievable | 33.9 TFLOPS | **38.0 TFLOPS** | **64.2 TOPS** |
| MACs/instr | 2 | 2 | **4** |
| instr per 16 out / 32 K | 256 + cvt | 256 + cvt | **128** + ~30 expand + 32 scale-FMA |
| accuracy cost | f16 acc + rescale hacks (KL 0.0017 measured, passes) | f16 *storage* only (~2^-11 rel, below the 3-bit weight error) | i8 activations (~0.2 % per element, per-32 scale) |
| verdict | superseded | **safe default, use for attention and dense** | **fastest; use for MoE and Q8_0/Q6_K** |

Answers to the specific question:

- **`v_pk_fmac_f16` is dominated** by `v_dot2_f32_f16`: identical instruction count per MAC, lower
  measured issue rate (0.767 vs 0.860), and it forces the 1/64-scale + clamp + flush machinery that
  cost the 2026-11-28 attempts their accuracy budget. Delete it from consideration.
- **`dotPacked4x8EXT` is the right inner loop for the MoE** (70 % of prefill FLOPs). It is 1.7×
  the op rate of dot2 and 4× the MAC density, so it removes the dequant tax instead of halving it.
  The activation quantization is the only new error source, and it is exactly what llama.cpp ships
  for prompt processing on this card. Gate it with the existing KL oracle; if the MoE fails, keep
  dot4 for Q8_0 (already int8 on disk, zero additional error) and use dot2 elsewhere.
- **Realistic percentages:** dot4 at 35–48 TOPS in a real GEMM = **38–52 % of the 92 TOPS nominal,
  55–75 % of the 64 TOPS achievable**; dot2 at 28–34 TFLOPS = **61–74 % of 46.08**. Do not plan
  against 46 TOPS for dot4 — that number is half the hardware.
- **`v_dot8_i32_i4` is out**: it needs int4 activations (W4A4), and the RDNA2 fork measured it
  neutral-to-negative end-to-end even when bit-exact.
- **Format work per 32-weight block** (~10–20 instructions, i.e. 0.3–0.6 instr/weight, vs 3.75
  for dequant-to-f32). The i8 expansion is *lossless* for every format whose codes are integers —
  there is no weight-precision cost, unlike dot2's f16 store:
  Q8_0 → already i8 (just the per-32 scale); Q6_K → 8 dwords + 2 scales, minus-32 bias folded into
  `Σx`; Q4_K/Q5_K → nibble/5-bit extract + `dm` affine (`a·Σqx + b·Σx`); IQ2_XXS/IQ2_XS/IQ2_S/
  IQ3_XXS → integer grid lookup + sign XOR/subtract, one scale per 32; NVFP4 → integer E2M1 values
  ×2 with the ½ folded into the block scale.
  **Exception:** `IQ4_NL`'s 16-entry table is fractional (−1.0, −0.7, …); an i8 table is a
  requantization, not an expansion. Its 4 layers of `ffn_down` (audit §1) stay on dot2/f32.

The affine correction is exact and costs one extra FMA per output per 32 K:

```
acc += d_w * d_x * qsum            // IQ2/IQ3/NVFP4 (bias-free)
acc += a_w * a_x * qsum + b_w * xsum   // Q4_K/Q5_K/Q6_K (needs Σq of the activation block)
```

`xsum` is per (token, 32-K block), computed once during staging with 8 dot4 against
`0x01010101`, stored next to the scale — llama.cpp's `block_b_cache.ds.y`.

---

## 6. The playbook

Each phase is independently shippable, has its own ISA gate and oracle gate, and keeps the current
kernel as the bit-exact fallback (`gemm2` / `attn_pf` stay in the tree; new files `gemm4.comp`,
`attn_pf4.comp`).

### P0 — Pipeline before width (no numerics change) — 861 → 1,050–1,250 tok/s

1. Promote `gemm3` (double-buffered, one barrier/step) and raise its step to **BK = 32** (keep two
   LDS buffers; f32 needs 64 KiB at TM=TN=128, so use **TM=128, TN=64** → 48 KiB, 1 WG/CU, or
   TM=64/TN=64 → 32 KiB, 2 WGs/CU).
2. Add the **register fragment double buffer** (§3.2). This is the change that removes the per-K
   LDS stall.
3. **Tile sweep at the real chunk sizes** (512 and 1024), not at 8192: (TM,TN) ∈ {64×64, 128×64,
   128×128} × BK ∈ {16,32} and pick by measured wall at T=512/1024. rocBLAS's own table shows a 7×
   spread here. The 2026-11-25 "tile space is optimal" record applies to the *f32 32 KiB* kernel;
   P1 halves that footprint, so the sweep must be repeated after P1, not reused.
4. Do **not** re-try split-K (dead end 2026-11-25) or `tx=64` (LDS 256-row overflow → NaN).

Gate: `selftest --filter gemm` 0 FAIL, bit-identical logits (f32 order unchanged if BK only changes
the barrier, not the K order — verify), ISA unchanged, and a wall-clock win at T=512 **and** 1024.

### P1 — `v_dot2_f32_f16` GEMM (accurate 2×) — 1,250 → 1,400–1,700

1. Add the intrinsic declaration to a new `dot2.glsl`, and a `spec` constant `DOT2` so the same
   source compiles both arms; gate on the device extension at startup, fall back to `gemm2`.
2. Store dequantized weights and activations as **f16 in LDS** (halves LDS traffic, halves the tile
   footprint, enables BK=32 at 2 WGs/CU). No 1/64 scale, no clamp, no flush — f32 accumulator.
3. Inner loop: `for kp: acc[i][j] = v_dot2_f32_f16(w2[i], x2[j], acc[i][j])`. Weights already paired
   `(k, k+1)` in the LDS write (as `gemm3`'s `Wt16` does) so the inner loop has zero repacking.
4. Attention: leave `attn_pf` alone in this phase.

Gate: ISA ≥ 1024 `v_dot2_f32_f16` and **0** `v_fma_f32` inside the K loop (`RADV_DEBUG=shaders`
or `glslc -O | spirv-dis`), KL ≤ 0.0017 short / deep (same band as L-023b), no nonfinite, wall win
at T=512 and 1024. If the intrinsic is rejected by glslang/ACO, stop and report — do not fall back
to f16 arithmetic (that is the recorded dead end).

### P2 — `v_dot4_i32_i8` GEMM for MoE + Q8_0/Q6_K — 1,700 → 2,400–2,800

1. Start with **Q8_0** (dense `attn_q/o/k/v` on 12–20 layers): weights are already i8, so the only
   new work is the activation quantizer and the per-32 scale. Smallest diff, clearest ISA payoff.
2. Generalize to the MoE formats (IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/NVFP4 down): expand to i8 in LDS
   per `BK` step, one scale per 32, exact affine correction where the format has a min.
3. Tile: **64×64×32**, 256 threads, 16 accs/thread, ~64 VGPRs, 4 WGs/CU, LDS 8 KiB (A+B, ping-pong)
   + scales. Try 128×64×32 (32 accs) as the second candidate.
4. LDS layout for the i8 tile: the dot wants 4 consecutive K per dword, the banks want M-contiguous
   rows. Use the K-group-major layout `A[kq][row]` (dword index `kq*TM + row`, one `ds_read_b32`
   per k-group, 8 per row per 32 K, conflict-free), or row-major 32 B rows with an XOR swizzle on
   the two 16 B halves by `(row & 3)`. Row-major 32 B with no swizzle is a 2-way conflict in every
   4-lane phase — measurable, avoid.
5. Barriers: one per `BK × BK_STEP` (llama.cpp uses 128 K). With BK=32, `BK_STEP=4` → 2 barriers per
   128 K instead of 16.

Gate: ISA ≥ 1500 static `v_dot4_i32_i8` at the shipped unroll (128 per thread per BK step before
unrolling), 0 `v_fma_f32` in the loop body, KL band, `spec-check` unaffected
(prefill only), wall at T=512/1024 and 32k. If the MoE KL fails, ship Q8_0-only and keep dot2 for
the experts.

### P3 — `attn_pf4`: block-softmax + dot2 — 32k +20–30 %, shallow +3–5 %

Implement §4.2: 64 queries/WG, 32-key f16 KV blocks, per-block max/rescale, `exp2`, dot2 for both
QK and AV, one barrier per block. Keep the KVarN axis staging and the `grid.z` key split untouched
(both exist for TDR reasons).

Gate: 32k forward bit-identity is *not* available (f16); use KL ≤ 0.002 and the CPU mirror updated
for f16. TDR: keep the ≤48k/`grid.z` bounds.

### P4 — shape and chunk — 2,500 → 3,000–3,300 shallow

1. **Chunk 2048** wherever the serve cap allows (audit P5: 512→1024 was +19 %; 1024→2048 halves
   expert re-reads again). This also fixes the small-T tile regime.
2. TN=64 for the dense projections at chunk ≤ 1024 (doubles the grid; 2.4 → 4.8 WG/CU).
3. Grid swizzle for MoE items already exists (`SWIZZLE`); extend it to the int8 kernel so
   consecutive experts (same weight pages) land on different CUs.
4. Persistent kernel / `gridsync` between the four dense projections (q, gate, o) is *not* worth
   it at these tile counts; dispatch bubbles are 1–2 % of a prefill chunk, unlike decode.

### P5 — stretch: 3,300 → 4,000+

Only after P0–P4 are green. Levers, in order of expected value: BK=64 with 4 WGs/CU for IQ3
(the LDS budget allows it: 64×64×64 i8 × 2 operands × 2 buffers = 16 KiB); dot4 on the dense Q4_K/Q5_K/Q6_K; a second
`grid.y` split so each WG owns one (expert, token-block) pair with TN=128 when an expert has ≥128
tokens; `v_dot2` for `ctrl`/`conv` (small, but 380 dispatches/token).

---

## 7. Milestones (chunk 1024, honest arithmetic)

`tok/s = TFLOPS_effective / GFLOP-per-token`, 9.16 shallow / 12.53 at 32k. "vs 23.04" is the
audit's denominator; "vs mixed ceiling" is the instruction-mix-weighted rate in use
(72 % dot4 at 64 TOPS + 28 % dot2 at 38 TFLOPS at 32k = 56.7; 98.8 % dot4 at shallow = 63.6).

| stage | shallow tok/s | @32k tok/s | TFLOPS eff. (shallow / 32k) | vs 23.04 | vs mixed ceiling | basis of the estimate |
|---|---:|---:|---:|---:|---:|---|
| today | 861 | 809 | 7.9 / 10.1 | 34 / 44 % | 12 / 18 % | LOG L-004/L-025 |
| P0 pipeline (f32) | 1,050–1,250 | 950–1,100 | 9.6–11.4 / 11.9–13.8 | 42–50 / 52–60 % | 15–18 / 21–24 % | removes the per-K LDS stall + half the barriers; reaches 55–65 % of the 16.7 f32 rate |
| P1 dot2 GEMM | 1,400–1,700 | 1,200–1,450 | 12.8–15.6 / 15.0–18.2 | 56–68 / 65–79 % | 20–25 / 27–32 % | halves the FMA phase only, ×0.75 wall if FMA issue is half of it; dequant/LDS unchanged |
| P2 dot4 GEMM | 2,400–2,800 | 1,600–1,950 | 22.0–25.6 / 20.0–24.4 | 95–111 / 87–106 % | 35–40 / 35–43 % | GEMM at 22–26 TOPS-eq = 34–40 % of the 64 TOPS achievable |
| P3 attn FA2+dot2 | 2,500–2,900 | 2,000–2,400 | 22.9–26.6 / 25.1–30.1 | 99–115 / 109–131 % | 36–42 / 44–53 % | attention ×1.7 at 28 % of 32k FLOPs; shallow +4 % |
| P4 chunk/tiles | **3,000–3,300** | **2,300–2,700** | 27.5–30.2 / 28.8–33.8 | 119–131 / 125–147 % | 43–48 / 51–60 % | +10–15 % from chunk 2048 + the small-T tile pick |
| P5 stretch | **3,800–4,200** | **2,700–3,000** | 34.8–38.5 / 33.8–37.6 | 151–167 / 147–163 % | 55–61 / 60–66 % | dot4 at ~40 TOPS-eq (62 % of 64), attention at 30 TFLOPS, 20 % non-GEMM overhead |

Reading the table: **2,000–2,600 at 32k and 3,000–3,400 shallow is the well-supported target.** 4,000
is reachable only at shallow depth, and only if the dot4 GEMM sustains **~40 TOPS-equivalent (62 % of
the measured 64.2) with ≤20 % non-GEMM overhead**; at 32k the same kernel plus a 30 TFLOPS attention
lands at 2,700–3,000 and no further, because `2·C·(C+512)` FLOPs at 32k are already 29 % of the chunk
and grow with depth. The "vs 23.04" column exceeding 100 % is not an error: it is the point of §0,
the f32 number is the wrong roofline.

Sanity check against an independent implementation: llama.cpp on this card does 1,901 tok/s on a
dense 7B Q4_0 = 25.6 TFLOPS effective. P2 lands at 22–26 TOPS-equivalent on a harder
(8-expert, 3 bpw, 48-pass) workload, which is the expected ordering — the plan's first target is to
match a shipped kernel, not to beat a microbenchmark.

---

## 8. gfx1030 / ACO traps (each one has already bitten this repo or a cited project)

1. **64 KiB LDS per workgroup is a hard cap** (72 KiB fails to launch). Per-CU LDS is 128 KiB but
   not addressable by one WG. Two-stage pipelining costs 2× the tile; Triton's 3-stage default is
   why `num_stages=1` is worth ~2× on prefill attention.
2. **32768 VGPRs per block**: 256 threads ⇒ 128 VGPR/thread; exceeding it silently drops occupancy
   to zero and the launch is rejected. 64 f32 accs + 2×16 fragment regs + addressing is the edge.
3. **One instruction per clock per SIMD32, no VOPD** (that is RDNA3). Instruction count is the
   currency; a scalar f32 op where a dot would do is 2–4× wasted throughput.
4. **ACO does not synthesize dot instructions from GLSL f16 arithmetic.** Measured twice in this
   repo: 0 `v_pk_fma_f16`, 0 `v_dot2_f32_f16`, truncating `v_cvt_pkrtz_f16_f32` + scalar
   `v_cvt_f32_f16` + `v_fma_f32`. Use `dotPacked4x8EXT` (built-in, works) or the
   `GL_EXT_spirv_intrinsics` form (works, validated by llama.cpp on RADV). Never "hope the compiler
   fuses it".
5. **`v_dot2_f32_f16` needs an f32 destination register class.** If the accumulator is inferred as
   f16 you get `v_dot2_f16_f16` (f16), with all the overflow problems. Keep the chain in `float`
   and never assign a `f16vec2` accumulator around it.
6. **Mixed-signedness packed dot is not accelerated on gfx1030**
   (`integerDotProduct4x8BitPackedMixedSignednessAccelerated = false`); `dotPacked4x8EXT(int,uint)`
   is the slow path. Both operands signed, or both unsigned — plus the +0x80 bias trick if a format
   is unsigned (Q4_K/Q5_K nibbles).
7. **A barrier inside lane-divergent control flow hangs the card** (LOG L-020). Every `barrier()`
   must sit in wave-uniform control flow; the existing `subgroupBroadcastFirst` guard pattern is
   mandatory, not stylistic.
8. **RADV never faults on OOB LDS.** The 2026-11-25 `tx=64` experiment timed 33 % faster and wrote
   NaNs past the 256-row staging budget. Every tile knob must be validated on logits in the same
   run, never on timing alone.
9. **10 s compute-ring TDR.** One WG scanning 131k keys wedges the device; the `grid.z` key split
   and the ≤48k onset are load-bearing. Any new attention kernel keeps them.
10. **Replay cache**: in-process A/B without `AUX_NO_REPLAY=1` measures the first arm. All kernel
    sweeps are separate processes or fresh cache keys.
11. **Split-K via global atomics is 25.6× slower** than partials + combine on this card; contended
    global atomics are 1100× (all-to-one). LDS atomics are fine (1.2×).
12. **`__builtin_nontemporal_load` / cache hints are no-ops** on gfx1030. Do not design around IC
    residency for weights.
13. **`exp` is ¼ rate**, but attention is not softmax-bound: 32 `exp2` per 1,024 dot2 is 12 %. Fold
    `scale*log2(e)` into q once; do not build a polynomial exp.
14. **`[[unroll]]` on the whole K loop** bloats I$ (~32 KiB) and slows down; Tensile uses
    `InnerUnroll 2`. Unroll 2–4, not 72.
15. **f16 storage of dequantized weights** costs ~2^-11 relative per weight — below IQ3_XXS's own
    error, but the *CPU mirror tests* must model the conversion or they will report a false failure
    (this is exactly what happened on 2026-11-28).
16. **Format range assert**: assert every expanded magnitude ≤ 127 before packing — a wrapped byte
    is silent and looks like a quality regression. Integer-code formats (Q4_K/Q5_K/Q6_K/Q8_0,
    IQ2*/IQ3_XXS, NVFP4×2) are safe; `IQ4_NL` is not expandable (fractional table) and must not be
    routed through dot4.
17. **Wave size: measure, don't assume.** The HIP microbenchmark shows wave64 **+36 %** on an
    ALU-bound loop (one instruction stream drives 64 lanes, halving per-lane loop overhead), yet
    llama.cpp — the fastest shipped kernel on this card — *requests* wave32 for its matmul pipelines
    on RDNA2 (`RDNA_DEFAULT_SUBGROUP_SIZE = 32`). Our 256-thread geometry is 4 wave64 or 8 wave32;
    the switch changes broadcast reuse (`TX=16 × ty 0..3` vs `0..1` per wave64 LDS transaction) and
    per-instruction width. A/B once per kernel via `VK_EXT_subgroup_size_control`; expect ≤5 %, do
    not spend a phase on it before P0–P2.
18. **Extension gating at startup**: enumerate `VK_VALVE_shader_mixed_float_dot_product` and check
    `shaderMixedFloatDotProductFloat16AccFloat32`; if absent, run the f32 kernel. Do not ship a
    single binary that assumes it.

---

## 9. Verification protocol (what "green" means per phase)

Per phase, in this order, one GPU run each:

1. **ISA**: `RADV_DEBUG=shaders` (or `glslc -O --target-env=vulkan1.3 | spirv-dis`) — count the
   target opcode; assert ≥ the phase's threshold and 0 scalar FMAs in the inner loop. A phase with
   the wrong ISA is not measurable.
2. **Occupancy**: `llvm-calc-occupancy -mcpu=gfx1030` on the dumped kernel (or the
   `RADV_DEBUG=shaderstats` VGPR count); assert waves/SIMD32 ≥ 8 and ScratchSize = 0.
3. **Correctness**: `selftest --filter gemm` (0 FAIL) and the 32k forward KL gate
   (`kl ≤ 0.0017`, `top1 ≥ 0.99`, 0 nonfinite) in the same binary as the arm under test; for
   attention, update the CPU mirror to the f16 contract first.
4. **Wall**: T=512, T=1024, and the 32k live prefill (L-022 cap), ≥3 repetitions, service stopped,
   thermal drift noted (LOG L-005: 10–20 % session variance).
5. **Record**: one `kernel-kb/records/…` file per attempt, including the dead ends; add a
   `deadends.md` line for every rejected knob with its do-not condition.

Ship order matters: P0's wall win is a prerequisite for measuring P1 (otherwise the ALU width is
hidden behind the pipeline stall, which is precisely why L-023b/c measured +1 %).

---

## 10. Open items / not verified here

- The dot4/dot2 issue rates come from a 72-CU V620 microbenchmark (same silicon, 2.16 GHz sampled)
  and a 72-CU rocBLAS table; an 80-CU 6900 XT at 2.25 GHz should be ~10 % higher in absolute terms
  and identical in ratios.
- The 38.1 TFLOPS rocBLAS figure is measured on an RX 6900 XT but with ROCm 10 / rocBLAS 5.6, not
  RADV. The RADV dot2 path is validated only by ISA presence in llama.cpp, not by a published
  gfx1030 number — P1's first job is to produce that number.
- `VK_VALVE_shader_mixed_float_dot_product` presence on this exact Mesa 26.0.8 install is inferred
  from Mesa source (`has_accelerated_dot_product`), not from a `vulkaninfo` run — the check is
  cheap and should be the first line of the P1 record.
- No measurement exists for i8 expand throughput on IQ3_XXS at our tile shapes; the 0.3–0.6
  instr/weight figure is an instruction count of the existing `dq16` path, not a measurement.

## Sources

- llama.cpp: `ggml/src/ggml-vulkan/vulkan-shaders/{mul_mm.comp,mul_mmq.comp,mul_mmq_funcs.glsl,
  mul_mmq_shmem_types.glsl,dot_product_funcs.glsl}`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`
  (warptile tables, `dot2_f16` gate), discussion #10879 (RX 6900 XT pp512 = 1,901 t/s).
- Mesa: `src/amd/vulkan/radv_physical_device.c` (VALVE extension + feature),
  `src/amd/common/{ac_gpu_info.c,amd_family.h}`, `src/compiler/spirv/spirv_to_nir.c`,
  `src/amd/compiler/instruction_selection/aco_select_nir_alu.cpp`.
- SPIR-V: `SPV_VALVE_mixed_float_dot_product` (capabilities 6912–6915, `OpFDot2MixAcc32VALVE` = 6916).
- rocBLAS/Tensile: `library/src/blas3/Tensile/Logic/asm_full/navi21/navi21_Cijk_Ailk_Bljk_HHS_BH.yaml`
  (308 solutions, HPA = f32 accumulate).
- `StrataMod/bench/results/2026-10-05-rdna2-rocblas-table` (38.1 TFLOPS at T=1024; 5.2 TFLOPS
  default at T=799).
- `leapdragon/rdna2-v620-architecture-guide` ch. 1 (measured instruction rates, LDS, VGPR,
  occupancy, memory rules), ch. 5 (`num_stages=1`, `tl.dot` → `v_dot2c_f32_f16`), ch. 7 (llama.cpp
  RDNA2 wins/rejections, DOT8 neutral), ch. 8 (prefill attention: wider query tiles lose).
- `Vop3p/dual-6900xt-flash-next-tuning` (`docs/mechanisms.md`: MMQ is VALU-issue-bound at 70–77 %,
  fewer instructions per dot is what helped; llama.cpp patches).
- In-repo: `bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md`, `engine/LOG.md` L-004/L-020/L-022/
  L-023b/L-023c/L-025/L-027, `kernel-kb/deadends.md` (gfx1030 rows 11-25 … 11-29),
  `kernel-kb/records/2026-11-28_gemm2-attn-pf_fp16-lds-staging_attempt01.md`.
