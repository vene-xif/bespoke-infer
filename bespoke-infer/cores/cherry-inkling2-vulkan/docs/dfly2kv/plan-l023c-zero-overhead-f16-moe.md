# L-023c — zero-overhead F16 MoE scale fold + dead-barrier removal

Status: **READY FOR HANDOFF to omp-cc-worker**. Read-only preparation; no GPU, Cargo, Git writes, or repo edits were performed.

## 0. Frozen inputs and scope

- HEAD inspected: `dbc9527ad5c19144a3cd7cdefac90d196cf20064`.
- Target: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp`.
- HEAD shader SHA-256: `bb1219b245041c5e1e2a12df8c6d06b6ef85e378f0f08b928b443b88ff37c5f3`.
- HEAD shader is 324 lines; the verified candidate is 313 lines.
- Sources cross-checked: L-023b note, L-023b engine LOG/kernel-kb record, `cc62b186` and `7331ea79` shader diffs, `dq16.glsl`, `engine.rs` specialization sites, and gfx1030 pack-half facts.
- **Only `gemm2.comp` changes in the implementation diff.** Do not edit `dq16.glsl`, `mmv7.comp`, `engine.rs`, defaults, configs, or bundles in this stage.
- Preserve unrelated worktree changes. No deploy, service restart, or bundle regeneration.

The shipped gate_up path is `FMT=9, RAW=1, TX=16, RM=8, RN=4, TK=16, FP16=1, MOE=1`. The direct `dq16()` and `dq8()` branches are not the shipped hot path and intentionally retain their existing `w * (1/64)` stores.

## 1. Exact minimal patch

Apply this diff to the HEAD file above. Line numbers in the hunks are HEAD line numbers.

```diff
--- a/bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp
+++ b/bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp
@@ -74,7 +74,7 @@ void dq16r(uint r, uint ib, uint h, out float w[16]) {
         }
     } else {
         uint aux = rb32(r, o + 66u + 4u * ib);
-        float db = d * (0.5 + float(aux >> 28)) * 0.5;
+        float db = d * (0.5 + float(aux >> 28)) * (F16_MOE ? 0.5 / 64.0f : 0.5);
         for (uint l2 = 0u; l2 < 2u; ++l2) {
             uint l = 2u * h + l2;
             uint qq = rb16(r, o + 2u + 8u * ib + 2u * l);
@@ -131,7 +131,7 @@ void main() {
         off = GU32(p.items).v[5u + 3u * it];
         n_tok = GU32(p.items).v[6u + 3u * it];
         wbase += uint64_t(e) * p.expert_bytes;
-        sc = F32(p.scale).v[e];
+        sc = F32(p.scale).v[e] * (F16_MOE ? 64.0f : 1.0f);
     } else {
         uint n = p.n;
         if (n == 0u) n = tick_n(p.tick);
@@ -167,7 +167,6 @@ void main() {
     if (RAW != 0u) raw_load(kb >> 8);
     // X tile of the first step in registers; each step stores it and loads the next one (in flight during compute)
     vec4 xpre[XS];
-    vec4 xcur[XS];
     for (uint s = 0u; s < XS; ++s) {
         uint idx = t + 256u * s;
         uint kq = idx / TN;
@@ -199,7 +198,7 @@ void main() {
                     for (uint j = 0u; j < 16u; ++j) w[j] = 0.0;
                 }
                 if (!F16_MOE) for (uint j = 0u; j < 16u; ++j) Wt[16u * hh + j][r >> 2][r & 3u] = w[j];
-                if (F16_MOE) for (uint j = 0u; j < 16u; ++j) Wt16[16u * hh + j][r >> 2u][r & 3u] = float16_t(w[j] * (1.0f / 64.0f));
+                if (F16_MOE) for (uint j = 0u; j < 16u; ++j) Wt16[16u * hh + j][r >> 2u][r & 3u] = float16_t(w[j] * (FMT == 9u ? 1.0f : 1.0f / 64.0f));
             }
         } else if (dq16_fmt()) {
             for (uint q = t; q < TM * TK / 16u; q += 256u) {
@@ -226,16 +225,6 @@ void main() {
             }
             if (!F16_MOE) for (uint j = 0u; j < 8u; ++j) Wt[ul * 8u + j][r >> 2][r & 3u] = w[j];
             if (F16_MOE) for (uint j = 0u; j < 8u; ++j) Wt16[ul * 8u + j][r >> 2u][r & 3u] = float16_t(w[j] * (1.0f / 64.0f));
-        }
-        if (F16_MOE) {
-            for (uint s = 0u; s < XS; ++s) {
-                uint idx = t + 256u * s;
-                if (idx >= XV) break;
-                vec4 v = xpre[s];
-                xcur[s] = vec4((!isnan(v.x) && !isinf(v.x)) ? v.x : 0.0, (!isnan(v.y) && !isinf(v.y)) ? v.y : 0.0,
-                               (!isnan(v.z) && !isinf(v.z)) ? v.z : 0.0, (!isnan(v.w) && !isinf(v.w)) ? v.w : 0.0);
-            }
-            barrier();
         }
         for (uint s = 0u; s < XS; ++s) {
             uint idx = t + 256u * s;
@@ -249,10 +238,10 @@ void main() {
                 Xt[4u * kq + 3u][tok >> 2][tok & 3u] = v.w;
             }
             if (F16_MOE) {
-                Xt16[4u * kq][tok >> 2u][tok & 3u] = float16_t(clamp(xcur[s].x, -64.0f, 64.0f));
-                Xt16[4u * kq + 1u][tok >> 2u][tok & 3u] = float16_t(clamp(xcur[s].y, -64.0f, 64.0f));
-                Xt16[4u * kq + 2u][tok >> 2u][tok & 3u] = float16_t(clamp(xcur[s].z, -64.0f, 64.0f));
-                Xt16[4u * kq + 3u][tok >> 2u][tok & 3u] = float16_t(clamp(xcur[s].w, -64.0f, 64.0f));
+                Xt16[4u * kq][tok >> 2u][tok & 3u] = float16_t((!isnan(v.x) && !isinf(v.x)) ? clamp(v.x, -64.0f, 64.0f) : 0.0);
+                Xt16[4u * kq + 1u][tok >> 2u][tok & 3u] = float16_t((!isnan(v.y) && !isinf(v.y)) ? clamp(v.y, -64.0f, 64.0f) : 0.0);
+                Xt16[4u * kq + 2u][tok >> 2u][tok & 3u] = float16_t((!isnan(v.z) && !isinf(v.z)) ? clamp(v.z, -64.0f, 64.0f) : 0.0);
+                Xt16[4u * kq + 3u][tok >> 2u][tok & 3u] = float16_t((!isnan(v.w) && !isinf(v.w)) ? clamp(v.w, -64.0f, 64.0f) : 0.0);
             }
             if (k0 + TK < kb + kspan) {
                 xpre[s] = V4(xa[s] + uint64_t(k0 + TK) * 4u).v[kq];
@@ -288,7 +277,7 @@ void main() {
                     acc16[i][j] = fma(w2[i], x2[j], acc16[i][j]);
             }
             for (uint i = 0u; i < RM; ++i) for (uint j = 0u; j < RN; ++j)
-                acc[i][j] += (float(acc16[i][j].x) + float(acc16[i][j].y)) * 64.0f;
+                acc[i][j] += float(acc16[i][j].x) + float(acc16[i][j].y);
         } else {
             for (uint k = 0u; k < (KO == 2u ? 1u : TK); ++k) {
                 float wv[RM];
```

Post-patch anchors: scale at `77` and `134`; RAW store at `201`; fused X sanitation at `241-244`; remaining store-to-math barrier at `251`; unchanged packed-FMA loop at `262-277`; unscaled flush at `279-280`.

## 2. Why each edit is safe

### 2.1 Dead barrier and `xcur` removal

`xcur[s]` was introduced only to feed the deleted `Xabs` atomics. In L-023b it is thread-local, written and consumed by the same invocation, with no cross-thread reader. The barrier at HEAD `238` therefore has no producer/consumer pair to order.

The existing barrier at HEAD `262` remains before the FMA loop. It still publishes all `Wt16` and `Xt16` stores to every reading lane. The loop-top barrier and conditional RAW-superblock barrier remain unchanged. `WSKIP` still executes only after the store-to-math barrier.

Fusing sanitation into the existing `Xt16` store loop preserves the old order for each value: read `xpre[s]`, sanitize/clamp, store, then prefetch the next K tile into `xpre[s]`.

### 2.2 Weight scale fold

For shipped IQ3_XXS RAW decode, HEAD computes:

```text
w64 = round_f32(round_f32(round_f32(d * (0.5 + aux)) * 0.5) * grid) * 2^-6
```

The patch computes:

```text
w64 = round_f32(round_f32(d * (0.5 + aux)) * 2^-7 * grid)
```

`aux` is 0..15 and `grid` is a byte. For every finite f16 `d`, all intermediates remain normal f32 (minimum nonzero magnitude `2^-32`, maximum about `2.02e6`). Multiplication by `2^-6` is therefore exact and commutes with f32 rounding. An exhaustive in-memory check of all 260,046,848 finite-f16 `d` × `aux` × `grid` combinations found **0 f32-bit mismatches** before the existing f16 conversion.

The RAW store keeps `* (FMT == 9u ? 1.0f : 1.0f / 64.0f)`:

- `FMT=9`: `db` already contains `/64`; specialization folds the multiplier to 1, so no prescale VALU remains.
- `FMT=6/7/8`: their `db` constants are unchanged, so they still require `/64`; behavior is unchanged.
- Direct `dq16()` and `dq8()` stores remain unchanged. Removing their multiplies without scaling `dq16.glsl`/`dq8` would over-scale those paths by 64x.

This is why `dq16.glsl` and `mmv7.comp` must not be touched in L-023c.

### 2.3 Output scale fold

HEAD accumulates each TK step as `(a+b)*64` and applies `sc0` only in the epilogue. The patch accumulates `a+b`, then uses `sc0*64` in the same epilogue:

```text
old: v = (sum_k ((a_k+b_k)*64)) * sc0
new: v = (sum_k  (a_k+b_k))    * (sc0*64)
```

The f16 values convert exactly to f32; their nonzero sums are far above f32 subnormal range. For the finite normal model range, scaling by 64 is exact and distributes over the f32 additions. The multiply count drops from `RM*RN` per thread per `k0` to one per workgroup. The target KL/nonfinite gates below remain mandatory because this is a floating-point association change, not a formal proof for corrupt/nonfinite scale tensors.

### 2.4 Sanitization audit

The fused expression is exactly equivalent to HEAD:

```text
old: clamp(nonfinite(v) ? 0 : v, -64, 64)
new: nonfinite(v) ? 0 : clamp(v, -64, 64)
```

This includes signed zero. A 12-class check (`±Inf`, `NaN`, `±0`, in-range values, and values beyond ±64) produced 0 bit mismatches.

Keep both `isnan` and `isinf`. Removing `isinf` changes `±Inf` from zero to `±64`; replacing the guard with only `v == v` has the same semantic change. Those alternatives may remain finite, but they are not the L-023b behavior and are outside this minimal patch.

Hoisting sanitation to the initial/prefetch loads is semantically possible, but requires duplicated call sites or a helper and removes no additional ALU. Fusing at the existing store is the smaller, safer diff. It also removes the private `xcur[XS]` live range (`XS=1` vec4 = 4 VGPRs for GU/DN).

## 3. Mechanical verification already performed

No repo files were written and no GPU was used.

| Check | Result |
| --- | --- |
| Exact HEAD generic `gemm2.comp` + exact candidate through `glslc -O --target-env=vulkan1.3` | PASS |
| `spirv-val --target-env vulkan1.3` on both generic modules | PASS |
| Generic SPIR-V `OpControlBarrier` count | 4 → 3 |
| Specialized GU `FMT=9, RAW=1, F16=1` SPIR-V | PASS; barriers 4 → 3; `OpFMul` 6 → 5 |
| Specialized GU `FMT=9, RAW=0, F16=1` | PASS; barriers 3 → 2; `OpFMul` 6 → 6 (direct-store prescale intentionally retained) |
| Specialized RAW `FMT=6/7/8` | PASS; barriers 4 → 3; `OpFMul` unchanged |
| Specialized GU `TK=32` | PASS; barriers 4 → 3; `OpFMul` 6 → 5 |
| Specialized DN `FMT=10/11`, `TX=32`, `RN=8` | PASS; barriers 3 → 2; `OpFMul` unchanged |
| Dense `FP16=0` and dense `FP16=1` (`F16_MOE=false`) | PASS; identical opcode/constant inventory and same size |
| Packed-FMA source loop | byte-identical to HEAD |
| IQ3 scale-fold exhaustive f32 comparison | 260,046,848 cases, 0 mismatches |

For per-specialization static counts only, the in-memory verification copy enlarged the pre-existing `x2[RN]` declaration to `x2[8]`. Text-specializing `RN=4` otherwise makes glslc reject the dead `if (RN == 8u)` branch's `x2[4..7]` indices. That harness-only change is **not** part of the patch; the exact unmodified generic source compiled and validated separately.

## 4. LDS, spills, and packed-FMA expectations

### LDS

No `shared` declaration changes. Removing `xcur` affects VGPRs only.

- GU declared conservative size, including dead one-element `Wt/Xt` tails: **21,024 B**.
- L-023b ACO-measured GU size: **20,992 B**; expected unchanged.
- `3 * 20,992 = 62,976 B <= 65,536 B`, leaving 2,560 B; GU remains **3 workgroups/CU by LDS** and below 24 KiB.
- The existing L-023b record reports DN at **26,112 B**. That is above 24 KiB but still permits **2 workgroups/CU** (`52,224 B`). This diff cannot reduce it. If the acceptance wording literally requires every variant <=24 KiB, that condition is already false for DN and must not be reported as passing.

### Spills and `v_pk_fmac_f16`

- The packed-FMA loop is untouched, so the L-023b **3584 `v_pk_fmac_f16`** count is the expected target result.
- Removing `xcur[XS]` lowers source-level register pressure; no new persistent array is added.
- `glslc`/`spirv-val` cannot prove ACO register allocation or mnemonic counts. **0 spills and 3584 are target-compiler gates, not claims verified by this CPU-only session.**

## 5. Required worker gates

Run on the RX 6900 XT with the service stopped. Keep `CHERRY_GEMM2_F16=0` as the default.

1. **Build/compile**
   - `cargo build --release -p cherry-inkling2-vulkan`
   - Normal shader compilation plus `spirv-val` for every specialization used by the engine.
   - Confirm `mmv7` SPIR-V remains byte-identical; this patch does not touch its include.

2. **ISA/resource gate**
   - `RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 target/release/cherry-inkling2-vulkan forward ref/short.tokens --chunk 64 --last-only`
   - Require `v_pk_fmac_f16 = 3584`, `v_pk_mul_f16 = 512`, `ds_max_u32 = 0`.
   - Require 0 scratch load/store/spill operations.
   - Require GU shared bytes <=24 KiB, expected 20,992 B. Record DN separately; do not label DN <=24 KiB.
   - Confirm the dead per-`k0` barrier is absent. Source/SPIR-V proof is 4 → 3 generic barriers and 4 → 3 for RAW GU; the remaining RAW barriers are loop-top, RAW commit, and store-to-math.

3. **Correctness**
   - `CHERRY_GEMM2_F16=0`: short dump must remain bit-identical to a pre-patch binary.
   - `CHERRY_GEMM2_F16=1`, short vs `short.ref.f32`: nonfinite 0, KL <=0.0037, top1 >=1.000; preferably paired pre/post dump is bit-identical.
   - `CHERRY_GEMM2_F16=1`, deep32768 vs F16=0: nonfinite 0; preserve the L-023b band (KL about 0.0017, top1 about 0.990253).
   - `selftest` and `selftest --filter vision`: 0 FAIL, vision 6/6. Preserve the known L-022 final extra-engine-boot VRAM-exhaustion caveat if it appears.

4. **Speed A/B**
   - `AUX_NO_REPLAY=1`, `forward deep32768.tokens --chunk 512 --last-only`, alternating `0,1,1,0` after discarded warm-up.
   - Compare against L-023b F16=0 59.34 s and F16=1 62.71 s only as historical references; use fresh interleaved medians for the decision.
   - Do not flip the F16 default unless the measured win meets the owner's >=3% gate with all correctness gates clean. Stage 23c does not authorize deploy or bundle regeneration.

5. **Record**
   - Add an L-023c engine LOG entry and a kernel-kb attempt record with the actual ISA, LDS, spill, KL, nonfinite, and timing results.
   - If any target gate fails, stop at the failed gate and report it; do not relax tolerances or reintroduce `Xabs`/WTf.
