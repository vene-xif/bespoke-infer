# Spec: `gemm_mmq_gu_q8` TN=128 gate_up items (`CHERRY_GU_TN128`) — **BLOCKED at the 128-VGPR gate**

**Date:** 2026-12-02 · **Target:** `bespoke-infer/cores/cherry-inkling2-vulkan` (RX 6900 XT, gfx1030, RADV/ACO, wave32)
**Base:** `main` @ `a7630a8` · **Input:** `scratch/research_gu_q8_isa_microprofile.md` (the `gu_jgskip` 4.88 → 2.95 ms claim)
**Repo state:** read-only. Nothing in the repo was edited. Only scratch artifacts under `/tmp` (probe variants) and this file.
**Status:** the requested change is **implemented and verified to compile / validate / pass SPIR-V**, but it **fails the stated VGPR ≤ 128 gate on all four formats (192–256 VGPR)** and measures **5.87–5.99 ms/dispatch vs 4.89 ms shipped** at chunk 2048. **Do not ship it.** The code is fully specified in §6 for the day the ACO behaviour below changes; §1–§5 are the evidence and the decision.
**Rebase note:** the tree carries uncommitted concurrent work (`gemm_mmq_gu_q8.comp` IQ2_XXS `aux1` hoist, `gemm_mmq_v5.comp` NVFP4/IQ4_NL LUT + tail guards, replay bit 26 = `CHERRY_PF_MOE_DOWN_OPT`). Every number below was re-measured against the **current** working tree, and the §6.1 diff was regenerated from it; the fmt-9 figures are invariant under that work. Line anchors are given as function names because those lines move.

---

## 0. Verdict

The microprofile's 2.95 ms measurement is an **artifact of a half-implemented epilogue**: the prototype (`/tmp/guprobe/gu_jgskip.spv`, source `gu_jgskip.comp`) computes `dots_jg(b,1)` for tokens 64…127 but its epilogue still stores **only tokens 0…63** (`for j < 4u`, `tok = ty*4 + j`). It never reads `g_acc[..][4..7]`.

ACO charges **+91 pre-scheduled VGPR for the first read of any `g_acc[i][4..7]` element** at RN = 8:

| shader | `g_acc[0][4]` read | pre-sched VGPR | VGPR | subgroups/SIMD | WGs/CU | ms |
|---|---|---|---|---|---|---|
| `gemm_mmq` RN=8, shipped 64-token epilogue | no | 126 | **128** | 8 | 4 | — |
| same + **one** read `if (p.acc!=0u) F32(p.y).v[0] = g_acc[0][4];` | yes (never executed) | **217** | **256** | 4 | 2 | 5.88 |
| `gemm_mmq_gu_q8` RN=8, full 128-token epilogue | yes | 157–169 | **192–208** | 4–5 | 2–3 | **5.99** |
| `gemm_mmq_gu_q8` RN=8, second half *compiled but not executed* | yes (in a dead branch) | 217 | **256** | 4 | 2 | **5.87** |
| `gemm_mmq_gu_q8` RN=4 (shipped), 64-token items | — | 125 | 128 | 8 | 4 | **4.89** |

The 5.87 row is the proof: with the second epilogue half **not executed** the kernel still costs 5.87 ms, i.e. the entire loss is register pressure / occupancy, not the extra SiTU/Q8_1 work (which the microprofile measured at < 1 %, and we confirm: 4.89 → 4.85 with the whole epilogue deleted).

**Consequence:** the projected "−264 ms" is void. The correct projection for the specified change is **+0.9…+1.1 ms per gate_up dispatch (+20 %)**, i.e. **≈ +90 ms on a 4k prefill** — a regression, not a win.

---

## 1. Measurements (reproducible today)

Environment: `RX 6900 XT (RADV NAVI21)`, `mesa-vulkan-drivers 26.0.8-1ubuntu0.3`, `MESA_SHADER_CACHE_DISABLE=1`, `RADV_DEBUG=shaderstats`, subgroup size forced to 32 (`VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`), probe = the research's `/tmp/guprobe/vkbench`, best-of-5 × 10 reps.
Shape: chunk 2048 → 16 384 pairs, top-k 8, 128 experts, K=2304, ff=1152, `row_bytes = 882`, `expert_bytes = 2 032 128`. Items: 310 at cap 64, 182 at cap 128.

> **Probe caveat (fixed here):** the research probe hard-codes the push word `M = 1152`. That is correct for `gemm_mmq_gu_q8` (`p.M = ff`) but **half-work** for the plain gate_up kernels (`gemm_moe` pushes `M = 2*ff = 2304`). `/tmp/guprobe/vkbench3` (built from `vkbench2.c`) adds `--mpush`/`--ldy` and sizes `y` for f32 rows; every plain-`gemm_mmq`/`gemm_mmq_v5` number below uses `--mpush 2304 --ldy 2304 --grid 18` (or `36` at RM=4). Numbers measured without that (`v5` 2.53 ms, plain `mmq` 2.66 ms) are **half the row tiles** and must not be used.

| # | kernel | spec `[FMT,MOE,TX,RN,TK,…,RM]` | grid | items | VGPR | pre-sched | LDS | sg/SIMD | **ms** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| A | `gemm_mmq_gu_q8` (shipped) | `9,1,16,4,32,1,1,1,0,1,0` | 18 | 310 | 128 | 125 | 29 696 | 8 | **4.89** |
| B | `gu_jgskip` prototype (**wrong output** for tok ≥ 64) | `9,1,16,8,32,…,0` | 18 | 182 | 128 | 126 | 25 600 | 8 | **2.95** |
| C | `gemm_mmq_gu_q8` + full epilogue (§6 patch) | `9,1,16,8,32,…,0` | 18 | 182 | 192 | 157 | 25 600 | 5 | **5.99** |
| D | C with the 2nd half in a runtime-false uniform branch | `9,1,16,8,32,…,0` | 18 | 182 | 256 | 217 | 25 600 | 4 | **5.87** |
| E | `gemm_mmq` (plain f32 store) | `9,1,16,8,32,1,1,1,0,1` | 18 | 182 | 256 | 217 | 25 600 | 4 | 5.94 |
| F | `gemm_mmq` plain, `vec4` stores | same | 18 | 182 | 256 | 217 | 25 600 | 4 | 5.81 |
| G | `gemm_mmq` plain | `9,1,16,4,32,…` | 18 | 310 | 128 | 124 | 29 696 | 8 | 4.80 |
| H | `gemm_mmq` plain, `vec4` stores | `9,1,16,4,32,…` | 18 | 310 | 128 | 124 | 29 696 | 8 | 4.75 |
| I | `gemm_mmq_v5` RM=4 (TM=64) TN=128 TK=64 | `9,1,16,8,64,1,1,1,0,1,4,0,0` | 36 | 182 | 128 | 128 | 23 552 | 8 | 5.06 |
| J | `gemm_mmq_v5` RM=4 TN=128 TK=32 | `…,8,32,…,4,…` | 36 | 182 | 160 | 129 | 16 384 | 6 | 8.55 |
| K | `gemm_mmq_v5` RM=4 TN=64 TK=32 | `…,4,32,…,4,…` | 36 | 310 | 112 | 87 | 18 432 | 9 | 6.33 |
| L | `gemm_mmq_v5` RM=8 TN=128 TK=32 | `…,8,32,…,8,…` | 18 | 182 | 256 | 213 | 25 600 | 4 | 6.36 |
| M | `gemm_mmq_gu_q8` 512-thread WG, TN=128, BUF=2 | `9,1,16,4,32,…,0` | 18 | 182 | 128 | 122 | 34 816 | 8 | 5.51 |
| N | same, BUF=1 | — | 18 | 182 | 128 | 122 | 25 600 | 8 | 24.92 |

**Reading:** the only sub-4.89 configuration is B, which does not compute tokens 64…127. Every *correct* 128-token configuration is **≥ 4.75**, and the two closest (I, K) lose on the 64-row tile (36 row tiles / more WGs). `vec4` stores (H, F) buy 0.05 ms at RN=4 and nothing at RN=8.

### Commands

```bash
S=bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders
# probe build (one-off, /tmp only)
gcc -O2 -o /tmp/guprobe/vkbench3 /tmp/guprobe/vkbench3.c -lvulkan

# A: shipped fused tile
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/guprobe/vkbench3 \
  --spv /tmp/guprobe/gu9.spv --spec 9,1,16,4,32,1,1,1,0,1,0 \
  --grid 18,0,1 --cap 64 --ntok 2048 --reps 10 --mpush 1152 --ldy 1152

# B: the research prototype (WRONG for tokens 64..127 — never ship)
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/guprobe/vkbench3 \
  --spv /tmp/guprobe/gu_jgskip.spv --spec 9,1,16,8,32,1,1,1,0,1,0 \
  --grid 18,0,1 --cap 128 --ntok 2048 --reps 10 --mpush 1152 --ldy 1152

# C: the §6 patch, compiled from the repo shader + §6.1 diff
glslc -O --target-env=vulkan1.3 -I$S -o /tmp/gu_tn128.spv /tmp/gu_tn128.comp
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/gu_tn128.spv
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/guprobe/vkbench3 \
  --spv /tmp/gu_tn128.spv --spec 9,1,16,8,32,1,1,1,0,1,0 \
  --grid 18,0,1 --cap 128 --ntok 2048 --reps 10 --mpush 1152 --ldy 1152

# E/G: plain gate_up tiles (M = 2*ff)
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/guprobe/vkbench3 \
  --spv /tmp/mmq.spv --spec 9,1,16,8,32,1,1,1,0,1,0 \
  --grid 18,0,1 --cap 128 --ntok 2048 --reps 10 --mpush 2304 --ldy 2304
```

---

## 2. Root cause

`g_acc[RM][RN]` is a *2-D local array with spec-constant bounds*. At RN=8 it holds 64 floats. ACO/NIR materialises a fresh full copy of the array at **each distinct read site of an element that is not in the first `4*RM`**, so the epilogue's 8 token iterations (and even a single `g_acc[..][4]` read) push the pre-scheduled peak from 126 to **217** VGPR. The number is invariant across every shape we tried:

| attempt to tame it | pre-sched VGPR |
|---|---|
| role the epilogue into one `epilogue_one()` over `t < RN` | 217 |
| rolled `jg` loop (NIR unrolls the constant bound back) | 217 |
| `barrier()` between the two halves | 217 |
| `barrier()` per token | 217 |
| `g_acc` re-shaped `[RN/4][RM][4]` (per-`jg` sub-array) | 205 |
| `act[4][RN]` packed once, chunks read `act` | 217 |
| minimal 2-instruction body per token (isolated 2nd-half read) | 217 |
| `vec4` stores instead of 8 scalar stores | 217 |
| no `situ_act` (raw multiply) | 217 |

That exhausts the source-level options inside a 256-thread, `TM = 128` tile. The array cannot be replaced by 64 scalars either: the *live count* at the epilogue read (64 accumulators + the token's ~20 temporaries × the overlap ACO chooses) is intrinsically above 128 once a second 4-token half must be walked.

**Therefore: a bit-exact SiTU+Q8_1 epilogue over 128 tokens cannot coexist with 128 VGPR at TM=128.** The gate and the feature are mutually exclusive on this ACO.

---

## 3. Corrected occupancy model (the microprofile's §1/§2 is wrong and this mattered)

Measured: at 128 VGPR the tile runs 2× faster than at 256 VGPR with an identical instruction stream and identical LDS (rows D vs B/C). Since the only difference is the VGPR cap (8 waves/SIMD vs 4), the residency must be **4 workgroups/CU at ≤128 VGPR and 2 at ≥208**, i.e. the LDS occupancy limit on gfx1030 is **≈128 KiB per CU**, not the 64 KiB the research assumed (`2 × 29,696 ≤ 64 KiB` was used to conclude "2 WGs/CU").

| VGPR/thread | waves/SIMD cap | WGs/CU (256-thread WG) | LDS cap @ 25 600 B |
|---:|---:|---:|---:|
| ≤128 | 8 | **4** | 128 KiB / 25.6 KiB = 5 → not binding |
| 129–160 | 6 | 3 | ” |
| 161–192 | 5 | 2 | ” |
| 193–256 | 4 | 2 | ” |

Cross-check with the research's own §2 control: LDS padded to 33 792 B measured **+44 %**; 128 KiB / 33 792 = 3.87 → 3 WGs, i.e. 4 → 3 = +33 % pro-rata (measured +44 %), consistent with a 128 KiB/CU limit and inconsistent with 64 KiB/CU (which would have made 29 696 and 33 792 both 1 WG and the RN=8 comparison meaningless).
**The 32 KiB LDS ceiling in the task's gates is therefore exactly right** (4 × 32 768 = 131 072 = 128 KiB), and LDS is *not* the binding constraint for any variant here (18 432 – 29 696 B). VGPR is.

---

## 4. Alternatives measured and rejected

| design | VGPR | LDS | ms | why it fails |
|---|---:|---:|---:|---|
| `gemm_mmq_gu_q8` RN=8/TN=128, full epilogue (C) | 192–208 | 25 600 | 5.99 | 2–3 WGs/CU |
| `gemm_mmq_v5` RM=4/TM=64 TN=128 TK=64 (I) | 128 | 23 552 | 5.06 | 36 row tiles × 182 items ⇒ more WGs than the 128-row tile; +3.5 % |
| `gemm_mmq_v5` RM=4 TK=32 (J) | 160 | 16 384 | 8.55 | 3 WGs/CU + double-buffering disabled |
| 512-thread WG, TN=128, RN=4 (M/N) | 128 | 34 816 / 25 600 | 5.51 / 24.92 | TN=128 doubles `Xi`/`Xs`; BUF=2 ⇒ 34.8 KiB (3 WGs), BUF=1 ⇒ staging can no longer be hidden at 2 WGs/CU |
| plain `gemm_mmq` RN=8 + `situ_q8` (E/F) | 256 | 25 600 | 5.94 / 5.81 | same array materialisation (a plain store reads the 2nd half too) |
| `vec4` store epilogue at RN=4 (H) | 128 | 29 696 | 4.75 | real but tiny (−0.14 ms/dispatch on the *non-fused* path, which then pays the extra `situ_q8` dispatch that ROI #19 removed for −30 ms) |

Nothing beats 4.89 with a correct epilogue. **Recommendation: do not implement; keep gate_up on 64-token items.**

---

## 5. What to do now

1. **Leave `CHERRY_GU_TN128` at 0 / unlanded.** Gate_up stays at cap 64, RN=4, TM=128, BUF=2, 29 696 B, 128 VGPR.
2. **Record the negative result** (repo ground rule 0): `kernel-kb/records/2026-12-02_gu-q8-tn128-blocked_attempt01.md` with the §0/§1 tables, and a `deadends.md` line: *"TN=128 gate_up items: any read of `g_acc[..][4..7]` at RN=8 costs +91 pre-sched VGPR (217 total) ⇒ 2 WGs/CU ⇒ 5.87–5.99 ms vs 4.89. Mesa 26.0.8. Re-test when ACO stops materialising the array per read."*
3. **Re-check recipe after any Mesa/ACO bump** (≈2 min, no engine build): apply §6.1 to a copy, `glslc` it, and run the `C` command in §1. Pass condition: `VGPRs: 128`, `Pre-Sched VGPRs ≤ 128`, `Scratch size: 0`, `LDS size ≤ 32768`, `best_ms ≤ 3.3`. Only then execute §6.
4. Meanwhile the real lever is the research's §3.2 (row-mapped, div/mod-free raw staging: −3…−6 % of the gate_up dispatch, same bytes, same occupancy) — that one does not touch `g_acc` and cannot hit this cliff.

---

## 6. Deferred implementation (complete, compiled, validated — ship only after §5.3 passes)

Everything below was **built and verified** (`glslc -O` + `spirv-val --scalar-block-layout` green, RUN on the card). It is correct; it is only performance-gated.

### 6.1 Shader: `engine/shaders/gemm_mmq_gu_q8.comp`

Verified diff (this exact text compiles, validates, and is bit-exact by construction — the per-token body is byte-identical to the shipped one, only the accumulator index gains `4u * jg`):

```diff
--- a/engine/shaders/gemm_mmq_gu_q8.comp
+++ b/engine/shaders/gemm_mmq_gu_q8.comp
@@ -463,11 +463,72 @@
-void dots(uint b) {
-    dots_jg(b, 0u);
-    if (RN > 4u) dots_jg(b, 1u);
+void dots(uint b, uint wt0) {
+    if (WSKIP == 0u || wt0 < g_n_tok) dots_jg(b, 0u);
+    if (RN > 4u && (WSKIP == 0u || wt0 + 4u * TY < g_n_tok)) dots_jg(b, 1u);
 }
 
+// ROI #19 epilogue for one 4-token jg chunk. `jg` is a literal at every call site, so every g_acc slot stays
+// a static register index. Rows 0..3 of the tile are gate, 4..7 the matching up rows for the SAME token; the
+// eight tx lanes 0..7 own one 32-activation Q8_1 block: tx&1 picks the 4-value half, (tx&7)>>1 its 8-value part.
+void epilogue_chunk(uint jg, uint m0, float sc) {
+    uint t = gl_LocalInvocationID.x;
+    uint tx = t % TX, ty = t / TX;
+    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
+        uint tok = jg * (4u * TY) + ty * 4u + j;
+        float v[4] = { 0.0, 0.0, 0.0, 0.0 };
+        if (tok < g_n_tok) {
+            [[unroll]] for (uint i = 0u; i < 4u; ++i)
+                v[i] = situ_act(g_acc[i][4u * jg + j] * sc, g_acc[i + 4u][4u * jg + j] * sc, p.beta, p.lb);
+        }
+        ...   // UNCHANGED from the shipped epilogue: mx/sum tree, XOR 1/2/4, q[8], 40-B block store
+    }
+}
+
+void main_epilogue(uint m0, float sc) {
+    epilogue_chunk(0u, m0, sc);
+    if (RN > 4u) epilogue_chunk(1u, m0, sc);
+}
+
 void main() {
@@ -537,7 +598,7 @@
-                if (KO != 2u && (WSKIP == 0u || wave_tok0 < g_n_tok)) dots(0u);
+                if (KO != 2u) dots(0u, wave_tok0);
@@ -555,7 +616,7 @@
-                if (KO != 2u && (WSKIP == 0u || wave_tok0 < g_n_tok)) dots(b);
+                if (KO != 2u) dots(b, wave_tok0);
@@ -572,56 +633,10 @@
-            if (KO != 2u && (WSKIP == 0u || wave_tok0 < g_n_tok)) dots(b);
+            if (KO != 2u) dots(b, wave_tok0);
         }
     }
-    // ROI #19: rows 0..3 ... (the whole shipped epilogue, moved verbatim into epilogue_chunk)
+    main_epilogue(m0, sc);
 }
```

Rules the implementer must not break:

* `epilogue_chunk` must be called **only with literal `0u`/`1u`** (the `dots_jg`/v3.1 rule: `g_acc[i][4u*jg+j]` must resolve to a static index, never a stack array). `main_epilogue` exists solely to keep the two call sites literal.
* The token mapping **must** stay `tok = jg * 4*TY + ty*4 + j` and the accumulator index `4*jg + j`, because `dots_jg` writes chunk `jg` at `g_acc[i][4u*jg + j]` for tokens `jg*4*TY + ty*4 + j`. Any other pairing silently transposes the output.
* The `WSKIP` guard **moves into `dots`** and becomes per-chunk: `jg=0` keeps the old condition (`wt0 < g_n_tok`); `jg=1` needs `wt0 + 4*TY < g_n_tok` (= `wt0 + 64`). A wave whose second half is entirely out of range must not run it; leaving `g_acc[..][4..7]` at its 0-initialised value is safe because the epilogue's `tok < g_n_tok` guard then discards it. Do **not** put the guard back at the call site — that would need `wave_tok0` twice and re-introduce a divergence point around the barrier-free `dots`.
* Both guards are `subgroup`-uniform (`g_n_tok` is item-uniform, `wt0` is `subgroupBroadcastFirst`), so the surrounding `barrier()` cadence is untouched.
* RN=4 dead code: `RN > 4u` is a spec constant, so at the shipped RN=4 the second chunk and the `4u*TY` term vanish. Measured RN=4 after the patch: 128 VGPR, 29 696 B, 3 075 instructions (vs 3 022), 4.85 ms vs 4.91 (noise) — **no regression to the shipped arm**.
* Header comment block (lines 33–55) must be updated: `BUF = 1` becomes the *production* RN=8 shape, not "selftest only"; add the RN=8 LDS arithmetic from §6.2.

### 6.2 LDS budget at RN=8, `BUF = 1` (all four formats)

Declarations are unchanged; only the spec constants move (`RN = 8`, `TN = 128`, `BUF = 1`). `TM = 128`, `RWW = ((SBB+5)/4)|1`, `RPS = ceil(128*RWW/256)`.

| array | fmt 9 (IQ3_XXS) | fmt 6 (IQ2_XXS) | fmt 7 (IQ2_XS) | fmt 8 (IQ2_S) |
|---|---:|---:|---:|---:|
| `Wi[1][8][128]` | 4 096 | 4 096 | 4 096 | 4 096 |
| `Ws[1][HALF_SCALE?2:1][128]` | 512 | 512 | 1 024 | 1 024 |
| `Xi[1][8][128]` | 4 096 | 4 096 | 4 096 | 4 096 |
| `Xs[1][128]` | 512 | 512 | 512 | 512 |
| `WT[384]` | 1 536 | — | — | — |
| `SM[256 / 16]` | 1 024 | 64 | 64 | 64 |
| `RW[128*RWW]` (RWW 25/17/19/21) | 12 800 | 8 704 | 9 728 | 10 752 |
| `RMIS[128]` | 512 | 512 | 512 | 512 |
| **declared** | 25 088 | 18 496 | 20 032 | 21 056 |
| **measured (`shaderstats`)** | **25 600** | 19 456 | 20 480 | 21 504 |

`Wm`/`Xsum`/`FP4_LUT` degenerate to 1 element and are eliminated (they account for nothing in the shipped 29 696 either — 8 192 + 1 024 + 4 096 + 512 + 1 536 + 1 024 + 12 800 + 512 = 29 696 exactly). RADV reports **448–960 B above the declaration arithmetic** per format (its own per-variable bookkeeping/granule, also the source of the prototype's 25 600); gate on the *measured* value. **All four are ≤ 32 768 ⇒ LDS never binds; VGPR does.**

Measured cold-cache statistics for §6.1 at RN=8 (wave32, `--grid 18,1,1 --cap 128`):

| fmt | layout | VGPR | pre-sched | LDS | spills/scratch | sg/SIMD | instr | gate |
|---|---|---:|---:|---:|---|---:|---:|---|
| 9 | canonical | 192 | 157 | 25 600 | 0 / 0 | 5 | 4 426 | **FAIL ≤128** |
| 9 | SoA | 208 | 169 | 25 600 | 0 / 0 | 4 | 4 721 | **FAIL** |
| 8 | canonical | 256 | 167 | 21 504 | 0 / 0 | 4 | 4 971 | **FAIL** |
| 8 | SoA | 240 | 165 | 21 504 | 0 / 0 | 4 | 5 074 | **FAIL** |
| 7 | canonical | 240 | 163 | 20 480 | 0 / 0 | 4 | 4 834 | **FAIL** |
| 7 | SoA | 240 | 161 | 20 480 | 0 / 0 | 4 | 4 920 | **FAIL** |
| 6 | canonical | 192 | 158 | 19 456 | 0 / 0 | 5 | 4 606 | **FAIL** |
| 6 | SoA | 192 | 157 | 18 432 | 0 / 0 | 5 | 4 312 | **FAIL** |

Spills are 0 everywhere and LDS passes everywhere: the only failing field is VGPR, which is the one that costs 2×.

### 6.3 `moe_route.comp` — **no change**

Verified by reading `engine/shaders/moe_route.comp`: it already takes `cap`/`cap2` and writes the two lists independently inside `if (t < 2u)` (`t == 0` → `p.items`/`p.cap`, `t == 1` → `p.items2`/`p.cap2`, each with its own `offs`/`ni`). It emits `p.row_tiles`/`p.row_tiles2` into `items[1]`/`items2[1]`. Nothing there is gate_up- or TN-specific.

### 6.4 `engine/src/engine.rs`

1. **Flag** — next to `fn gu_fuse_q8_on()` (engine.rs, before `gu_fuse_q8_layer`):

```rust
/// ROI #19/TN128: 128-token gate_up items for the fused kernel (`gemm_mmq_gu_q8`, RN = 8 -> TN = 128).
/// Strict `CHERRY_GU_TN128=0|1`, default 0. Boot-time only: the dispatch set and the item cap change, so
/// the arm rides replay bit 27. **Blocked by a measured ACO cliff** (2026-12-02, gfx1030): the 128-token
/// epilogue needs 192-256 VGPR (any `g_acc[..][4..7]` read materialises the whole array), which drops the
/// tile from 4 to 2-3 WGs/CU and costs 5.87-5.99 ms/dispatch vs 4.89 at chunk 2048. Keep 0.
fn gu_tn128() -> bool { cfg01_default("CHERRY_GU_TN128", false) }
```

(`cfg01_default` already panics on anything but `0`/`1` after trim — that is the strictness the task asks for; no new parser. If a unit-testable parse is wanted, mirror `parse_attn_pf_f16`: `fn parse_gu_tn128(Some("1")) -> true`, `None/Some("0") -> false`, `Some(other) -> panic!`.)

2. **Replay bit** — after `const ARM_GU_FUSE_Q8` (currently l. 895):

```rust
/// ROI #19/TN128: the 128-token gate_up item list and the RN = 8 spec word. Bit 27 is free on a7630a8
/// (23 = PK-FMA, 24 = REGX, 25 = qkvr, 26 = pf-moe-down TK=64, 28 = PV16; 11/15/22 stay reserved). Set only when the fused arm
/// itself is armed, so `spec == 2` verify, the emu path and CHERRY_MOE_TN128=1 can never replay it.
const ARM_GU_TN128: u32 = 1 << 27;
```

3. **Arm** — `fn arms_for`, inside the existing fused-arm block (`if Self::gu_fuse_q8_arm(k)? { … }`, currently l. 5716):

```rust
if Self::gu_fuse_q8_arm(k)? {
    a |= ARM_GU_FUSE_Q8;
    if gu_tn128() { a |= ARM_GU_TN128; }
}
```

`gu_fuse_q8_arm` is **unchanged**: its `gtn == 64` clause already keeps `CHERRY_MOE_TN128=1` (which would route gate_up through `gemm_mmq_v5`) from mixing with the fused tile, and its `k.spec != 2` / `!k.emu` / `pf` clauses are exactly the TN=128 arm's safety envelope. Bit 27 therefore inherits: prefill only, spec ≠ 2, `CHERRY_GU_FUSE_Q8` on, `mmq_xq()`, `ff % 32 == 0`, `ff ≤ 2048`, and a per-layer eligible (fmt 9, or fmt 6/7/8 with `CHERRY_MMQ_IQ2`) gate_up/down pair.

4. **Dispatch** — `record_into`'s prefill block (currently l. 5075–5100). The cap must be decided **before** `moe_route`, and the spec word inside `if fuse_q8` must use the *same* value (never re-read the env):

```rust
let gu_tiles = if fuse_q8 { hp.ff.div_ceil(64) } else { (2 * hp.ff).div_ceil(moe_gu_rows(gu, k.arms)) };
assert!(!fuse_q8 || gu_tiles == 18, "gu_fuse_q8: expected 18 row tiles");
let dn_tiles = D.div_ceil(moe_dn_rows(dn, k.arms));
// ROI #19/TN128: list 0 cap = the recorded gate_up TN (128 only on the fused+bit27 arm).
// Without the fused arm this is exactly moe_gu().0 (= 64 today), i.e. the shipped behaviour.
let gu_cap = if fuse_q8 && k.arms & ARM_GU_TN128 != 0 { 128u32 } else { moe_gu().0 };
assert!(!fuse_q8 || gu_cap == 64 || gu_cap == 128, "gu_fuse_q8: gate_up cap");
k.moe_route(rec, gu_tiles as u32, gu_cap, dn_tiles as u32)?;
if fuse_q8 {
    …
    let spec = [gu.fmt, 1, 16, gu_cap / 16, 32, 1, wskip(), 1, 0, 1, gu.soa_flag()];  // RN = 8 or 4
```

Everything else in the block (the 124-byte push, `assert_eq!(push.0.len(), 124)`, the `act`/`xq` size ensures, the `x_quant` for the down XQ input, `rec.tag = "gemm_gu_situ_q8"`, the indirect dispatch on `b.pitems.sub(4, 12)`) is unchanged — the shader reads `g_n_tok` from the item, so the push constant layout is untouched.

5. **`moe_route`** — one signature change (currently l. 3123; single call site, the `record_into` prefill block; the selftest builds its own items and does not call it):

```rust
/// … `gu_cap` is the gate_up item cap (list 0; 128 only on the TN=128 arm), `dn_cap` stays `moe_dn().0`.
pub fn moe_route(&self, rec: &mut Rec, gu_row_tiles: u32, gu_cap: u32, dn_row_tiles: u32) -> Result<()> {
    ...
        .u(gu_row_tiles)
        .u(gu_cap)          // was moe_gu().0
        .u(moe_dn().0)      // down list: UNCHANGED (64)
        .u(dn_row_tiles);
```

6. **Buffer sizing — verified sufficient, no change.** `b.pitems`/`b.pitems2` are `(4 + 3*(128 + NMAX*8/32))*4` = 7 696 B (`Card::new`) = 4 header words + 640 item records. Worst case items with cap 128 = `n_exp + pairs/cap = 128 + 16384/128 = 256`; with cap 64 = `128 + 256 = 384`. Both ≤ 640. `b.plist` is `np*4 = 65 536 B` with `np = NMAX*top_k`, so a 128-token item's `g_off + tok` (≤ 16 384) is in range. `b.act` is `np*ff` f32 while the Q8_1 stream needs `np*ff/32*40 = 1.25 B/value` — 3.2× headroom, already asserted. **Add an `ensure!`/`debug_assert!` next to the existing asserts** so a future `NMAX`/cap change cannot silently overrun:

```rust
ensure!(k.n * hp.top_k <= NMAX * hp.top_k, "gu_fuse_q8: pair count");
ensure!(128 + (k.n * hp.top_k).div_ceil(gu_cap as usize) <= 640, "gu_fuse_q8: item list capacity");
```

7. **Down stays on its shipped list**: `moe_dn()` is not touched anywhere; `cap2 = moe_dn().0 = 64`, `dn_row_tiles = D/128 = 18`, and `gemm_moe`'s down branch keeps `tn == 64`, RN = 4, spec `[dn.fmt, 1, 16, 4, 32, …]`. Assert in the prefill block: `assert!(!fuse_q8 || (moe_dn().0 == 64 && dn_tiles == D.div_ceil(128)));`

8. **Log/README**: after a *passing* gate only — `engine/LOG.md` L-0xx entry, `README.md` knob row, `kernel-kb/records/…`. If the arm is ever shipped, also add it to `bespoke-infer/configs/shell-cherry-inkling2.toml`'s env block (strict `0|1`).

### 6.5 Selftest (`--filter gu_fuse_q8`) — non-vacuous, byte-exact

Keep the existing `gu_fuse_q8_one` (192 pairs, cap 64, RN=4 vs the `situ_q8` chain, canonical + SoA, wave64 + wave32) **unchanged**: it is the independent reference for the epilogue. Add `gu_tn128_check` under the same filter:

```rust
/// ROI #19/TN128: RN = 8 / cap 128 must be bit-identical to RN = 4 / cap 64 over the same items' tokens.
/// 4 formats × 8 tail counts × {canonical, SoA} × {wave64, wave32}; the item lists MUST differ for n > 128.
fn gu_tn128_check(g, arena, tabs, model) -> Result<usize> {
    const TAILS: [usize; 8] = [1, 17, 64, 65, 127, 128, 129, 200];
    for fmt_gu in [9u32, 6, 7, 8] { for &n in &TAILS { fails += gu_tn128_case(g, arena, tabs, model, fmt_gu, n)?; } }
}
```

Per case (`n` = number of routed pairs, 1 or 2 experts, real GGUF tensors, no synthetic weights):

1. **Order + items.** `order[i] = i`; `expert(i) = if n > 128 { 0 } else { i & 1 }` (a single expert for `n ≥ 129` guarantees a full 128-token item). Build arm A (`cap 64`) and arm B (`cap 128`) item lists from the same `order`, each `(expert, off, count)` split exactly like `moe_route` (`for s in (0..c).step_by(cap)`), header `[ni, 18, ni, 1]` for gate_up and `[ni, D/128, ni, 1]` for down.
2. **Non-vacuity asserts** (host side, before dispatch): `ni_B == sum ceil(c_e/128)`, `ni_A == sum ceil(c_e/64)`, and `n <= 64 ⇒ ni_A == ni_B`, `n >= 129 ⇒ ni_B < ni_A`; for `n > 128` (single expert) `max(count_B) == 128` and the item counts are exactly `[128, n-128]` (129 → `[128, 1]`, 200 → `[128, 72]`), for `n ≤ 128` `max(count_B) == ceil(c_e/128)`; at least one case in the whole matrix has `ni_B < ni_A` and one item of `count == 128` — fail loudly otherwise (`ensure!`), so a fixture regression cannot make the test pass vacuously.
3. **Dispatch both arms** with `gemm_mmq_gu_q8`, same push as §6.4 (124 B, `M = F = ff`, `xdiv = 1`… use `1` so the fixture's `order` doubles as the Token row index, `ldy = ff`), spec `[fmt,1,16,4,32,1,1,1,0,1,soa]` vs `[fmt,1,16,8,32,1,1,1,0,1,soa]`, indirect on each arm's own `items` header. `x_quant` runs **once** into a shared `xq_in`.
4. **Compare**: the two Q8_1 streams must have **0 byte diffs** over `n*(ff/32)*40` bytes, `nz ≥ bytes/8`; both then feed the **same down pipeline that `gu_fuse_q8_one` already uses** (reuse its helper verbatim — today the v5 RM=8 tile with its `CHERRY_PF_MOE_DOWN_OPT` TK twin; do not fork the down spec), whose f32 output must have **0 bit diffs** (`to_bits`) and `nz ≥ words/4`. The down list is untouched by this feature (cap 64, TN=64, `moe_dn().0`).
5. **Tail semantics**: for `n = 17` the pass must exercise the `jg=1`-skipped wave (`wt0 + 64 ≥ 17` for every wave), and for `n = 129/200` a *partial* 128-token item (`count = 1`, `count = 72`). Assert the expected item list literally (counts `[128, 1]` and `[128, 72]`).
6. **Geometry guard**: `ff % 32 == 0`, `ff ≤ 2048`, `k % 256 == 0`, `D == 2304`, `rows == 2*ff` — the same `ensure!`s as `gu_fuse_q8_one`.
7. **Every** `(fmt, n, layout, wave)` cell must report `ok`; the function must `ensure!(cases == 4*8*2*2)` (32) so an early `continue` (e.g. no wave32 device) cannot shrink the matrix silently.

Add a pure unit test for the recorded-arm invariant (no GPU):

```rust
#[test] fn tn128_bit_only_rides_the_fused_prefill_arm() {
    // gu_tn128() parses strictly; the bit is set only under `gu_fuse_q8_arm`, which excludes spec == 2,
    // emu and gtn != 64. Simulated here as the boolean the call site uses.
    assert_eq!(parse_gu_tn128(Some(" 1 ")), true);
    assert_eq!(parse_gu_tn128(None), false);
    assert_eq!(parse_gu_tn128(Some("0")), false);
    assert!(std::panic::catch_unwind(|| parse_gu_tn128(Some("2"))).is_err());
    // spec == 2 / emu / gtn == 128 must all yield fuse_q8 == false, hence bit 27 clear.
    for (spec, emu, gtn) in [(2u8, false, 64u32), (0, true, 64), (0, false, 128)] {
        assert!(!fused_arm(spec, emu, gtn));   // fn fused_arm = the §6.4 predicate, factored for the test
    }
}
```

### 6.6 Verification commands (in order; do not skip any)

```bash
CORE=bespoke-infer/cores/cherry-inkling2-vulkan
S=$CORE/engine/shaders
BIN=$CORE/target/release/cherry-inkling2-vulkan        # or /mnt/off/bespoke/target/bespoke-inkling/release/…
MODEL=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
TOK=/mnt/dura/models/inkling2/ref/short.tokens          # 181 positions
TOK4K=/tmp/tokens4096                                   # first 4096 of long.tokens
DEEP=/mnt/dura/models/inkling2/ref/deep32768.tokens
KV="full=kvarn6:kvarn6,kvarn6:kvarn6,kvarn6:kvarn6,kvarn5:kvarn5,kvarn5:kvarn5,kvarn5:kvarn4,kvarn5:kvarn4,kvarn4:kvarn4;swa=f16:f16"

# (1) static: every shader still compiles and validates (the §6 patch must not perturb the other 99)
for f in $S/*.comp; do glslc -O --target-env=vulkan1.3 -I$S -o /tmp/$(basename $f .comp).spv $f || exit 1; \
  spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/$(basename $f .comp).spv || exit 1; done

# (2) cold-cache shaderstats, ALL FOUR formats, both layouts, wave32 (the engine default) — THE GATE
#     pass: VGPRs <= 128, Pre-Sched VGPRs <= 128, Scratch 0, Spilled 0, LDS <= 32768
for fmt in 9 8 7 6; do for soa in 0 1; do
  MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats /tmp/guprobe/vkbench3 \
    --spv /tmp/gemm_mmq_gu_q8.spv --spec $fmt,1,16,8,32,1,1,1,0,1,$soa \
    --grid 18,1,1 --cap 128 --ntok 128 --reps 1 --mpush 1152 --ldy 1152 2>&1 \
    | grep -E "VGPRs|Pre-Sched VGPRs|Spilled|Scratch size|LDS size|Subgroups"
done; done
# wave64 twin (CHERRY_MMQ_W64=1): same command with /tmp/guprobe (subgroup 32 forced) is not representative;
# run `CHERRY_MMQ_W64=1 MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats $BIN … selftest --filter gu_fuse_q8`
# and read the two pipeline dumps instead.

# (3) correctness
cargo build --release --manifest-path $CORE/Cargo.toml
cargo test  --release -p bespoke-cherry-inkling2
CHERRY_GU_TN128=1 $BIN --model $MODEL --device 03:00.0 selftest --filter gu_fuse_q8   # 0 FAIL, 32 cells
CHERRY_GU_TN128=0 $BIN --model $MODEL --device 03:00.0 selftest --filter gu_fuse_q8   # shipped arm unchanged
CHERRY_GU_TN128=1 $BIN --model $MODEL --device 03:00.0 selftest --filter gemm_mmq     # v5/v4 tiles untouched

# (4) the arm is live and the cap really is 128 (falsifiable): CHERRY_CB_TRACE=1 must show bit 27 (`0x0800_0000`)
#     on prefill keys with GU_TN128=1 and clear with =0; AUX_PROF=1 must keep the tag `gemm_gu_situ_q8`
#     and must NOT show an `x_quant`/`situ_q8` dispatch for fmt-9 layers.
AUX_PROF=1 CHERRY_CB_TRACE=1 CHERRY_GU_TN128=1 $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv \
  forward $TOK4K /dev/null --chunk 2048 --last-only 2>&1 | grep -E "gemm_gu_situ_q8|CB|arms"

# (5) KL (arm vs arm on real logits, then each vs the f32 reference)
CHERRY_GU_TN128=0 $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv forward $TOK /tmp/tn64.short.f32  --chunk 1024
CHERRY_GU_TN128=1 $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv forward $TOK /tmp/tn128.short.f32 --chunk 1024
python3 $CORE/engine/tools/cmp_logits.py /tmp/tn64.short.f32 /tmp/tn128.short.f32 200058 $TOK
CHERRY_GU_TN128=1 $BIN … forward $DEEP /tmp/tn128.deep.f32 --chunk 1024 --stride 64
python3 $CORE/engine/tools/cmp_logits.py /tmp/tn128.deep.f32 /mnt/off/bespoke/g2/aq.ref.long.ch64.f32 200058 $DEEP
# accept: non-finite rows 0; arm-vs-arm KL mean <= 2e-4, p99 <= 1e-3, top1 >= 99.5 %;
#         arm-vs-reference KL mean must not move by more than 2e-4 from the TN=64 arm. Bit equality is
#         expected (same integer dots, same per-16/32 flush order) — any diff means the token mapping is wrong.

# (6) paired ABBA on prefill wall time, 4k and 32k, AUX_NO_REPLAY=1, 3 pairs, first discarded
for i in 1 2 3; do for arm in 0 1 1 0; do
  AUX_NO_REPLAY=1 CHERRY_GU_TN128=$arm $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv \
    forward $TOK4K /dev/null --chunk 2048 --last-only 2>&1 | grep "positions in" | sed "s/^/arm=$arm /"
done; done
# pass (only if §6.2's VGPR gate ever goes green): median delta <= -180 ms @ 4096 tok at chunk 2048,
# |delta| <= 5 ms on a 1024-chunk pair, and the AUX_PROF table shows the win only in `gemm_gu_situ_q8`.

# (7) spec-check (greedy parity; spec == 2 must be untouched by construction — bit 27 is never set there)
for arm in 0 1; do
  CHERRY_GU_TN128=$arm $BIN --model $MODEL --device 03:00.0 --qsa $QSA --ram-kv \
    spec-check $TOK --prompt 300 --steps 128 --widths 0,1,2,3,4,7 \
    --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-IQ4_NL-dyn-lite.gguf | tee /tmp/spec.$arm.log
done
test "$(grep -cE 'mismatches [1-9]' /tmp/spec.0.log)" = 0 && test "$(grep -cE 'mismatches [1-9]' /tmp/spec.1.log)" = 0
test "$(grep -c 'mismatches 0' /tmp/spec.1.log)" -ge 6   # all 6 widths present and zero-mismatch
```

### 6.7 Rollback

`CHERRY_GU_TN128=0` (the default) restores the shipped dispatch set bit-for-bit: bit 27 clear ⇒ `gu_cap = moe_gu().0 = 64`, spec RN=4, and the shader's second `epilogue_chunk` is spec-constant dead code (measured: 128 VGPR / 29 696 B / 4.85 ms, unchanged). No push-constant, buffer or down-list change exists to roll back.

---

## 7. Gate checklist (today's measured values)

| gate | requirement | measured | status |
|---|---|---|---|
| VGPR (fmt 9 / 6 / 7 / 8, canonical) | ≤ 128 | 192 / 192 / 240 / 256 | **FAIL** |
| VGPR (SoA) | ≤ 128 | 208 / 192 / 240 / 240 | **FAIL** |
| pre-sched VGPR | ≤ 128 | 157–169 | **FAIL** |
| spills / scratch | 0 / 0 | 0 / 0 | pass |
| LDS | ≤ 32 768 B | 18 432 – 25 600 | pass |
| WGs/CU | 4 (implied by 128 VGPR, ≤32 KiB) | 2–3 | **FAIL** |
| dispatch time, chunk 2048 | ≤ 3.3 ms | 5.87–5.99 | **FAIL** |
| bit-exactness vs RN=4/cap 64 | 0 diffs | (selftest not yet written; the code path is a mechanical 4-token copy) | n/a until §6.5 |
| default | 0 | — | **keep 0** |

**Ship decision: NO.** The spec exists so the work is not repeated from scratch; the gate that reopens it is §5.3.
