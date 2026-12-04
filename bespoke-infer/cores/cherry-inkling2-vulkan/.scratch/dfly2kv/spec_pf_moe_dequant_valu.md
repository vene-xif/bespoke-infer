# Spec: prefill MoE dequant VALU levers (cherry, gfx1030)

Read-only audit of `research_moe_l2_and_dequant.md`, `gemm_mmq_gu_q8.comp` (fmt 9 / 6-8 / 11) and
`gemm_mmq_v5.comp` (fmt 10 / 11). No repo file was changed.

## Baseline and hard gates

- 4,096 tok: MoE `gemm_gu_situ_q8` 652.13 ms + `gemm_down` 313.55 ms = 965.7 ms (KB record
  `2026-12-01_pf-iq2-iq4nl-mmq_attempt01.md`). Down K=2304, D=2304; gate_up K=2304, 2*ff=2304 rows.
- Down runs v5 `RM=8, RN=4, TK=32, RAW=0` (`engine.rs:3111`); fmt 9 gate_up runs v4+LUT
  `RAW=1, RN=4, BUF=2` (`engine.rs:3116`); fmt 6/7/8 gate_up runs v4 RAW=1; fmt 10/11 down v5.
- gfx1030 hard gates: 64 KiB LDS/CU ⇒ **≤32,768 B LDS/WG** for 2 WG/CU; wave32 256-thread tile ⇒
  **≤128 VGPR/thread**; **ScratchSize=0**. KB IQ2 gate is stricter: LDS ≤28,672 B.
- Measured shaderstats baseline (`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gemm-mmq-v5-isa-analysis.md:87-97`):
  IQ3 RAW=1 RN=4 = 128 VGPR / 28,672 B; NVFP4 RN=4 = 128 / 15,360 B; IQ4NL v5 gate ≤16,384 B.
  v5 `RM=8` is 160 VGPR only for the fmt-9 IQ3 tile (with WT/SM); fmt 10/11 must stay ≤128.
- ISA rear door: IQ3 RAW stage = 121 VALU of 535/thread/step (dot block 360). NVFP4 total 556 VALU
  (dot block 454). Anything saving <2 VALU/step is noise; LDS/global-load changes must buy latency,
  not instruction count. `RADV_DEBUG=shaderstats` estimates are not stall cycles.

## Verdict table

| # | Candidate (research item) | Verdict | Reason |
|---|---|---|---|
| 1 | IQ3 hoist 4 sign indices `si0..si3` outside `l2` loop | **NO-GO** | Each thread owns only `l=2h`, `2h+1` (`gu_q8.comp:312,373-378`; `v5.comp:366-371`). Four hoisted indices = 4 shifts+4 ANDs/thread vs current 2+2; +4 VALU/thread/step. |
| 1b | Same fields via `bitfieldExtract(aux, int(7u*l), 7)` | **GO, low priority** | `v_bfe_u32` replaces shift+AND pair: −2 VALU/thread/step (<0.5 % of 535). Verify final ISA; revert if ACO emits shift+AND. |
| 2 | IQ3 `d*float((aux>>28)+1)*0.5`; IQ2 `...+1)*0.25` | **NO-GO (wrong math)** | Shipped scale is `d*(a+0.5)*0.5` / `d*(a+0.5)*0.25`; `(a+1)` is 2× at a=0, not bit-exact (`dq.glsl:159,168`). Exact dyadic form `d*float(2u*a+1u)*0.25` / `*0.125` is instruction-neutral (FADD → int LEA) — no cycle win, skip. |
| 3 | Branchy `apply_sign_mask4` / pre-expanded signed WT | **NO-GO** | XOR+conditional+1 is already minimal; IQ3 grid bytes ∈[4,62], no zeros. Signed WT costs +16 KiB LDS → ~45 KiB, kills 2 WG/CU (ISA §7.4). |
| 4 | Stage IQ2 `T_IQ2*` grids into LDS | **XXS conditional GO; XS/S NO-GO** | LDS: XXS 23,108+3,072=26,180 B (passes 28,672 gate); XS 25,156+5,120=30,276 B; S 26,180+8,192=34,372 B (fails). 0 VALU change; global→SMEM latency only. |
| 5 | Drop `apply_sign_mask4_z` zero check | **NO-GO** | IQ2 grids contain byte 0 (4,096 zero bytes in `IQ2S_GRID` alone); sign mask + carry would corrupt neighbours. Keep. |
| 6 | IQ2_XXS duplicate `aux1` read | **GO** | `gu_q8.comp:330` reads `aux1` in the `l2` loop, `:340` reads it again for scale. Hoist once before the loop, reuse for `sg` and `wsc`. Saves one `rb32` (2 LDS reads + address math)/thread/step; bit-exact. |
| 7 | IQ2_S/XS hoist scale byte/nibble out of `l2` loop | **NO-GO (already done)** | `gu_q8.comp:343-346` reads `sc` once, outside the loop. |
| 8 | NVFP4 `ue4m3(b8(...))` → LUT | **GO** | Replace ~10 VALU + `exp2` + branch per scale with 1 SMEM read. Init LUT **on GPU with the same `ue4m3()`** (`dq.glsl:40-46`); host `powi` exp2 bits are not guaranteed equal to RADV `v_exp2_f32`. |
| 9 | Merge FP4_LO/HI into `uvec2 FP4_PAIR[256]` | **NO-GO** | `v5.comp:573` sets `FP4_HI[t]=FP4_LO[t]`: the tables are identical; a `uvec2` entry holds the same word twice. **Delete `FP4_HI` instead**: −1,024 B LDS, −256 init stores; `fp4_packed4` uses `FP4_LO[b0] | (FP4_LO[b1]<<16)`. Bit-exact. |
| 10 | `permute_fp4_x` simplification | **NO-GO** | Pure shuffles, already minimal (`v5.comp:105-110`). |
| 11 | IQ4NL `uint` pre-masked codebook | **GO (subsumed by 12)** | Init `uint(int(uintBitsToFloat(tab)))&255u` once; drop 4 `&255u`/k4. 0 LDS change, bit-exact. |
| 12 | IQ4NL one-byte LUT (256 entries) | **GO** | One table, not two: both nibbles of a byte use the same 16-entry codebook. See recipe. −~64 VALU/row-half/step (~15 % of hot-loop issue). |
| 12b | IQ4NL two 256-entry LO/HI tables | **NO-GO** | Redundant (same codebook); +2 KiB LDS for no read reduction. |
| 13 | Remove `sh=hh==0?0:4` variable shift | **NO-GO** | Byte LUT still needs shift `8*k4+sh`; one VALU either way. |
| 14 | GU `TK=32→64` + double buffer | **NO-GO** | Declared LDS 29,696 → **41,984 B** (Wi +8,192, Xi +4,096). `BUF=1` returns to 29,696 B but removes stage/dot overlap, so the barrier saving is spent. Raw commit boundary at `k0&255==224` also needs a rewrite. |
| 15 | Down v5 `TK=32→64` | **CONDITIONAL GO** | RAW=0: no raw-record rewrite; `NK=2` loops already exist (`v5.comp:28,385-386,520-525`). K=2304 divisible by 64. Barriers 72→36/WG; **0 VALU instruction saving** (barrier/loop lever, not dequant). LDS table below. |
| 16 | MoE worklist swizzle | **NO-GO** | Already expert-major and x-fastest; baseline non-persist dispatch is the L2-friendly order (research §1). |

## Implementation recipes (GO items only)

### A. IQ4NL byte LUT — `gemm_mmq_v5.comp` (fmt 10, down)

Replace `shared int IQ4NL[16]` (`:47`) with `shared uint IQ4NL_B[256]` (declared size 1 when
`FMT != FMT_IQ4_NL`). Init in `main()` before the first `barrier()` (`:575-576`), using all 256 lanes:

```glsl
if (FMT == FMT_IQ4_NL && t < 256u) {
    uint lo = U32(p.tabs).v[T_IQ4NL + (t & 15u)];
    uint hi = U32(p.tabs).v[T_IQ4NL + (t >> 4u)];
    IQ4NL_B[t] = (uint(int(uintBitsToFloat(lo))) & 255u)
               | ((uint(int(uintBitsToFloat(hi))) & 255u) << 8u);
}
```

Decode (`:294-308`) becomes, per `k4`, one shift + one AND + one SMEM read:

```glsl
uint sh = hh == 0u ? 0u : 4u;
wp[k4] = int(IQ4NL_B[(b32h(q + 4u * k4) >> (sh + 8u * k4)) & 255u]);
```

Bit-exact: `KVALUES_IQ4NL` are i8 (`gguf_tables.rs:260-263`, stored as f32 bits by `tables.rs:23`);
the init performs the identical float→int truncate → byte mask → pack as today, so every packed
`wp[k4]` word is identical. LDS +960 B. VALU per k4: 18 → 2; 4 k4 × 2 row-halves = ~128 VALU
saved per 32-block/row pair.

### B. NVFP4 ue4m3 LUT + FP4_HI deletion — `gemm_mmq_v5.comp:39-45,275,570-574`

```glsl
shared float UE4M3[FMT == FMT_NVFP4 ? 256u : 1u];
if (FMT == FMT_NVFP4 && t < 256u) UE4M3[t] = ue4m3(t);   // GPU init = bit-identical exp2 path
...
Ws[b][2u*blk32+h][r] = UE4M3[b8(blk + s)];              // was ue4m3(b8(...))
```

Use 256 entries, not 128: `ue4m3()` wraps `e=(x>>3)&15` for bytes ≥128, and `x==0x7F` returns 0.
Delete `FP4_HI` (declaration, init, second argument of `fp4_packed4`), since `FP4_HI[t]==FP4_LO[t]`.
Net LDS fmt11 TK32: 16,896 −1,024 +1,024 = **16,896 B** (unchanged). ~10 VALU + one `exp2`
removed per scale call (one call/thread/TK32 step); LUT init costs 256 `exp2`/WG once.

Same ue4m3 LUT is legal in `gemm_mmq_gu_q8.comp` fmt11 (`FP4_LUT` init at `:520-524`, use at `:295`);
LDS 14,920 → 15,944 B, safe. Not on the 652 ms critical path (fmt 9 / 6-8 dominate GU).

### C. IQ2_XXS `aux1` hoist — `gemm_mmq_gu_q8.comp:302-347`

Under `FMT == FMT_IQ2_XXS`, read `aux1 = iq2_rd32(blk, r, base + 8u*ib + 4u)` once before the
`l2` loop; use it for `sg = U32(p.tabs).v[T_KSIGNS + ((aux1>>(7u*l))&127u)]` and for
`wsc = d * (0.5 + float(aux1 >> 28u)) * 0.25`. Delete the second read at `:340`. Bit-exact.

### D. IQ2_XXS grid LUT (optional, A/B first) — `gemm_mmq_gu_q8.comp:320-334,516-519`

`shared uint T2XXS[512], KS[256]`, filled from `T_IQ2XXS` / `T_KSIGNS` in WG init; replace the four
`U32(p.tabs).v[...]` reads in the `l2` loop. LDS 23,108 → **26,180 B** (under the 28,672 B gate).
Do not apply to fmt 7/8 (30,276 / 34,372 B). Bit-exact by construction; 0 VALU delta, so adopt only
if a paired A/B shows a latency win from removing global loads.

### E. Down TK=64 (separate lever, gate last) — `gemm_mmq_v5.comp` + `engine.rs:3111`

Enable `tk=64` only for fmt 10/11 down with `t.k() % 64 == 0` (2304 qualifies); update the selftest
spec at `selftest.rs:8653` for the A/B. No RAW commit/prefetch changes (RAW=0). Declared LDS:

| Tile | Baseline | After A+B |
|---|---:|---:|
| fmt 10 TK32 | 13,888 B | 14,848 B |
| fmt 10 TK64 | 27,712 B | 28,672 B |
| fmt 11 TK32 | 16,896 B | 16,896 B |
| fmt 11 TK64 | 31,744 B | 31,744 B |

All ≤32,768 B; keep `BUF=2`, `g_acc[8][4]` unchanged. If rounded shaderstats LDS exceeds 32,768 B
(fmt 11 TK64 is the tight case), revert TK64 for fmt 11, not the LUTs. No math-order change:
`dots()` still flushes q=0 then q=1.

## Verification gates (all required before any default flip)

1. Static: `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val --target-env vulkan1.3
   --scalar-block-layout` on each specialized variant (fmt 6/7/8 RAW1, fmt 9 v4, fmt 10/11 v5
   TK32/TK64); `cargo build --release` and `cargo test --release -p bespoke-cherry-inkling2`.
2. `DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders,shaderstats
   $BIN selftest --filter gemm_mmq|iq2_iq4nl_dot4|gu_fuse_q8`: VGPR ≤128, ScratchSize=0,
   LDS ≤28,672 B (IQ2 v4) / ≤32,768 B (v5), 2 WG/CU, 8 subgroups/SIMD wave32. Final ISA must show
   `v_bfe_u32` if 1b is kept, no `exp2` in the fmt-11 hot loop, and no new scratch arrays.
3. Bit-exactness: 0 bit-diffs vs the pre-change binary for `iq2_iq4nl_dot4` (14/14) and
   `gu_fuse_q8` (16/16); `selftest --filter gemm_mmq` 80/80; candidate-vs-baseline relL2 must be 0
   (the 1e-4 allowance is for end-to-end FP32 oracle drift, not a dequant-table change). Also
   canonical-vs-SoA and wave32-vs-wave64 0 diffs.
4. `spec-check` widths 0,1,3,7 and paired 4,096-token KL/top-1/NLL; replay bits 17/18 unchanged.
5. `AUX_PROF=1` per-kernel A/B (ABBA, fresh processes, same binary, toggles off in the control):
   down must beat 313.55 ms and GU 652.13 ms with ≥2 % outside noise. Record each lever separately;
   TK=64 is a barrier lever, not a VALU lever. Log to `kernel-kb/` per ground rule 0.

## Expected impact (inference, not measured)

- IQ4NL byte LUT removes ~128 of ~430 VALU/thread/step: plausible 3-6 % of the 313.55 ms down.
- ue4m3 LUT + FP4_HI deletion: ~2 % of fmt-11 down; exactly 0 benefit for fmt 10.
- IQ3 sign/scale micro-opts: <1 % of 652.13 ms; IQ2 `aux1` hoist and LUT staging are sub-ms unless
  global-load stalls dominate. GU dequant is not where the 652 ms lives (dot flush + RAW loader are).
- The research's 20-35 ms GU / 10-15 ms down estimate is not supported by the ISA counts; budget
  10-20 ms total unless TK=64 A/B shows a separate barrier win.
