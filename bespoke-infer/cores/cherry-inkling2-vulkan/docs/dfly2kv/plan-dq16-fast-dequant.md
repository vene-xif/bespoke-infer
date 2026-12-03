# Ready-to-execute blueprint: pre-unpacked WT table for IQ3_XXS prefill dequant (`gemm2` F16 path)

Stacks on the shipped L-023 prescaled `v_pk_fmac_f16` MoE tile (`plan-gemm2-prescaled-vpkfma.md`, `Xabs`/`Xt16` in
`gemm2.comp`). Target: cut the IQ3_XXS tile-fill (dequant) ALU ~40 % without growing LDS past 32 KiB, keeping the
FP16 gate_up build at >= 2 WG/CU. Read-only recon done 2026-11-28; all file:line anchors below are from HEAD then.

## 0. Scope / ownership

- Files: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp`, `.../shaders/dq16.glsl`,
  `.../src/engine.rs` (one pipe arg + one env fn). Kernel-kb record + `engine/LOG.md` entry at execution (ground rule 0).
- NOT touched: `mmv7.comp` (decode; includes `dq16.glsl` but never defines the new macro -> byte-identical),
  `aux-inkling2-vulkan` (its own shader copies), every dense/attn/vision path (`F16_MOE` false -> everything const-false).
- Gate rule: lands only behind a new spec constant + env, KL-gated (G1-G4 below). `CHERRY_GEMM2_F16` default stays off
  until L-023's own verdict; this blueprint improves that arm, it does not flip defaults.

## 1. Baseline cost (measured from source, FMT=9 `dq16r`, RAW=1, per 16-weight half-group `dq16r()` gemm2.comp:51-76)

- LDS reads: `rb32` aux 2 + `rb16` qq 2 + `WT[qq&255]/WT[qq>>8]` 4 + `WT[DQ16_KS+..]` 2 = **10 dwords**
  (aux re-read for h=0 and h=1 -> 2 wasted; hoistable).
- VALU (SDWA assumed): aux/`d`/`db` prologue ~9, ksign/qq byte extract ~6, then `dq_grid8` (dq16.glsl:30-37) x2 =
  16 x (byte-extract 1, `float(b)` cvt 1, `db*` mul 1, sign-bit extract 1, select 1) = **80**, plus 16x f32->f16
  pack for `Wt16` ~4-8 (`pkrtz`).
- Total **~95-103 VALU + 10 LDS** per half-group. The 16 cvt + 16 extract + 16 sel + pack is the fat to cut.

Why a table helps: `WT[gi]` (gi = raw qs byte, 256 entries from `T_IQ3XXS`=3584, `tables.rs:19`, each u32 = 4
magnitude bytes of `iq3xxs_grid`) forces per-weight byte-extract + int->float. Values are small integers (exact in
f16); the only per-weight data is magnitude (byte of `WT[gi]`) and one sign bit from the 128-entry ksign pattern
(`WT[DQ16_KS + (aux >> 7l) & 127]`).

## 2. Design: `WTf` (pre-unpacked f16vec2 pairs) + 4-entry sign-mask LUT, f16-domain `db`

New shared arrays in `gemm2.comp` (declare before `#include "dq16.glsl"` at :41, mirroring `WT` at :40):

```glsl
layout(constant_id = 12) const uint WTF = 0u;                      // L-024: IQ3_XXS pre-unpacked f16 dequant table
const bool WTf_ON = F16_MOE && WTF == 1u && FMT == 9u;
shared uint WTf[WTf_ON ? 512u : 1u];   // [2*gi + ph] = f16vec2(m_{2ph}, m_{2ph+1}) of iq3xxs_grid[gi]
shared uint WSm[4u];                   // {0x00000000, 0x00008000, 0x80000000, 0x80008000}
```

Build in `dq16_tables` (dq16.glsl:18-27), guarded `#ifdef DQ16_WTF` (gemm2 `#define`s it before the include;
`mmv7.comp` never does) and runtime-const-gated `if (WTf_ON)`: `barrier();` then
`WSm = {0,0x8000,0x80000000,0x80008000}`; for i = t..512 step 256: `u = WT[i>>1]`, `ph = i&1`,
`WTf[i] = packHalf2x16(vec2(float((u >> (8*(2*ph))) & 255u), float((u >> (8*(2*ph+1u))) & 255u)))`.
One extra barrier at **WG launch only** (the K-loop gains none); visible at the loop's first `barrier()` (:187)
exactly like the existing `WT` copy comment says.

Fast decode `dq16r16(r, ib, h, out f16vec2 w2[8])` in `gemm2.comp` next to `dq16r`: prologue as today (rb32 aux,
unpack d, db; plus `f16vec2 db16 = f16vec2(float16_t(db))`; hoist aux across h with the existing
`((k0 & 255u) >> 4) + hh` caller split if trivial, else leave). For each l2 in 0..2, byte `q0 = qq & 255u`,
`q1 = qq >> 8`, sign word `s = WT[DQ16_KS + ((aux >> (7u * l)) & 127u)]`:

```
pair p (0..3 of 8): gi = (p < 2 ? q0 : q1); ph = p & 1u; sp = (s >> (2u * p)) & 3u;
u  = WTf[2u * gi + ph];                       // 1 LDS, magnitudes pre-unpacked, exact in f16
w2[p] = f16vec2(u ^ WSm[sp]) * db16;          // 1 LDS (4-value LUT, wave-broadcast), 1 xor, 1 v_pk_mul_f16
```

Stores become `Wt16[16u*hh + 2u*p + 0u/1u][r>>2u][r&3u] = w2[p].x/.y`. Non-RAW path: `dq16_16()` in
`dq16.glsl` does the same from `dq_u16/dq_u32` globals (covers `AUX_NO_RAW=1`).
Tuning fallback (no LUT LDS): `WSm[sp]` -> `(uint(sp) << 15) | (uint(sp & 2u) << 30)` arithmetic (+4 VALU/pair,
-8 LDS); pick at G4.

Fill-loop split (gemm2.comp :200-213 RAW branch, mirror at :216-226 for the non-RAW branch):

```glsl
if (WTf_ON) { f16vec2 w2[8];
    if (KO == 1u) { /* zeros */ } else if (m0 + r < p.M) dq16r16(r, u16 >> 1, u16 & 1u, w2); else { /* zeros */ }
    for p { Wt16 store x2; }
} else { /* existing float w[16] path verbatim */ }
```

## 3. Mandatory companion: drop the dead f32 tiles in `F16_MOE` (occupancy + store traffic)

`WTf_ON` with L-023 sizes = 33536 + 2064 = 35600 B > 32 KiB. The `F16_MOE` FMA loop (gemm2.comp:279-311) reads
**only** `Wt16/Xt16`; the `Wt`/`Xt` stores (:211, :224, :237, :253-256) are dead stores. Gate them and shrink the
arrays exactly like the `Wt16` precedent (:32-34):

```glsl
shared vec4 Wt[F16_MOE ? 1u : TK][F16_MOE ? 1u : TM / 4u];
shared vec4 Xt[F16_MOE ? 1u : TK][F16_MOE ? 1u : TN / 4u];
```

and wrap every `Wt[...]/Xt[...]` store in `if (!F16_MOE)` (KO==1/zero branches keep their `Wt16` mirror writes).
Also removes 32 dead f32 LDS stores/thread/step. `!F16_MOE` builds keep the byte-identical footprint (const-false).

## 4. Exact LDS budget (256 threads; FMT=9, RAW=1, TK=16; RWW = 25 for SBB=98)

Engine configs (`engine.rs:101-106,1367`): gate_up GU = TX16/RM8/RN4 -> TM=128,TN=64; down DN = TX32/RM8/RN8 -> TM=256,TN=64.

| array | bytes GU | bytes DN |
|---|---:|---:|
| WT 384 u32 | 1536 | 1536 |
| **WTf 512 u32** | **2048** | **2048** |
| **WSm** | **16** | **16** |
| Wt16 / Xt16 | 4096 / 2048 | 8192 / 2048 |
| Xabs | 256 | 256 |
| RW + RMIS | 12800 + 512 | 25600 + 1024 |
| Wt[1][1] + Xt[1][1] + Wt16/Xt16/Xabs[1] tails | 48 | 48 |
| **total** | **23344 B (22.8 KiB)** | **40752 B (39.8 KiB)** |

- GU (the pipeline where 2 WG/CU is live): **23344 <= 32768 -> 2 WG/CU on gfx1030 (64 KiB LDS/CU)** with 9 KiB slack;
  today's FP16 GU is 33536 B = already 1 WG -> this plan **wins back the occupancy step**.
- DN: 40752 B -> 1 WG/CU, **no regression** (today 59136 B is already 1 WG; RW=25600 dominates). Reaching 2 WG on DN
  needs the `AUX_DN=64,16,16` tile (TM=128 -> ~23 KiB) - an L-023 knob, out of scope, log as follow-up.
- FP32 default (F16_MOE false): GU 27164 B / DN 48660 B - **unchanged**, `cmp` bit-identity gate applies.
- Verify: `RADV_DEBUG=shaders` dump prints `shared` bytes per variant; expect GU ~= 23344.

## 5. ALU delta (VALU with SDWA, per 16-weight half-group, WTf path)

| stage | now | WTf |
|---|---:|---:|
| aux/d/db prologue (+1 f16 cvt) | 9 | 10 |
| ksign/qq extract | 6 | 6 |
| per weight: extract+cvt+mul+sel | 80 | - |
| per pair: idx 2 + sp 1 + xor 1 + `v_pk_mul_f16` 1 | - | 40 |
| f32->f16 pack (pkrtz x4-8) | 6 | 0 |
| **VALU** | **~95-101** | **~56** -> **-41 %** | 
| LDS dwords | 10 | 8 WTf + 8 WSm (<=4-broadcast) + 3 = 19 (arith-mask knob: 11) |

Wt16 store count unchanged (16 scalar f16); register pressure -8 (`f16vec2 w2[8]` vs `float w[16]`). LDS BW rises
~+9 dwords/16 weights - the one risk; G4 A/Bs WSm-LUT vs arithmetic-mask, and the LDS trade is paid back by GU's 2x
occupancy + the removed 32 dead f32 stores/step.

## 6. Numerics

- Magnitudes: integer bytes, exact in f16. `db16 = float16_t(db)`: +<=1 ulp (<=4.9e-4 rel) on every expert weight vs
  today's single-rounding `f16(f32(db*m))`; worst-case Wt16 rel error ~1.0e-3, inside the f16 accumulator band
  L-023 already owns. `|db| < 512` keeps `db16 * m <= 65504` for every byte <=127 - true for GGUF block scales
  (same argument as L-023's `|Wt| < 64` check; keep their debug max-|Wt16| assertion).
- Fallback if the G3 KL band fails: **float-table variant** `WTF32[1024] u32` (f32 magnitudes, 4 KiB): shl+xor+f32-mul
  per weight -> dequant **bit-identical** to today (only then pack to f16), ~70-75 VALU (-27 %). Ship f16vec2
  primary, float fallback only on KL failure - both live under the same `WTF` constant (pick at compile-time by a
  second source-level `#define`; keep only the winner by the time of the LOG entry).
- IQ2_XXS/IQ2_XS/IQ2_S/NVFP4/IQ4_NL branches: untouched (their grids are 8-byte entries; sign-in-LUT pairing is
  only clean for IQ3_XXS's 4-magnitude byte).

## 7. Engine wiring (execution phase)

- `engine.rs`: `fn gemm2_wtf() -> u32 { (gemm2_f16() == 1 && std::env::var("CHERRY_GEMM2_WTF").is_ok_and(|v| v == "1")) as u32 }`;
  `gemm_moe()` pipe array (:1367) appends `gemm2_wtf()`; dense `gemm()` (:1242) appends literal `0` (constant_id 12).
- `gpu.rs`: no change needed (`WTF` implies `F16`, and `CHERRY_GEMM2_F16` is already in the shaderFloat16 gate list :202).

## 8. Exact gates (zero-GPU design says: run all on cherry, card idle-checked first)

1. **G1 ISA**: `RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 CHERRY_GEMM2_WTF=1 forward ref/short.tokens /dev/null --last-only`:
   `v_pk_fmac_f16` count unchanged vs L-020a5b baseline (>= 448 in the MoE gemm2 NIR block), `v_pk_mul_f16` grows,
   `v_cvt_f32_f16` count in the fill block drops ~16/16w, **0 scratch/spill ops**, `shared` <= 23.4 KiB on the GU
   variant (and DN dump ~39.8 KiB). Dead-end compliance (`deadends.md:52`): this uses only the L-020a5b-proven
   `fma(f16vec2)`/`pkrtz`-free emit patterns; it is NOT a GLSL-f16-vector->f32-dot retry.
2. **G2 contract**: `selftest` + `tools/k2_gate.sh`-style spec-check with **both toggles off**: binary bit-identical
   to pre-change for the dense build (`cmp`), selftest 0 FAIL, vision 6/6 (same bar as L-020a5b).
3. **G3 KL**: paired dumps, `CHERRY_GEMM2_F16=1` arm vs `F16=1+WTF=1` arm (stacking gate), `short` ch64 +
   `deep32768` ch512 s8: `nonfinite == 0`, `kl_mean <= 0.02`, top1 >= 0.985 (the L-020b/L-022 corpus standard).
   NaN-from-pos-0 = instant REJECT (L-020a5b signature).
4. **G4 speed**: `forward --chunk 512 --last-only`, `AUX_NO_REPLAY=1`, warm-up discarded, 2 pairs:
   `deep32768` + `deep131072`, arms F16=1 / F16=1+WTF=1: require **>= 3 %** additional deep32768 win over the
   L-023 baseline and no 131k regression; A/B WSm-LUT vs arithmetic-mask via a temporary local edit; `journalctl -b -k`
   0 amdgpu resets (L-022 TDR rule).
5. Record `kernel-kb/records/2026-11-2X_gemm2-iq3wt-preunpack_f16vec2-table_attemptNN.md` + `index.md` line +
   `engine/LOG.md` stage entry (ground rule 0); delete the `WTF` constant path only if REJECTED.

## 9. Risks

- LDS-BW regression eats the VALU win -> G4 knob (arith mask) + GU occupancy doubling usually wins net; if not, the
  float-table fallback keeps -27 % with bit-identity.
- ACO lowering surprise on `(u ^ WSm[sp]) * db16` f16vec2 ops (deadends.md:52 precedent): G1 first, before any timing.
- aux hoisting across `h` changes LDS order (none needed - keep verbatim; it is only an optional -1 LDS).

## 5-line summary
Replace IQ3_XXS `dq_grid8`'s per-weight byte-extract + int->float + select with a 512-entry `WTf` table of
pre-unpacked f16vec2 magnitude pairs (indexed by `2*gridByte + pairHalf`) plus a 4-entry sign-xor LUT, so each weight
pair costs 1 xor + 1 `v_pk_mul_f16` by `float16_t(db)` -> ~95-101 down to ~56 VALU per 16 weights (**-41 %**), with
`dq16r16/dq16_16` helpers and a `dq16_tables` build pass (one WG-launch-only extra barrier). Mandatory companion:
shrink + guard the now-dead f32 `Wt`/`Xt` tiles in `F16_MOE` builds. Exact LDS: GU 23344 B (**<= 32 KiB, back to
2 WG/CU**, vs 33536 today), DN 40752 B (still 1 WG, unchanged - RW dominates); FP32 dense/default footprints and
binaries untouched (`constant_id 12 WTF` + `CHERRY_GEMM2_WTF`, stacked on `CHERRY_GEMM2_F16`). Numerics add one f16
rounding (db) inside L-023's band, KL-gated, with a bit-identical f32-table fallback at -27 % if G3 fails. Gates G1-G4
(ISA + spill, bit-identity, paired KL, >= 3 % deep32768) per L-020a5b/L-022 practice, plus the mandatory kernel-kb
record.
