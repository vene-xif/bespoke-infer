# L-023b — unified prefill leap: exact, barrier-verified, LDS-verified implementation spec

Status: **READY FOR HANDOFF to omp-beam-worker**. Handoff precondition: wait until L-024b finishes; re-read the four
source files below at execution time (line anchors shift), then apply in the order §2A → §2G. This document is the
only file written in the read-only prep session; no GPU, no Cargo, no Git, no repo edits were performed.

Prep sources cross-checked: `plan-gemm2-prescaled-vpkfma.md`, `note-l023-f16-postmortem.md`, `plan-dq16-fast-dequant.md`,
`audit-gpuvm-fault-safety.md`; live files `engine/shaders/gemm2.comp` (314 lines), `engine/shaders/dq16.glsl` (97),
`engine/src/dspark.rs` (633), `engine/src/engine.rs` (4073), plus `moe_route.comp`, `dspark_attn.comp`,
`dspark_merge.comp`, `gpu.rs`, `tables.rs`, `kernel-kb/{README,index,deadends}` and gfx1030 hardware notes.

---

## 0. Cross-check of current HEAD (facts the worker must not re-derive)

| Check | Current state |
| --- | --- |
| `gemm2.comp:23-24` | `FP16` = constant_id 10 (default 0), `SWIZZLE` = constant_id 11 (default 1). |
| `gemm2.comp:28-34` | `Wt[TK][TM/4]`, `Xt[TK][TN/4]` are **full-size unconditionally**; `Wt16/Xt16` are `[F16_MOE ? TK : 1][F16_MOE ? TM/TN/4 : 1]`, `F16_MOE = FP16 && MOE`. |
| `gemm2.comp` | **No `Xabs`, no prescale, no `WTf`; no extra barrier.** The postmortem's revert is confirmed: L-023's prescale is not in the tree. |
| `gemm2.comp:124` | Swizzle is applied only when `SWIZZLE > 1u && MOE == 0u`; `engine.rs:63` forces `SWIZZLE=1` for MoE. This guard stays. |
| `gemm2.comp:179,188,251` | Current K-loop barriers: B0 (loop top), Braw (RAW chunk commit, conditional), B3 (after X store, before math). The L-023 bug was writing `Xt16` **after** B3; the postmortem fix is one new barrier **before** B3. |
| `engine.rs:58-59,1248,1373` | `gemm2_f16()` defaults OFF; dense pipe passes `gemm2_f16()` at id 10, MoE pipe passes it too; spec arrays have 12 entries (ids 0..11). id 12 is free. |
| `dspark.rs:109,284,300` | `ACHUNK=512`; `part = f32(scratch, g, 512*8*24*130)`; `dctx = min(budget-derived, ACHUNK*256) = 131072` stock (LOG:846-847, 944-947). |
| `engine.rs:3735,3748,3756` | Host guard is `pos0 < d.dctx`; `nch_full = (pos0+8+255)/256`; `dtick[8] = nch_full` is the indirect dispatch x for `dspark_attn` (`dspark.rs:531`). |
| `dspark_attn.comp:30-36,117-126` | `c = gl_WorkGroupID.x`; at `pos0=131071`, `c=512` is live (`k0=131072 < k1=131079`) and writes chunk 512 of `part`. |
| `dspark_merge.comp:14-18` | Reads `nch = spec[5] = nch_full`, so it also reads chunk 512. |
| `layer.rs` | **Does not exist** in this core (nor anywhere in `bespoke-infer`). Equivalent BDA/dispatch code is `engine.rs` + `dspark.rs` + `gpu.rs`; audit §C covers it. Do not invent a `layer.rs` edit. |

Two scope decisions, stated explicitly to avoid silent narrowing:

1. **"across dense & MoE gemm2.comp" means one shader file, two pipelines.** The prescaled packed-f16 math is
   `F16_MOE`-gated (MoE only), exactly as in both source blueprints. Dense and vision stay on the FP32 FMA loop and
   must be bit-identical with toggles off. Extending packed f16 to dense would require new range work: dense/vision
   includes unnormalized intermediates (plan-stage20a5b §3) and non-expert weight formats whose magnitudes exceed the
   `|Wt| < 32` f16-product band. That is a separate stage, not L-023b.
2. **"FP16=1 dead-tile guard" applies to `F16_MOE` builds only.** Dense FP16=1 still reads `Wt`/`Xt` in the FP32 loop;
   shrinking those arrays under bare `FP16` would be an LDS OOB. The shrink condition is `F16_MOE` (FP16 && MOE).

---

## 1. The one-line GPUVM fix (do this first, independent of shader work)

**Exact change — `engine/src/dspark.rs:284`:**

```rust
let part = f32(scratch, g, 513 * 8 * 24 * 130)?;   // was 512; ACHUNK=512 chunks + the pos0+8 tail chunk
```

Nothing else changes for this fix: `engine.rs:3735` (`pos0 < d.dctx`) stays, `dctx` stays `<= 131072`, the shader
stays unchanged. Proof:

- `pos0 = 131071` ⇒ `nch_full = ceil((131071+8)/256) = 513` (131071+8+255 = 131334; `256*513 = 131328`).
- `part` becomes `513*8*24*130 = 12,804,480` floats = **51,217,920 B** (was 12,771,840 floats / 51,087,360 B;
  +130,560 B). The last legal float index is `12,804,479 = ((512*8+7)*24+23)*130 + 129`, exactly the address the
  live `c=512` workgroup and `dspark_merge`'s `c<513` loop touch. No other allocation is sized from 512.
- `part` is device-only scratch, `ALIGN=256`, and 51,217,920 is divisible by 256; `Arena::new_chunk` allocates that
  exact rounded size (`gpu.rs:456-493`), so no relying on driver slack. VRAM budget at `dspark.rs:295-300` is computed
  *after* this allocation, so `dctx` self-adjusts by an insignificant amount.
- `c=512` key reads are `br = key-pos0 ∈ 1..7` from the in-block f32 `kblk/vblk` (`dspark_attn.comp:64-66,109-110`),
  not a KV-plane access, so no second bound is needed. SWA uses `nch_swa <= 5`.

Rejected alternatives, with reason: shrinking `dctx` by 8 (`dspark.rs:300`) silently shortens the live drafter window;
tightening `engine.rs:3735` to `pos0+8 <= d.dctx` turns a legal boundary position into an `Err` in serve's
`pos0+w+2 <= draft_ctx()` path (`serve.rs:398`) instead of drafting safely. Sizing the buffer is the only fix with
zero behavior change.

---

## 2. Exact implementation edits

### 2A. `gemm2.comp` declarations (replace lines 23-39 region; keep all other constant ids)

```glsl
layout(constant_id = 10) const uint FP16 = 0u;
layout(constant_id = 11) const uint SWIZZLE = 1u;
layout(constant_id = 12) const uint WTF = 0u;     // L-023b: IQ3_XXS pre-unpacked f16 dequant table
const uint TY = 256u / TX;
const uint TM = RM * TX;
const uint TN = RN * TY;
const bool F16_MOE = FP16 != 0u && MOE != 0u;
const bool WTF_ON = F16_MOE && WTF == 1u && FMT == 9u;
shared vec4 Wt[F16_MOE ? 1u : TK][F16_MOE ? 1u : TM / 4u];     // dead in F16_MOE
shared vec4 Xt[F16_MOE ? 1u : TK][F16_MOE ? 1u : TN / 4u];     // dead in F16_MOE
shared f16vec4 Wt16[F16_MOE ? TK : 1u][F16_MOE ? TM / 4u : 1u];
shared f16vec4 Xt16[F16_MOE ? TK : 1u][F16_MOE ? TN / 4u : 1u];
shared uint Xabs[F16_MOE ? TN : 1u];              // per-token max-abs of the current K tile
shared uint WTf[WTF_ON ? 512u : 1u];              // [2*gi+ph] = packed f16 magnitudes of iq3xxs_grid[gi] bytes 2ph,2ph+1
shared uint WSm[WTF_ON ? 4u : 1u];                // {0, 0x00008000, 0x80000000, 0x80008000}
const uint DQ16_GRID_ = ...;                      // unchanged
shared uint WT[DQ16_GRID_ + 128u];
#define DQ16_WTF 1                                // must precede the include; mmv7.comp never defines it
#include "dq16.glsl"
```

All new arrays are spec-constant-gated; `FP16=0` builds keep the same declarations with one-element tails and remain
byte-identical (gate G1).

### 2B. `dq16.glsl` — `DQ16_WTF` additions (invisible to `mmv7.comp`)

Inside the `#ifndef DQ16_GLSL` body, guarded by `#ifdef DQ16_WTF`:

1. In `dq16_tables()`, after the existing copy loops:

```glsl
if (WTf_ON && FMT == 9u) {
    // read tabs directly: no dependency on WT, hence NO extra WG-launch barrier
    for (uint i = t; i < 512u; i += nt) {
        uint u = U32(tabs).v[T_IQ3XXS + (i >> 1u)];
        uint ph = i & 1u;
        WTf[i] = packHalf2x16(vec2(float((u >> (8u * (2u * ph))) & 255u),
                                   float((u >> (8u * (2u * ph + 1u))) & 255u)));
    }
    if (t < 4u) WSm[t] = t == 0u ? 0u : t == 1u ? 0x00008000u
                        : t == 2u ? 0x80000000u : 0x80008000u;
}
```

2. Add the shared fast decode (one `WTf` LDS read + one 4-entry sign-LUT read per 2 weights):

```glsl
void dq_grid8_f16(uint lo, uint hi, uint s, f16vec2 db16, uint o, inout f16vec2 w2[8]) {
    for (uint p = 0u; p < 4u; ++p) {
        uint q = p < 2u ? lo : hi;                  // lo/hi are WT[FMT9 grid index] words (4 magnitude bytes each)
        uint gi = (q >> (8u * (p & 1u))) & 255u;
        uint u = WTf[2u * gi + (p & 1u)] ^ WSm[(s >> (2u * p)) & 3u];
        w2[o + p] = f16vec2(unpackHalf2x16(u)) * db16;   // -> v_pk_mul_f16
    }
}
void dq16_16(uint64_t row, uint g, uint h, out f16vec2 w2[8]) {  // non-RAW (AUX_NO_RAW=1) path, FMT=9 only
    uint ib = g & 7u;
    uint64_t blk = row + uint64_t(g >> 3u) * 98u;
    uint aux = dq_u32(blk + 66u + 4u * ib);
    f16vec2 db16 = f16vec2(float16_t(dq_h16(blk) * (0.5 + float(aux >> 28)) * 0.5));
    for (uint l2 = 0u; l2 < 2u; ++l2) {
        uint l = 2u * h + l2;
        uint qq = dq_u16(blk + 2u + 8u * ib + 2u * l);
        dq_grid8_f16(WT[qq & 255u], WT[qq >> 8u],
                     WT[DQ16_KS + ((aux >> (7u * l)) & 127u)], db16, 8u * l2, w2);
    }
}
```

Arithmetic-mask tuning knob (G4 only, keep only winner): replace `WSm[...]` with
`(uint((s >> (2u*p)) & 1u) << 15u) | (uint(((s >> (2u*p)) & 2u)) << 30u)`; -8 B LDS, +4 VALU/pair.

### 2C. `gemm2.comp` — prescale + the single added barrier

At `main()` K-loop top (before the existing `barrier()` at line 179):

```glsl
    for (uint k0 = kb; k0 < kb + kspan; k0 += TK) {
        if (F16_MOE) for (uint i = t; i < TN; i += 256u) Xabs[i] = 0u;
        barrier();                                  // B0: publishes Xabs reset + WT/WTf/WSm from WG launch
```

Declare `vec4 xcur[XS];` beside `xpre[XS]` (line 171). Immediately after the weight-decode block (after lines
202-229) and **before** the existing X store/prefetch loop (lines 231-250):

```glsl
        if (F16_MOE) {                                // pass 1: per-token maxima, no Xt16 writes yet
            for (uint s = 0u; s < XS; ++s) {
                uint idx = t + 256u * s;
                if (idx >= XV) break;
                vec4 v = xpre[s];                     // current tile; xpre is not overwritten until pass 3
                xcur[s] = vec4(isfinite(v.x) ? v.x : 0.0, isfinite(v.y) ? v.y : 0.0,
                               isfinite(v.z) ? v.z : 0.0, isfinite(v.w) ? v.w : 0.0);
                uint tok = idx % TN;
                atomicMax(Xabs[tok], floatBitsToUint(abs(xcur[s].x)));
                atomicMax(Xabs[tok], floatBitsToUint(abs(xcur[s].y)));
                atomicMax(Xabs[tok], floatBitsToUint(abs(xcur[s].z)));
                atomicMax(Xabs[tok], floatBitsToUint(abs(xcur[s].w)));
            }
            barrier();                                // Bnew: THE ONE NEW BARRIER — all maxima visible to all lanes
        }
```

Then, inside the existing X loop, guard the old `Xt[...]` stores with `if (!F16_MOE)` (they are dead in F16_MOE),
add the scaled `Xt16` writes from `xcur[s]` **before B3**, and keep the existing `xpre[s]` prefetch verbatim:

```glsl
            if (F16_MOE) {
                float xm = uintBitsToFloat(Xabs[tok]);
                float xs = (xm > 1e-6f && isfinite(xm)) ? xm / 64.0f : 1.0f;
                Xt16[4u*kq    ][tok>>2][tok&3] = float16_t(clamp(xcur[s].x / xs, -64.0f, 64.0f));
                Xt16[4u*kq + 1u][tok>>2][tok&3] = float16_t(clamp(xcur[s].y / xs, -64.0f, 64.0f));
                Xt16[4u*kq + 2u][tok>>2][tok&3] = float16_t(clamp(xcur[s].z / xs, -64.0f, 64.0f));
                Xt16[4u*kq + 3u][tok>>2][tok&3] = float16_t(clamp(xcur[s].w / xs, -64.0f, 64.0f));
            }
```

Replace the F16 flush (lines 280-281) with the same scale, token mapping as the epilogue (line 301):

```glsl
            for (uint j = 0u; j < RN; ++j) {
                uint tok = (j < 4u ? ty * 4u : 4u * TY + ty * 4u) + (j & 3u);
                float xm = uintBitsToFloat(Xabs[tok]);
                float xs = (xm > 1e-6f && isfinite(xm)) ? xm / 64.0f : 1.0f;
                for (uint i = 0u; i < RM; ++i)
                    acc[i][j] += (float(acc16[i][j].x) + float(acc16[i][j].y)) * xs;
            }
```

The `fma(f16vec2, f16vec2, f16vec2)` inner loop (lines 256-279) and the `B3 → WSKIP continue` order stay unchanged.
`Wt16` remains unscaled; debug max-|Wt16| instrumentation (temporary, removed before final gates) must assert
`max|Wt16| < 32` at every F16_MOE store; `64*32*16 = 32768 < 65504` for TK=32. Any violation ⇒ per-row `w_sc[TM]`
or reject — never clamp production weights.

### 2D. `gemm2.comp` — WTf fast fill and dead FP32 store removal

- RAW branch (lines 190-204): add `void dq16r16(uint r, uint ib, uint h, inout f16vec2 w2[8])` beside `dq16r()`;
  prologue `o = RMIS[r]`, `aux = rb32(r, o+66u+4u*ib)`, `db16 = f16vec2(float16_t(unpackHalf2x16(rb16(r,o)).x *
  (0.5+float(aux>>28))*0.5))`, then for `l2=0..1`: `qq = rb16(r, o+2u+8u*ib+2u*l)`, call
  `dq_grid8_f16(WT[qq&255], WT[qq>>8], WT[DQ16_KS+((aux>>(7u*l))&127)], db16, 8u*l2, w2)`.
  In the fill loop, branch on `WTF_ON`: use `dq16r16()` + write `Wt16[16*hh + 2*p (+1)][r>>2][r&3] = w2[p].x/.y`,
  zero-initialize `w2` for `KO==1u`/invalid rows; otherwise keep the existing `float w[16]` path verbatim.
- Non-RAW branch (lines 205-217): same split using `dq16_16(wbase + (m0+r)*row_bytes, u16>>1, u16&1u, w2)`.
- dq8 branch (lines 218-230): unchanged except the `Wt` store guard below.
- **Guard every `Wt[...]` / `Xt[...]` store with `if (!F16_MOE)`** — lines 202, 215, 228, 236-239. With the shrunken
  `[1][1]` arrays, an unguarded store is an LDS OOB. `Wt16` stores (203, 216, 229, 241-244) stay gated only by
  `F16_MOE` as today. FMT 6/7/8/10/11 MoE paths use the old float decode and the new `WTf` arrays are `[1]`/`[1]`:
  no behavior change.

### 2E. `engine.rs` wiring

1. Add next to `gemm2_f16()` (line 59):

```rust
fn gemm2_wtf() -> u32 {
    // experiment: (gemm2_f16() == 1 && std::env::var("CHERRY_GEMM2_WTF").is_ok_and(|v| v == "1")) as u32
    // final (only after G4 passes): gemm2_f16() == 1 && var.map_or(true, |v| v != "0")
    (gemm2_f16() == 1 && std::env::var("CHERRY_GEMM2_WTF").is_ok_and(|v| v == "1")) as u32
}
```

2. Dense `gemm()` pipe (line 1248): append literal `0` as spec id 12 (dense must keep `WTf_ON=false`).
3. MoE `gemm_moe()` pipe (line 1373): append `gemm2_wtf()` as spec id 12. Keep `gemm2_swizzle(true)` (=1) there.
4. `gpu.rs:202` needs no change (`WTF` implies `F16`); `gpu.rs:397-415` maps array index to constant_id, so the 13th
   entry lands on id 12 automatically. Pipeline cache keys on the spec array.

### 2F. SWIZZLE A/B (after G1-G4 are clean; no quality slack)

Use the existing `CHERRY_GEMM2_SWIZZLE=1|4|8` env and dense grid padding at `engine.rs:1263-1266`. MoE stays at 1
because `gemm2.comp:124` only permutes dense coordinates: applying s>1 to the indirect `(row_tiles, items)` grid
would swap item indices with row-tile indices and break `it = gl_WorkGroupID.y`.

- Bit-exact gate vs s=1 on `deep32768` (`cmp`/sha256 of dumps, including split-K partial order); select 0 FAIL;
  alternating `0,1,1,0`-style reps per arm with `AUX_NO_REPLAY=1`, 3 timed reps after discarding rep 0, at 32k and
  131k; decode `bench-depth ... --steps 12` within +2 %.
- Adopt rule: choose the smallest s with >=3 % median prefill win at **both** depths and all gates clean. If s=1 wins
  or no s wins, keep the current defaults. If s=4/8 wins, set `gemm2.comp:24` default to that value **and** the
  `.unwrap_or(1)` fallback in `gemm2_swizzle(false)` (`engine.rs:66`) to the same value; retain the env override
  (including `=1` as the escape hatch). Do **not** change `gemm2_swizzle(true)` or the `MOE == 0u` guard. Re-run the
  bit-exact gate after any default change.

### 2G. Final default flip (only if every gate in §4 passes)

- `gemm2_f16()` → default ON with `=0` escape, preserving the device gate:
  `(f16_supported() && std::env::var("CHERRY_GEMM2_F16").map_or(true, |v| v != "0")) as u32`.
- `gemm2_wtf()` → same shape (`CHERRY_GEMM2_WTF=0` escape), still stacked on `gemm2_f16() == 1`.
- SWIZZLE default per §2F winner.
- Rebuild, rerun full selftest (0 FAIL, vision 6/6), one `CHERRY_GEMM2_F16=0 CHERRY_GEMM2_WTF=0` arm to confirm
  bit-identical escape hatch, then record. No bundle regeneration/deploy in this stage (ground rule 1).

---

## 3. LDS budget (256 threads; FMT=9, RAW=1, TK=16, SBB=98, RWW=25)

| Array | FP32 dense/default GU | FP16 GU, WTF=0 | **FP16 GU, WTF=1** | FP16 DN, WTF=1 |
| --- | ---: | ---: | ---: | ---: |
| `Wt` vec4 | 8192 | 16 | 16 | 16 |
| `Xt` vec4 | 4096 | 16 | 16 | 16 |
| `Wt16` f16vec4 | 8 | 4096 | 4096 | 8192 |
| `Xt16` f16vec4 | 8 | 2048 | 2048 | 2048 |
| `WT` 384 u32 | 1536 | 1536 | 1536 | 1536 |
| `WTf` / `WSm` | 4 / 4 | 4 / 4 | 2048 / 16 | 2048 / 16 |
| `Xabs` | 4 | 256 | 256 | 256 |
| `RW` (TM·25 u32) | 12800 | 12800 | 12800 | 25600 |
| `RMIS` (TM u32) | 512 | 512 | 512 | 1024 |
| **Total** | **27164 B** | **21288 B** | **23344 B = 22.80 KiB** | **40752 B = 39.80 KiB** |

- GU configs: gate_up `TN=64, TX=16, RM=8, RN=4 (TM=128)`; down `TN=64, TX=32, RM=8, RN=8 (TM=256)`
  (`engine.rs:102-135`). `XS=1` for both at TK=16, `XS=2` at TK=32.
- **23344 B <= 32768 B**: 2 WGs/CU on gfx1030 (64 KiB LDS/CU), 9424 B slack; also <= 24 KiB as requested. DN stays
  at 1 WG/CU (current 59136 B → 40752 B, an improvement, not a regression). FP32 default unchanged from today.
- Confirm at execution with `RADV_DEBUG=shaders` `shared` bytes per variant: expect GU ≈23344, DN ≈40752, dense
  FP32 ≈27164. If GU exceeds 32768, stop; do not relax the tile sizes (deadends.md: tx 32→64 = NaN).

---

## 4. Barrier verification (source-level proof; ISA gate confirms emission)

| Edge | Producer | Consumer | Synchronizer |
| --- | --- | --- | --- |
| `WT`/`WTf`/`WSm` at WG launch | `dq16_tables()` line 167 | weight decode in iteration 0 | existing B0 at loop top; WTf reads `tabs` directly, so **no extra launch barrier** |
| `Xabs` reset | loop-top reset | pass-1 `atomicMax` in the same iteration | B0 |
| per-token maxima | pass-1 atomics | pass-2 `uintBitsToFloat(Xabs[tok])` → `Xt16` | **Bnew (the single added barrier)** |
| `Wt16`/scaled `Xt16` | weight + X store loops | `f16vec4 Wt16/Xt16` reads in FMA loop | existing B3 (before `WSKIP` continue) |
| `RW`/`RMIS` | superblock commit | `rb*()` in `dq16r`/`dq16r16` | existing Braw (RAW chunk boundary) |
| `xpre`/`xcur` | registers | same thread only | no barrier needed; `xcur` holds the current tile while `xpre` prefetches the next |

- B0, Bnew and B3 are outside any lane-dependent branch: `F16_MOE`, `WTF_ON`, `RAW`, `FMT`, `KO` are specialization
  constants; early returns (`it >= items[0]`, `off >= n`, `m0 >= p.M`) are workgroup-uniform (derived from
  `gl_WorkGroupID`). `WSKIP`'s `continue` occurs **after B3**, so every invocation executes B0/Bnew/B3 exactly once
  per K step; barriers are not split across iterations.
- Barrier count per K step: non-chunk-boundary 2 → **3**; RAW chunk-boundary 3 → **4**. That +1 is the postmortem's
  exact fix for L-023's stale-LDS NaN (`nonfinite` 4.2M/4.6M invariant under every scale/clamp retry).
- Do NOT move the `Xt16` store after B3 or fold Bnew away on the claim that atomics imply a barrier: different lanes
  own different token vec4s (`TN=64, TX=16`: lane `ty` reads tokens `4*ty..4*ty+3`, written by lanes `4*ty..4*ty+3`).

---

## 5. Bounds verification

| Index | Bound | Evidence |
| --- | --- | --- |
| `Xabs[tok]`, reset `i` | `tok = idx % TN < TN`, `i < TN` | `idx < XV = TN*TK/4` enforced by the existing `if (idx >= XV) break`; reset loop `i += 256`. |
| `xcur[s]`, `xpre[s]`, `xok[s]`, `xa[s]` | `s < XS = ceil(XV/256)` | existing `for s < XS` + `break`; invalid tokens already use base `p.x + 0` (`gemm2.comp:155-162`). |
| `WTf[2*gi+ph]` | `0..511` | FMT=9 `gi = qq&255` or `qq>>8` ∈ 0..255; `ph = p&1` ∈ {0,1}. |
| `WSm[sp]` | `0..3` | `sp = (s >> (2*p)) & 3u`, `p < 4`. |
| `Wt16` / `Xt16` | `[TK][TM/4]`, `[TK][TN/4]` under F16_MOE | unchanged store index math; `r < TM`, `kq < TK`. |
| `Wt` / `Xt` tail `[1][1]` | never indexed when F16_MOE | every store guarded by `if (!F16_MOE)`; the FP32 FMA branch is const-false. |
| `xsc[j]` token mapping | `tok < TN` | `RN=4`: `ty*4+3 <= 4*TY-1`; `RN=8`: `4*TY+4*(TY-1)+3 = TN-1`. Same expression as epilogue line 301. |
| `part` chunk 512 | last float index `12,804,479` | §1; `dspark_attn` and `dspark_merge` both bounded by the enlarged allocation. |

---

## 6. Numerics / range guard

- Per-token X prescale makes `|Xt16| <= 64` by construction (`xm/64`, plus clamp and finite sanitization); f16
  accumulator holds at most `TK/2` products, so `64*|Wt|*16 < 65504` requires `|Wt| < 32` (expected `< 8`).
- `packHalf2x16` truncates on RADV/gfx1030 (`kernel-kb/hardware/gfx1030/packhalf_rounding.md`); grid bytes are small
  integers, exact in f16. `db16 = float16_t(db)` adds <=1 ulp; keep the KL oracle as the authority.
- Temporary instrumentation only: `atomicMax` a shared `rngbits` at every `Wt16` store under F16_MOE, print via the
  debug sentinel from plan-stage20a5b §3.2; require `max|Wt16| < 32`, then remove it before final gates.
- `isfinite` guards on X atomics and `xs`, plus the `xm > 1e-6f` floor, close the postmortem's NaN-from-`Xabs` path;
  `0/xs = 0` remains 0.

---

## 7. Gates (hard, in this order; all on cherry/RX 6900 XT, `CHERRY_RESERVE_MIB=1024`, service stopped)

Setup:
```sh
BIN=/mnt/off/bespoke/target/bespoke-inkling/release/cherry-inkling2-vulkan
CORE=/home/vene/Projects/Bespoke-inkling/bespoke-infer/cores/cherry-inkling2-vulkan
TOOLS=$CORE/tools  WORK=/mnt/dura/tmp-l023b; mkdir -p "$WORK"
TOK_SHORT=/mnt/dura/models/inkling2/ref/short.tokens
TOK_DEEP=/mnt/dura/models/inkling2/g2/deep32768.tokens
TOK_131K=/mnt/dura/models/inkling2/g2/deep131072.tokens
```

- **G0 offline compile (no GPU):** `glslc -O --target-env=vulkan1.3 -I$CORE/engine/shaders -o /tmp/l023b.spv
  $CORE/engine/shaders/gemm2.comp` + `spirv-val --target-env vulkan1.3 /tmp/l023b.spv`; also compile `mmv7.comp`
  and `cmp` its pre-change SPIR-V (DQ16_WTF undefined ⇒ byte-identical). Check specialization combos
  `FP16=0/1`, `WTF=0/1`, `FMT=9`, `RAW=0/1`, `TK=16/32`, `RN=4/8`, `TX=8/16/32`, `SWIZZLE=1/4/8`. Verify the
  shrunken `Wt`/`Xt` arrays are never indexed outside `!F16_MOE` (§5 source review).
- **G1 bit-identity / contract (both toggles off):** build release; `cmp` short.tokens chunk-64 logits dump against
  the pre-L-023b binary; `selftest` 0 FAIL; `selftest --filter vision` 6/6; `selftest --filter gemm` 0 FAIL. Any
  mismatch ⇒ stop.
- **G2 ISA + budget:** `RADV_DEBUG=shaders CHERRY_GEMM2_F16=1 CHERRY_GEMM2_WTF=1 $BIN forward $TOK_SHORT
  $WORK/isa.f32 --chunk 64` and `... $BIN selftest --filter moe`. In the `gemm2` dump require `v_pk_fma_f16 > 0`
  (also grep `v_pk_fmac_f16` — spelling varies by dump), `v_pk_mul_f16 > 0`, `ds_max_u32` present (`Xabs` atomics),
  zero scratch/spill ops, and `shared` GU ≈23344 B / DN ≈40752 B. No packed FMA ⇒ stop, keep defaults off, record
  dead end (do not retry `v_dot2_f32_f16`; note-aco-vdot2-f32-f16.md).
- **G3 correctness:** `selftest` 0 FAIL, vision 6/6, short/deep32768/deep131072 paired dumps (F16=0 vs F16=1 vs
  F16=1+WTF=1): `nonfinite == 0`, `kl_mean <= 0.02`, `top1 >= 0.985`, `Δkl_mean <= 5e-4` and `Δkl_p99 <= 1e-3`
  vs FP32 reference. NaN appearing anywhere near pos 0 ⇒ instant REJECT (L-020a5b signature and L-023 postmortem).
- **G4 speed / WTf:** alternating `AUX_NO_REPLAY=1`, warm-up discarded, >=3 pairs each, `forward --chunk 512
  --last-only` at 32k and 131k: F16 arm must meet the L-020a5b bar (131k >=10 %, 32k no regression); WTf arm needs
  >=3 % extra deep32768 and no 131k regression. A/B WSm-LUT vs arithmetic-mask via temporary local edit; keep the
  winner. `journalctl -b -k` shows 0 `amdgpu` timeout/reset. If Bnew erases the f16 prefill win, log the measured
  barrier cost in `kernel-kb/deadends.md` and keep F16 off.
- **G5 GPUVM:** assert arithmetic `ceil((131071+8)/256) == 513` and `part.bytes/4 == 513*8*24*130` (one-off host
  check or instrumented `spec_draft`); boundary probe with the stock 131072-dctx drafter at serve width 1 and
  `pos0 ∈ [131065, 131069]` (the range where serve's `pos0+w+2 <= draft_ctx()` permits a round and `nch_full=513`),
  plus `spec-check` at deep131072 widths 0,3,5,7: 0 mismatches, 0 faults, 0 resets. With the one-line fix, the
  `c=512` workgroup's writes and merge's reads land inside `part`.
- **G6 SWIZZLE A/B:** §2F; adopt only on bit-exact + 0 FAIL + >=3 % at both depths + decode within +2 %.
- **G7 default flip:** §2G; rebuild, full selftest, escape-hatch bit-identity, kernel-kb/LOG record.

Bookkeeping at execution (ground rule 0): one `kernel-kb/records/2026-11-28_l023b-unified-prefill-leap_attemptNN.md`
with the full README frontmatter (task/platform `gfx1030`/stage refine/state/action/compiled/correct/tolerance/
latency_ms/speedup/verifier/verdict) plus **Evidence / Why / When to apply / When not to apply**; one `index.md` line;
`deadends.md` lines for any rejected knob; `engine/LOG.md` stage entry with the gate table. Append, never rewrite.
Delete the `WTF` constant path entirely only if G3/G4 reject it; keep the GPUVM fix regardless of the kernel verdict.

---

## 8. Worker handoff checklist

1. L-024b done? If not, wait. Then re-read `gemm2.comp`, `dq16.glsl`, `dspark.rs`, `engine.rs` for shifted anchors.
2. Apply §1 (GPUVM one-liner) — independent, ship even if the kernel arm is rejected.
3. Apply §2A-2E; run G0-G4. Reject fast, keep defaults off on any hard gate failure.
4. Run G5 boundary probe; then G6 swizzle sweep; only then G7 default flip.
5. Write kernel-kb record + LOG; no deploy/bundle regeneration.

**Five-line summary:** Add one `barrier()` between the per-token `atomicMax(Xabs)` pass and the scaled `Xt16` store
(restoring the L-023 packed-f16 win without stale-LDS NaNs); shrink/guard the dead FP32 `Wt`/`Xt` tiles so the MoE
gate_up workgroup drops from 33536 B to **23344 B (22.8 KiB, 2 WG/CU)** even with a 512-entry `WTf` f16vec2 table;
wire `WTF` at constant_id 12 with KL/speed gates and sweep dense `SWIZZLE=1|4|8` before flipping only the winning
default; and change `dspark.rs:284` from 512 to 513 chunks so the legal `pos0=131071` → `nch_full=513` indirect
dispatch can no longer write 99,840 B past `part`. Dense/vision stay bit-identical; every new LDS index is bounded
and every producer→consumer pair is separated by a workgroup-uniform barrier.
