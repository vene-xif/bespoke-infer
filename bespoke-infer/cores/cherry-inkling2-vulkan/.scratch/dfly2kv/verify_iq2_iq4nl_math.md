# IQ2 / IQ4_NL math verification (read-only)

Source core: `bespoke-infer/cores/cherry-inkling2-vulkan` (only core with `gemm_mmq.comp`/`gemm_mmq_v5.comp`). Verified against `engine/shaders/dq.glsl`, `engine/src/tables.rs`, `sdk/weights/src/gguf_tables.rs`.

## Grid value ranges (W side, with sign applied)

| Format | fmt | grid magnitude bytes | signed range with sign | fits i8? | notes |
|---|---|---|---|---|---|
| IQ4_NL | 10 | `KVALUES_IQ4NL: [i8;16]` | `{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}` | yes (already i8) | no separate sign; `d` (f16) per 32 |
| IQ2_XXS | 6 | `{8,25,43}` | `±{8,25,43}` = `[-43,43]` | yes | `grid_signed` multiplies byte `g` by sign bit from `KSIGNS` (index `(aux1>>(7*l))&127`) |
| IQ2_XS | 7 | `{8,25,43}` | `±{8,25,43}` = `[-43,43]` | yes | sign word from `KSIGNS_IQ2XS[q>>9]` (128-entry table) |
| IQ2_S | 8 | `{8,25,43}` | `±{8,25,43}` = `[-43,43]` | yes | sign byte `b8(blk+34+4*ib32+l)` (0..255, bit j) |

All four: every signed grid value is within `[-128,127]`; no wrap / no W-side quantization loss when expanded to signed i8 and dotted with `v_dot4_i32_i8` (products ≤ 43×127=5461, 4-sum ≤ 21844, no i32 overflow; final multiply by the same float block scale as `dq.glsl`).

## Scale granularity (HALF_SCALE)

| Format | distinct scales per 32-value block | per-16? | HALF_SCALE |
|---|---|---|---|
| IQ4_NL | 1 (`d` f16) | no | false (per-32) |
| IQ2_XXS | 1 (`(0.5 + (aux1>>28)) * 0.25`, aux1 per ib32) | no | false (per-32) |
| IQ2_XS | 2 (`(0.5 + ((sc>>(4*(l>>1)))&15)) * 0.25`) | yes | true (per-16) |
| IQ2_S | 2 (`(0.5 + ((sc>>(4*(l>>1)))&15)) * 0.25`) | yes | true (per-16) |

## `p.tabs` offsets (`tables.rs` → `dq.glsl` T_* constants)

`words()` layout (u32 words), asserted lengths:

| Symbol | T_* | word offset | source |
|---|---|---|---|
| IQ2XXS_GRID | T_IQ2XXS | 0 | 256 u64 = 512 words |
| IQ2XS_GRID | T_IQ2XS | 512 | 512 u64 = 1024 words |
| IQ2S_GRID | T_IQ2S | 1536 | 1024 u64 = 2048 words |
| IQ3XXS_GRID | T_IQ3XXS | 3584 | 256 u32 |
| KSIGNS_IQ2XS | T_KSIGNS | 3840 | 128 u8 → u32 |
| KVALUES_IQ4NL | T_IQ4NL | 3968 | 16 i8 → f32 bits |
| KVALUES_MXFP4 | T_FP4 | 3984 | 16 i8 → f32 bits |

Total 4000 words. Offsets match `dq.glsl` `#define T_*`.

## Dead-end check

`bespoke-infer/kernel-kb/deadends.md`: no entry records IQ2_S / IQ2_XXS / IQ2_XS / IQ4_NL on `v_dot4_i32_i8` `gemm_mmq`. The only IQ2_S mention is `2026-11-23 | gfx803 | inkling2 mmv3 | codebooks read through L1 instead of LDS` (unrelated mat-vec path). Condition satisfied.
}