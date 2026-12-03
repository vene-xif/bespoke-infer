# Batch 3B — IQ2_S / IQ2_XS / IQ2_XXS `gate_up` and IQ4_NL `down` on `v_dot4_i32_i8`

Date: 2026-12-01. Platform: gfx1030 / RX 6900 XT, RADV, `cherry-inkling2-vulkan`.
Status: **spec only — no code, no GPU binary run**. Owner-supplied AUX_PROF: 46/96 `ffn_gate_up_exps`
visits (fmt 8 ×9 layers, fmt 6 ×1, fmt 7 ×1) cost **629.8 ms / 13.69 ms per visit** on FP32 `gemm2`;
50 IQ3_XXS visits on `gemm_mmq` `v_dot4_i32_i8` cost **281.6 ms / 5.63 ms**. 4/24 `ffn_down_exps`
layers are IQ4_NL (fmt 10) and also fall back to `gemm2`.

Scope: prefill (`k.pf() && k.spec != 2`) only; decode kernels and the 40 B Q8_1 ABI untouched. Two strict
opt-ins, both default 0: `CHERRY_MMQ_IQ2`, `CHERRY_MMQ_IQ4NL`. Requires `CHERRY_MMQ=1`, integer-dot
support (`mmq_active()`), `mmq_xq()` (XQ=1), and `mmq_v5()` for the IQ4_NL down arm.

Files to edit: `engine/shaders/gemm_mmq.comp`, `engine/shaders/gemm_mmq_gu_q8.comp` (mirror),
`engine/shaders/gemm_mmq_v5.comp`, `engine/src/engine.rs`, `engine/src/selftest.rs`, plus one kernel-KB
record per ground rule 0.

Ground truth read for this spec: `dq.glsl:82-88,135-162,219-225,272-299,371-380`,
`sdk/weights/src/gguf_tables.rs:8-25,27,260-263,265-365`, `engine/src/tables.rs:5-26`,
`gemm_mmq.comp:35-79,218-315,320-384,434-500`, `gemm_mmq_v5.comp:25-45,154-226,230-370,410-508,544-557`,
`gemm_mmq_gu_q8.comp:71-124,228-326`, `engine.rs:616-635,868-939,2680-2763,2862-2945,4708-4810,5225-5311`,
`selftest.rs:23-286,565-739`, `kernel-kb/deadends.md:15,18,22,36,52,64,73,87-88`.

---

## 0. Exact format facts (verified from the codebooks, not assumed)

| fmt | superblock | scale fields | grid bytes | grid LUT words in `p.tabs` | `HALF_SCALE` |
|---|---:|---|---|---|---|
| 6 IQ2_XXS | 66 B | one 4-bit nibble, `aux1 >> 28`, per 32 weights | `{8,25,43}` | `T_IQ2XXS=0`, 256×2 u32 = 2 KiB | **false** |
| 7 IQ2_XS | 74 B | two 4-bit nibbles per 32 (16 each), `sc @ +66` | `{8,25,43}` | `T_IQ2XS=512`, 512×2 u32 = 4 KiB | **true** |
| 8 IQ2_S | 82 B | two 4-bit nibbles per 32 (16 each), `sc @ +74` | `{8,25,43}` | `T_IQ2S=1536`, 1024×2 u32 = 8 KiB | **true** |
| 9 IQ3_XXS | 98 B | one nibble, `aux >> 28` | `{4,12,...,62}` | `T_IQ3XXS=3584` | false |
| 10 IQ4_NL | 18 B / 32 | one f16 `d @ +0` | `KVALUES_IQ4NL[i8]` | `T_IQ4NL=3968`, 16 f32 words | false |

Corrections to the prompt, from `gguf_tables.rs`: IQ2 grid bytes are **8, 25, 43** (not `1,3,5…` and not
`0..15`); `db = d * (0.5 + nibble) * 0.25`. IQ2_XXS has **one** scale per 32 weights (CPU twin
`gguf_dequant.rs:123-139`), not a scale per 8. IQ4_NL codebook is already exact signed i8:
`[-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113]`.

Codebook table (`tables.rs:13-24`) stores each u64 grid word as `{lo u32, hi u32}`; `dq.glsl:59-64`
takes bytes 0..3 from `lo`, 4..7 from `hi`. KSIGNS at `T_KSIGNS=3840` (128 bytes, bit=1 means negative);
IQ2_S stores its sign byte inline (`blk+34+4*ib32+l`).

**Integer-range proof.** All staged weight bytes fit signed i8: grid 8..43, signs applied as `(w ^ m) +
(m & 0x01010101u)` (256−g ∈ {213,231,248}, no byte carry because g ≥ 1 — same argument as IQ3's
`gemm_mmq.comp:102-110`), IQ4_NL magnitudes ≤ 127. XQ activations are `clamp(round(x/dx),-127,127)`.
Worst `dotPacked4x8EXT` = `4·127·127 = 64,516`; 8 such dots per 32-K flush = **516,128** (IQ4_NL),
`8·4·43·127 = 174,592` (IQ2_XXS), half-scale halves flush to 87,316 (IQ2_S/XS). All ≪ `i32::MAX`;
no saturation, no bias, both operands signed (gfx1030 has no mixed-signedness dot).

---

## 1. IQ4_NL (fmt 10) in `gemm_mmq_v5.comp` — 16-entry LUT

### 1.1 Staging (`stage32`, the canonical `else` branch at lines 281-364)

One 18 B block holds 16 low nibbles at `blk+2` (weights 0..15) and 16 high nibbles of the **same** bytes
(weights 16..31); `d = f16_at(blk)` is the only scale (`dq.glsl:82-88`, `gguf_dequant.rs:228-229`).
The v5 lane mapping already gives `hh = slot / TM` ∈ {0,1} = the 16-value half, `kb = k0 >> 5u`.
No RAW, no SoA, no X permutation: natural byte order matches the Q8_1 pack four bytes/word.

```glsl
shared int IQ4NL[16];                         // add next to FP4_LO/HI (line 45), size 16 only for fmt 10
// in main(), beside the NVFP4 table fill (line 553): one 16-thread pass; values come from p.tabs
if (FMT == FMT_IQ4_NL && t < 16u)
    IQ4NL[t] = int(uintBitsToFloat(U32(p.tabs).v[T_IQ4NL + t]));   // exact small ints, no rounding

// inside stage32's else branch, new `else if (FMT == FMT_IQ4_NL)` before the IQ3 branch:
uint64_t blk = row + uint64_t(kb) * 18u;      // 18 B / 32 weights; q starts at +2, 2-byte aligned
wsc = f16_at(blk);
uint64_t q = blk + 2u;
[[unroll]] for (uint k4 = 0u; k4 < 4u; ++k4) {
    uint v = b32h(q + 4u * k4);               // four bytes = four low/high nibble pairs
    wp[k4] = hh == 0u
        ? int(IQ4NL[v & 15u] | (IQ4NL[(v >> 8u) & 15u] << 8)
            | (IQ4NL[(v >> 16u) & 15u] << 16) | (IQ4NL[(v >> 24u) & 15u] << 24))
        : int(IQ4NL[(v >> 4u) & 15u] | (IQ4NL[(v >> 12u) & 15u] << 8)
            | (IQ4NL[(v >> 20u) & 15u] << 16) | (IQ4NL[v >> 28u] << 24));
}
```

Do **not** use a GLSL `const` array: gfx1030/gfx803 copy dynamically indexed const arrays into per-thread
scratch (deadend 2026-11-23). `IQ4NL[t]` must be filled from `p.tabs` (16 B, L1/L2-resident), not
hard-coded and not regenerated by hand.

Optional paired-byte variant if decode ALU dominates: replace `IQ4NL[16]` with `IQ4NL_P[256]` built as
`IQ4NL_P[t] = (uint(IQ4NL[t & 15u]) & 255u) | ((uint(IQ4NL[t >> 4u]) & 255u) << 8u)` for `t < 256`
(NVFP4 style, 1 KiB LDS), then four `IQ4NL_P[byte]` reads per half with `&255u` (hh=0) / `>>8` (hh=1).
Ship the 16-entry form first: it costs 64 B LDS vs 1 KiB and preserves 4 WG/CU on the down tile.

Common stores at `gemm_mmq_v5.comp:360-362` are unchanged:
`Wi[b][8*blk32+4*hh+k4][r] = wp[k4]`, `Ws[b][blk32][r] = wsc`. Non-`HALF_SCALE`, no `Wm`.
`stage_x` / `dots` / epilogue unchanged: 8 dots + one `(ws·xs)` flush per 32 values.

### 1.2 LDS and decode invariance

`RM=8, TN=64, TK=32, BUF=2, RAW=0, TM=128`: `Wi 8192 + Ws 1024 + Xi 4096 + Xs 512 + dummy arrays 24
+ IQ4NL 64 = 13,912 B (13.6 KiB)`. Paired-256 variant: 14,872 B (14.5 KiB). Both < 16 KiB → 4 WG/CU
(as NVFP4's measured 15.4 KiB tile). `FMT` is a specialization constant, so all other format LUTs stay
dummy `[1]`; no `OpSDot` count change, no new spec/push word.

Staged term per 16-value half equals `dq.glsl`'s `d * KVALUES_IQ4NL[nib]` exactly; the only difference
from `gemm2` is the already-accepted Q8_1 activation quantization and f32 accumulation order.

---

## 2. IQ2_S / IQ2_XS / IQ2_XXS in `gemm_mmq.comp` (mirror into `gemm_mmq_gu_q8.comp`)

Route to v4+LUT `RAW=1` with the shipped 256-K superblock record (deadends 2026-12-01: RAW128 Plan A/B
both lose for IQ3; do not change the K layout here). No new spec constant, no push-ABI change.
`TK` must stay 32; reject/ignore `AUX_GU_TK` other values for fmt 6..8. v5 is not used for these formats
in Batch 3B (its SOA path has no IQ2 plane-aware global reader).

### 2.1 Parameterize the raw loader (`gemm_mmq.comp:68-79,121-161`; same lines in gu_q8)

```glsl
const uint SBB = FMT == FMT_IQ2_XXS ? 66u : FMT == FMT_IQ2_XS ? 74u :
                 FMT == FMT_IQ2_S   ? 82u : 98u;
const uint RWW = ((SBB + 2u + 3u) / 4u) | 1u;   // 17 / 19 / 21 / 25 words
const uint APW = FMT == FMT_IQ3_XXS ? 24u : 16u; // plane A: 96 B (IQ3) or 64 B (IQ2)
const uint BPW = FMT == FMT_IQ2_S ? 4u : FMT == FMT_IQ2_XS ? 2u : 0u; // plane B: 16 B / 8 B / none
```

SoA plane B must be staged into the same RW row after plane A (`model.rs:198-269` is the authority):

```glsl
if (SOA != 0u) {
    uint64_t c = uint64_t(g_m0 + r) * uint64_t(p.K >> 8u) + uint64_t(sb);
    if (j == 0u) v = b16(g_wbase + c * 2u);
    else if (j <= APW)
        v = U32(g_wbase + uint64_t(p.soa_a) + c * uint64_t(APW * 4u) + 4u * (j - 1u)).v[0];
    else if (j <= APW + BPW)
        v = U32(g_wbase + uint64_t(p.soa_b) + c * uint64_t(BPW * 4u) + 4u * (j - 1u - APW)).v[0];
}
```

Plane A word order is already canonical for fmt 6/7/8 (`model.rs:247-269` copies fields byte-for-byte
into 64 B; fmt 8 interleaves `[qs4][sign4]` per group, which is exactly canonical offsets 2..65).
Canonical (non-SoA) loads stay as-is with `SBB` substituted. `rmis = 0` for SoA, `a & 3` otherwise.

### 2.2 `stage()` decode (`gemm_mmq.comp:218-315`; mirror in gu_q8 using `row_addr(r)`)

`h = t / TM` owns values `16h..16h+15`; `l = 2*h + l2` enumerates its two 8-value grid groups;
`ib = kb & 7u`, `o = RMIS[r]`, `d = unpackHalf2x16(rb16(r,o)).x` for RAW=1 (`f16_at(row + (kb>>3)*SBB)`
for RAW=0). Read helpers mirror IQ3's `rb8/rb16/rb32` vs `b8/b16/b32h` selection.

```glsl
} else if (FMT == FMT_IQ2_S || FMT == FMT_IQ2_XS || FMT == FMT_IQ2_XXS) {
  [[unroll]] for (uint l2 = 0u; l2 < 2u; ++l2) {
    uint l = 2u*h + l2, g0, g1, sg;
    if (FMT == FMT_IQ2_S) {
      uint gi = rd8(2u + 4u*ib + l) | ((rd8(66u + ib) << (8u - 2u*l)) & 0x300u);
      sg = rd8(34u + 4u*ib + l);                       // inline 8-bit sign mask
      g0 = U32(p.tabs).v[T_IQ2S   + 2u*gi]; g1 = U32(p.tabs).v[T_IQ2S   + 2u*gi + 1u];
    } else if (FMT == FMT_IQ2_XS) {
      uint q = rd16(2u + 2u*(4u*ib + l));
      sg = U32(p.tabs).v[T_KSIGNS + (q >> 9u)];        // 7-bit index into KSIGNS
      uint gi = q & 511u;
      g0 = U32(p.tabs).v[T_IQ2XS  + 2u*gi]; g1 = U32(p.tabs).v[T_IQ2XS  + 2u*gi + 1u];
    } else {
      uint aux1 = rd32(2u + 8u*ib + 4u);
      sg = U32(p.tabs).v[T_KSIGNS + ((aux1 >> (7u*l)) & 127u)];
      uint gi = rd8(2u + 8u*ib + l);
      g0 = U32(p.tabs).v[T_IQ2XXS + 2u*gi]; g1 = U32(p.tabs).v[T_IQ2XXS + 2u*gi + 1u];
    }
    wp[2u*l2]     = apply_sign_mask4(g0, SM[sg] & 0xFFFFu);
    wp[2u*l2+1u]  = apply_sign_mask4(g1, SM[sg] >> 16u);
  }
  if (FMT == FMT_IQ2_XXS) {
    uint aux1 = rd32(2u + 8u*ib + 4u);
    wsc = d * (0.5 + float(aux1 >> 28u)) * 0.25;       // ONE scale / 32; both h write Ws[0]
  } else {
    uint sc = rd8((FMT == FMT_IQ2_S ? 74u : 66u) + ib);
    wsc = d * (0.5 + float((sc >> (4u*h)) & 15u)) * 0.25;   // low nibble h=0, high nibble h=1
  }
}
```

`rd8/rd16/rd32` are offsets from `o` under RAW=1 (`rb8/rb16/rb32`, already present) and from `row` under
RAW=0 (`b8/b16/b32h`). The existing IQ3 branch becomes `else if (FMT == FMT_IQ3_XXS)`; the trailing
`else` (Q8_0/Q4_K/Q6_K/NVFP4) is unchanged.

**Sign masks, 1 KiB LDS max.** Extend `SM` (currently `FMT == FMT_IQ3_XXS ? 256 : 1`) to IQ2. For
IQ3 keep the existing two-mask-per-sign-index fill (`gemm_mmq.comp:437-441`). For IQ2 fill once:
`SM[t] = sign_mask4(t & 15u) | (sign_mask4(t >> 4u) << 16u)` for `t < 256` (one u32 per raw 8-bit
sign byte; each 16-bit half is a full byte mask for `apply_sign_mask4`). If the random LDS read loses
(gfx803 precedent, deadend 2026-11-23) fall back to two inline `sign_mask4` calls — zero LDS, ~16 ALU
per 32 weights. `WT` is not needed for IQ2 (grids come from `p.tabs`); keep its dummy `[1]` array.

### 2.3 Grid lookup: `p.tabs`, **not** LDS (default)

`p.tabs` is a 16 KiB buffer (4000 u32), L1/L2-resident, and already the source of IQ3's staged tables.
`u32` word offsets: IQ2_S max index `2·1023+1 = 2047`, IQ2_XS `1023`, IQ2_XXS `511` — all inside the
buffer. Two u32 loads per 8 values; no 8 KiB array, no per-thread copy (deadend 2026-11-23).

LDS arithmetic for `RAW=1, RN=4, BUF=2, TM=128, TN=64` (all arrays u32/f32):

| fmt | Wi | Ws | Xi | Xs | RW (`RWW`) | RMIS | sign LUT | total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 8192 | 2048 | 4096 | 512 | 10752 (21) | 512 | 1024 | **27,136 B / 26.5 KiB** |
| 7 | 8192 | 2048 | 4096 | 512 | 9728 (19) | 512 | 1024 | 26,112 B / 25.5 KiB |
| 6 | 8192 | 1024 | 4096 | 512 | 8704 (17) | 512 | 1024 | 24,064 B / 23.5 KiB |

All below the shipped IQ3 tile's measured 28,672 B / 28.7 KiB and below 32 KiB → 2 WGs/CU retained.
Staging `IQ2S_GRID` (8 KiB) instead would give 35,328 B (> 32 KiB, 1 WG/CU) — **do not stage it by
default**. If the L1 path loses on the card, use the separate opt-in `CHERRY_MMQ_IQ2_GRID_LDS=1`
(new replay bit 19) and re-measure occupancy; never enable both arms in one A/B.

`HALF_SCALE` in `gemm_mmq.comp:52` becomes
`(FMT == FMT_Q6_K) || (FMT == FMT_NVFP4) || (FMT == FMT_IQ2_S) || (FMT == FMT_IQ2_XS)`.
IQ2_XXS stays single-scale. `Ws[b][h][r]` for half-scale formats, `Ws[b][0][r]` otherwise.
`dots_jg`, the 11-word spec, the direct/indirect grid, and the fused SiTU/Q8_1 epilogue in
`gemm_mmq_gu_q8.comp` are untouched. The same SBB/APW/BPW/SM/stage edits must be applied there so the
FMT=6/7/8 specialisations compile and pass the selftest even while ROI #19 stays fmt 9 only.

---

## 3. Engine wiring (`engine/src/engine.rs`)

### 3.1 Toggles and predicates

Keep `mmq_fmt()` (`engine.rs:625-627`) **unchanged**. Adding 6/7/8/10 there would route them to v4 on
`CHERRY_NO_MMQ_V5=1` (no IQ2 arm for down) and would silently arm ROI #19 / situ_q8 on IQ4_NL down.
Add strict cached toggles next to `cfg01` (`cfg01` already panics on values other than 0/1):

```rust
fn mmq_iq2()   -> bool { static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01("CHERRY_MMQ_IQ2"));   *ON }
fn mmq_iq4nl() -> bool { static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| cfg01("CHERRY_MMQ_IQ4NL")); *ON }
```

Replay bits (bits 17 and 18 are free; bit 15 is reserved for ROI #17, 16 is `ARM_GU_FUSE_Q8`):

```rust
const ARM_MMQ_IQ2: u32   = 1 << 17;
const ARM_MMQ_IQ4NL: u32 = 1 << 18;
// arms_for(), after the Batch 3A bits:
let pf_arm = k.pf() && k.spec != 2;             // existing local at 5305
if pf_arm && mmq_iq2()   { a |= ARM_MMQ_IQ2; }
if pf_arm && mmq_iq4nl() { a |= ARM_MMQ_IQ4NL; }
```

`arms_for` / `record_into` already carry `k.arms` into the recorded CB, so a replayed visit cannot cross an
arm flip. Decode visits (`!k.pf()`, spec=2 verify, emu, record-and-submit paths with `arms = 0`) keep
the FP32 contract. For in-process A/B set `AUX_NO_REPLAY=1` (deadend 2026-11-27).

### 3.2 `gemm_moe` (`engine.rs:2862-2945`)

```rust
let iq2_mmq   = xdiv != 1 && matches!(t.fmt, 6 | 7 | 8) && k.arms & ARM_MMQ_IQ2 != 0;
let iq4_mmq   = xdiv == 1 && t.fmt == 10 && k.arms & ARM_MMQ_IQ4NL != 0;
let mmq = (mmq_on(t.fmt) || iq2_mmq || iq4_mmq) && (tn == 64 || tn == 128) && tx == 16;
let mmq_raw = ((t.fmt == 9 || matches!(t.fmt, 6 | 7 | 8)) &&
               (soa.is_some() || std::env::var("AUX_NO_RAW").is_err())) as u32;
let v5 = mmq && mmq_v5() && !matches!(t.fmt, 6 | 7 | 8)
              && (t.fmt != 9 || a256 || tn == 128);
```

Everything downstream stays: v4 spec `[fmt,1,16,tn/16,32,1,WSKIP,mmq_raw,KO,XQ,SOA]` (11 words);
v5 IQ4_NL spec `[10,1,16,tn/16,32,1,WSKIP,0,KO,XQ,RM,SOA]` with `RM = 8` at TN=64 / `4` at TN=128
(the existing `tn == 128` branch at 2906). `xq_pre`, `p.x = xq_src`, `scale`, `tabs` push layout and
`dispatch_indirect` unchanged. `CHERRY_MMQ_NO_XQ=1` simply leaves these formats on `gemm2`.

`moe_gu_rows` / `moe_dn_rows` (`engine.rs:919-939`) must mirror the new tile gate — otherwise
`moe_route`'s indirect grid writes past the tile (deadend 2026-11-25 tx=64 NaN). Only two callers
(4722, 4724); change both signatures to take `k.arms`:

```rust
fn moe_gu_rows(t, arms) -> usize {
    let mmq = (mmq_on(t.fmt) || (matches!(t.fmt,6|7|8) && arms & ARM_MMQ_IQ2 != 0))
              && (tn == 64 || tn == 128) && tx == 16;
    if moe_gu_a256(t) || (mmq && mmq_v5() && tn == 128) { 64 } else { gu_rm() * tx }
}
fn moe_dn_rows(t, arms) -> usize {
    let mmq = (mmq_on(t.fmt) || (t.fmt == 10 && arms & ARM_MMQ_IQ4NL != 0))
              && (tn == 64 || tn == 128) && tx == 16;
    if mmq && mmq_v5() && tn == 128 { 64 } else { 8 * tx }
}
```

At TN=64 the heights stay 128 and no routing changes; at `CHERRY_MOE_TN128=1` they become 64.
ROI #19 (`gu_fuse_q8_arm`, 4712-4714, 5228-5241) and `situ_q8` (4767-4771) intentionally keep their
`mmq_on(dn.fmt)` gate: IQ4_NL-down layers use the plain `situ → x_quant → gemm_moe` chain, so no new
push layout or bit-16 interaction. Update the `K.arms` doc comment at 2267-2271 (bits 17/18).

---

## 4. Verification gates (all must be green before a default flip)

1. **Compile/ISA.** `glslc -O --target-env=vulkan1.3 -Ishaders` + `spirv-val` on both mmq shaders for
   FMT=6/7/8/10; `cargo build --release -p cherry-inkling2-vulkan` with 0 warnings;
   `RADV_DEBUG=shaderstats`: LDS ≤ 28,672 B (IQ2 v4), ≤ 16,384 B (IQ4NL v5), ScratchSize 0, VGPR ≤ 128.
   One static `dotPacked4x8EXT` per 32-K body; no `OpSDot` where the old branch was.
2. **Selftest, `selftest --filter gemm_mmq`.** Add to the case table (`selftest.rs:49-60`), with the
   existing `gemm2` oracle (`dq.glsl`) and `bad == 0` gates:
   `(6,true,1,4,32,0)`, `(6,true,0,4,32,0)`, `(7,true,1,4,32,0)`, `(7,true,0,4,32,0)`,
   `(8,true,1,4,32,0)`, `(8,true,0,4,32,0)`, `(10,true,0,4,32,8)` (v5 RM=8).
   v4 gate `rel <= 0.025` (existing), v5 down gate `rel <= 1.0e-2`; wave32 twin bit-diff == 0.
3. **Byte-level oracle, new filter `iq2_iq4nl_dot4`.** For each fmt 6/7/8/10: take a real
   `ffn_*_exps.weight` tensor plus `gguf_dequant::dequant` on its first block; assert the staged
   `Wi` bytes equal `grid_byte × sign` and `Ws` equals `dq.glsl`'s `db`/`d` within 1e-6; assert
   `IQ4NL[t] == KVALUES_IQ4NL[t]` and `max|Wi| ≤ 43` (fmt 6/7/8) / `≤ 127` (fmt 10). Then run the MMQ pipeline on real weights
   with synthetic 40 B Q8_1 X (the `q5k_dot4_check` generator) at `(rows,k) = (2304,2304), (1024,2304),
   (512,2304)`, gate `relL2 < 1e-6`, 0 non-finite, rows 0..31 and rows m-32..m. This is the mandatory
   LUT-vs-dq16 oracle: the `WTf` constant-table attempt failed KL 14.5 with no such test (deadend
   2026-11-28).
4. **SoA parity, `--filter soa`.** Extend `soa_check`'s prefill arm list (685-694) with mmq4 RAW=1
   cases for fmt 6/7/8; canonical bytes vs repacked planes must stay bit-identical. Test both RAW=1
   (default) and RAW=0 (canonical) stage paths.
5. **Decode invariance + KL + ABBA.** `selftest --filter ''` 0 FAIL; `spec-check --widths 0,1,3,7`
   0 mismatches; paired 4,096-token `forward short.tokens` with `CHERRY_MMQ_IQ2=0/1` and
   `CHERRY_MMQ_IQ4NL=0/1` in **separate processes** (or `AUX_NO_REPLAY=1`): mean KL ≤ 2× reference
   self-noise, top-1 ≥ 96 %, NLL delta ≤ 0.02, 0 non-finite; 32k byte-parity where available.
6. **Speed A/B.** `AUX_PROF=1`, `AUX_NO_REPLAY=1`, 4,096 tokens, quiet card, per-format ms for
   `gemm_gate_up` / `gemm_down`; report the measured saving, not the projection below.
7. **Kernel-KB (ground rule 0).** Before writing kernels read `kernel-kb/index.md`, the gfx1030 facts
   and the dead ends. Record `records/2026-12-01_pf-iq2-iq4nl-mmq_attempt01.md` with the full header,
   LDS/VGPR numbers, both A/B gates and verdict; add `index.md` and a `deadends.md` row if rejected.
   Explicitly avoid: GLSL const LUTs (2026-11-23), unvalidated LUT byte layouts (2026-11-28),
   runtime `fmt` branches around `group_dot` (2026-11-30), in-process env sweeps without
   `AUX_NO_REPLAY` (2026-11-27), and tile-height mismatches in `moe_route` (2026-11-25).

---

## 5. Projected saving at 4,096 tok — `[INFERENCE]`, not measured

- Gate_up: 46 visits × 13.69 ms = 629.8 ms → at the IQ3 visit rate (5.63 ms, the user's 2.4×) =
  259 ms. **Save ≈ 371 ms** (range 367–371 depending on whether the 2.4× is applied to the total or
  the per-visit rate). IQ2 blocks are smaller than IQ3 (82/74/66 B vs 98 B per 256 weights), so the
  decode saving could be larger; no claim beyond the measured ratio.
- Down: no per-format AUX_PROF number supplied. Uniform down share at 4,096 tok ≈ 2 × 175.5 ms ×
  (16/96 visits) ≈ 58.5 ms; at the same 2.4× ratio, **≈ 34 ms**. Measure before quoting.
- **Combined ≈ 0.40 s of the prefill GEMM budget at 4,096 tok**, with ~92 % of it from gate_up.
  Zero extra VRAM; decode kernels untouched. Revert condition: any KL/spec-check failure, occupancy
  loss (LDS > 28.7 KiB / 16 KiB), or A/B slower than `gemm2` → keep toggle at 0 and log the dead end.
