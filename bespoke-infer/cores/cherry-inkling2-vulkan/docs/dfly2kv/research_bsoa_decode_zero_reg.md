# BSOA decode zero-regression: diagnosis + fix (RX 6900 XT, gfx1030)

Date: 2026-12-02. Scope: `mmv6.comp` `SOA=2` (block-major BSOA) for `ffn_gate_up_exps`
fmt 9 (IQ3_XXS, K=2304, rows=2304, 128 experts) on the RX 6900 XT. Read-only investigation:
the repository was not modified; every prototype lives in `/tmp/bsoadec` and `/tmp/guprobe`.

**Result: the +0.43 ms/step decode regression is a layout/reader problem, not a BSOA
correctness problem.** Shipped BSOA at RPW=8/LPR=8 is `+20.2 us/visit` at n=1 and
`+259 us/visit` at n=8 versus canonical. A **tile64 BSOA layout + LPR=2/RPW=32 reader +
SGN=1, WAVES=4** is `-7.9 us/visit` at n=1 and parity/slightly better at n=8, while the
prefill BSOA win is unchanged (tile64 is 4.176-4.184 ms vs 4.189-4.193 untiled and
5.005-5.032 shipped RAW=1, same `YHASH`). Zero extra VRAM: the layout is still exactly
2,032,128 B/expert.

---

## 1. Reproduction and diagnosis

### 1.1 Bench rig

`/tmp/bsoadec/vkbench6.c` + `/tmp/bsoadec/mmv6_lpr1.comp` (copy of the HEAD shader with
prototype constants). It drives the real `mmv6` ABI (SITU=1, MOE=1, M=1152 gate rows,
pairs=8/64, 124-B push, 64-lane subgroups, WAVES/WGS/RPW specialization), 29 fmt-9 visits
per "step", a distinct expert per pair and a working set larger than the 128 MB Infinity
Cache (n=1: 232 experts = 471 MB; n=8: 512 experts = 1.04 GB), one full memory barrier per
dispatch (same as `Rec::dispatch`). Best of 10 timed reps; A/B configurations are run in
the same loop, alternating, so clock drift does not bias one side.

Canonical baseline is the actually tuned v27 choice:

```
v27-f9-k2304-m2304-rb882-moe-nb1-situ = 2004
  -> SGN=1, TLDS=1, XLDS=2, UNR=0, WAVES=4, RPW=8 (mmv6_rpw)
```

The shipped BSOA choice in the same cache:

```
v27-f9-k2304-m2304-rb882-moe-nb1-situ-bsoa = 3416
  -> SGN=0, UNR=1, WAVES=16, RPW=8
```

`3416` is itself part of the problem (see 4.3), but even after re-tuning the current
reader is structurally slower.

### 1.2 Measured per-visit time (ms/visit, best of 10)

| configuration | n=1 (29 visits) | n=8 (8 visits) |
|---|---:|---:|
| canonical 2004 (RPW 8, LPR 8) | **0.0598-0.0601** | **0.2958-0.2968** |
| shipped BSOA 3416 (RPW 8, LPR 8, W16/UNR1) | 0.0801-0.0803 (**+20.2 us**) | 0.5552-0.5600 (**+259 us**) |
| BSOA tile64, LPR2/RPW32, W4, SGN1 | **0.0520-0.0521 (-7.9 us)** | **0.2943-0.2963 (parity/-1.6 us)** |
| BSOA tile64, LPR4/RPW16, W8, SGN1 | 0.0517-0.0521 (-8.0 us) | 0.3010 (+4.5 us) |
| BSOA tile64, LPR1/RPW64, W8, SGN1 | 0.0647-0.0800 | 0.2945-0.2953 (parity) |
| BSOA **untiled**, LPR2/RPW32, W4, SGN1 | 0.0561-0.0574 | 0.3053-0.3060 (+9 us) |

29 visits x -7.9 us = **-0.229 ms/step**. The owner's 14.20 -> 14.63 regression is
+14.8 us/visit; the reproduced shipped config is +20.2 us/visit (same direction and
magnitude; the difference is the exact per-visit expert mix). With this fix the predicted
n=1 step is **13.97 ms** (14.20 - 0.229), i.e. the regression is removed and ~0.23 ms is
recovered. If one corrects from the current 14.63 ms BSOA build, the recovery is ~0.82 ms.

### 1.3 Why LPR=8 wastes sectors

With RPW=8 / LPR=8 and SITU=1:

* one 64-lane wave covers **4 gate rows + 4 up rows** (`RPP=4` pairs);
* a 32-lane half-warp covers 4 rows x 8 groups. For one VMEM instruction of `q01[bi]`,
  the gate half touches 4 rows x 4 B = **16 contiguous bytes**; the up half touches
  4 up rows = another 16 B at `row + M`, not adjacent;
* the other 16 B of the same 32-B sector belong to rows `r0+4..r0+7`, which are handled
  by the **next wave** (a different wave/workgroup). So each sector fetch is half-used
  per instruction: ~2x sector/DRAM amplification on `q01`, `q23` and `aux`;
* `d` is `[row][sb]` u16: a half-warp reads 4 x 2 B spread over 54 B (18-B row stride),
  i.e. two sectors for 8 useful bytes.

Canonical row-major avoids this because each row group reads 8 groups inside one 98-B
record: 64 B qs + 32 B aux + broadcast d land in two 64-B lines, and all bytes are used
by the same row. The canonical 8-lane row group is therefore not "uncoalesced"; BSOA's
block-major planes turn the same bytes into half-sector traffic until 8 rows per group
are live.

The owner's `+15 us/visit` is exactly this: ~2x sector traffic on ~1.99 MB of qs/aux per
expert visit plus the scattered `d` plane.

---

## 2. Fix 1 - coalesced lane-per-row readers

The shader already supports `RPIO` (rows per wave). With `LPR = 64/RPW`:

* LPR=8 (shipped): 8 lanes/row, 8 rows/wave, 9 groups/lane, per-lane reduction.
* LPR=4 (RPW=16): 4 lanes/row, 16 rows/wave, 18 groups/lane, two accumulators.
* LPR=2 (RPW=32): 2 lanes/row, 32 rows/wave, 36 groups/lane, four accumulators.
* LPR=1 (RPW=64): 1 lane/row, 64 rows/wave, 72 groups/lane, eight accumulators.

With LPR=2, a 32-lane half-warp covers 16 rows x 2 groups; for one group 16 rows x 4 B =
64 B = **two complete 32-B sectors**. LPR=1 gives 32 rows x 4 B = 128 B per group; LPR=4
gives 8 rows x 4 B = one full sector. All three remove the half-sector waste.

### 2.1 Bit-exactness is not free

A naive one-lane-per-row sum changes the FP association order and is **not** bit-identical
(measured `YHASH 9ffff6516e9d26ea` vs canonical `69e58a45105dcce8`). The shipped LPR=8
kernel reduces as:

```
s_l  = v[8*0+l] + v[8*1+l] + ... + v[8*8+l]        (l = 0..7, sequential)
t_l  = s_l + s_{l^4}                               (subgroupShuffleXor 4)
u_l  = t_l + t_{l^2}                               (xor 2)
out  = u_0 + u_1                                   (xor 1)
```

Reproduce that tree locally. For LPR=2 lane `ib` owns residues `ib, ib+2, ib+4, ib+6`:

```
s0 = sum_j v[8j+ib+0];  s2 = sum_j v[8j+ib+2];
s4 = sum_j v[8j+ib+4];  s6 = sum_j v[8j+ib+6];
acc = (s0 + s4) + (s2 + s6);     // exactly t_ib, u_ib
// existing `if (LPR >= 2) acc += subgroupShuffleXor(acc, 1)` finishes u0+u1
```

LPR=4 uses `acc = s_ib + s_{ib+4}` then the existing xor2/xor1; LPR=1 builds the whole
tree locally. With these trees the output is **bit-identical to canonical** for n=1, 2, 4
and 8 (hashes below).

### 2.2 Effect of the reader alone (before tiling)

n=1, untiled: LPR=2/W4/SGN1 0.0561-0.0574 ms vs shipped LPR=8 0.0801. That is already a
large win, but n=8 untiled LPR=2 was 0.3053-0.3060 vs canonical 0.2958 (+9 us), so tiling
is needed to make verify free.

---

## 3. Fix 2 - tile64 BSOA layout (the zero-extra-VRAM fix)

### 3.1 Layout

Keep the same three planes and the same total size, but group each 64-row tile:

```
tile t = row / 64,  rt = row % 64,  T = rows / 64
d   : [T][9][64]            u16      (rows*9*2 B)
qs  : [T][72][2][64]        u32      (rows*9*64 B)
aux : [T][72][64]           u32      (rows*9*32 B)
```

Still exactly `41,472 + 1,327,104 + 663,552 = 2,032,128 B/expert`; `soa_a=41,472`,
`soa_b=1,368,576` are unchanged. The pure permutation is:

```text
tile = row / 64; rt = row % 64
d[tile][s][rt]            = block[row][s].d
qs[tile][s*8+ib][h][rt]   = block[row][s].qs[4*ib + 4*h .. +4]
aux[tile][s*8+ib][rt]     = block[row][s].aux[4*ib .. +4]
```

### 3.2 Why this is the right granularity

* the prefill tile owns 64 gate rows (`m0 = gx*64`) plus their 64 up rows
  (`row_addr(r) = m0 + r` or `p.M + m0 + r`). A 64-row tile is therefore exactly one
  prefetch tile per half; `bsoa_load` still reads 64 consecutive dwords (256 B) per
  `(bi,h)` and 64 consecutive u16 (128 B) of `d` - coalescing is unchanged, only the base
  offset moves.
* the decode reader at LPR=2 reads 16 rows per group = 64 B; `d` = 16 x 2 B = 32 B = one
  full sector. At LPR=1 it is 32 rows = 128 B / 64 B.
* all four streams for a tile (`d`, `q01`, `q23`, `aux`) now live inside 56,448 B. This is
  what removes the remaining n=8 gap: untiled LPR2 was +9 us at n=8; tiled LPR2 is
  parity/-1.6 us. DRAM page locality across the four plane streams matters at 64 pairs,
  not at 8.

### 3.3 Prefill check (same lattice, `gemm_mmq_gu_q8.comp`)

Probe: `/tmp/guprobe/vkbench4t`, fmt 9, 2048 tokens, 128 experts, 310 items, RN=4,
TX=16, TK=32, best of 8, three interleaved rounds:

| prefill variant | best_ms (2048 tok) | YHASH |
|---|---:|---|
| shipped RAW=1 canonical (`gu9.spv`) | 5.0054 / 5.0073 / 5.0321 | `cd80cfcfe4a4be00` |
| BSOA untiled (`gu_bsoa_pf2.spv`) | 4.1890 / 4.1929 / 4.1925 | `cd80cfcfe4a4be00` |
| **BSOA tile64** (`gu_tile64.spv`) | **4.1816 / 4.1758 / 4.1838** | `cd80cfcfe4a4be00` |

Tile64 is bit-exact and 0.5-1.0 % faster than the untiled BSOA; the -56 ms prefill win is
preserved (the probe delta is -0.82 ms per 2048-token dispatch).

---

## 4. Fix 3 - tune candidates (WAVES / TLDS / SGN / UNR / XLDS)

All arms were bit-identical; only speed changes.

| arm | n=1 delta vs best | n=8 delta vs best | verdict |
|---|---:|---:|---|
| TLDS=0 (codebook through cache) | much worse | 0.456 vs 0.303 | keep TLDS=1 |
| SGN=0 (mask x) | +6..7 us at n1 (tile64 LPR2) | +14 us at n8 (LPR1) | **use SGN=1** |
| UNR=1 (unrolled) | neutral/- | 0.331 vs 0.303 (LPR1) | keep UNR=0 |
| XLDS=0 (x from global) | neutral | 0.333 vs 0.303 | keep XLDS=2 |
| WAVES=2/4/8 | LPR2: W4 best, W2 +3 us, W8 +10 us | LPR2 W4 parity; LPR1 W8 parity | **WAVES=4 with LPR2** |

Important: the existing BSOA tune entry `3416` (W16 + UNR1 + SGN0) is pathological:
0.0801 ms/visit at n1 and 0.555 ms at n8. Do not let a fresh tune replay it. The proposed
configuration is fixed (or forced after any sweep), not left to the old key.

---

## 5. Recommended configuration (single config, no per-n branch)

```
layout   : tile64 (Section 3)
RPW      : 32      (LPR = 2)
WAVES    : 4       (WGS = 256)
SGN      : 1
TLDS     : 1
XLDS     : 2
UNR      : 0
grid.x   : ceil(2304 / (32*4)) = 18
grid.z   : pairs (8 at n=1, 64 at n=8)
```

Measured: n=1 **0.0520 ms/visit** vs canonical **0.0599** (-13.2 %); n=8 **0.294-0.296**
vs canonical **0.296-0.297** (parity). Predicted `bench-ram 32768`: **13.97 ms/step**
(14.20 - 29*7.9 us), or ~13.8 ms when correcting the current 14.63 ms build.

SGN=1 is worth another 6-15 us/visit and is already the canonical choice; it costs
nothing and is bit-identical.

### 5.1 Engine changes (concrete)

`model.rs` - replace the fmt-9 BSOA permutation body:

```rust
let tile = row / 64;
let rt = row % 64;
dst[((tile * sb + s) * 64 + rt) * 2..][..2].copy_from_slice(&p[0..2]);
for ib in 0..8 {
    for h in 0..2 {
        let di = a + (((tile * sb * 8 + s * 8 + ib) * 2 + h) * 64 + rt) * 4;
        dst[di..di + 4].copy_from_slice(&p[2 + 8 * ib + 4 * h..6 + 8 * ib + 4 * h]);
    }
    let di = b + ((tile * sb * 8 + s * 8 + ib) * 64 + rt) * 4;
    dst[di..di + 4].copy_from_slice(&p[66 + 4 * ib..70 + 4 * ib]);
}
```

`soa_layout_block` does not change (same plane sizes and offsets).

`mmv6.comp` - `group_dot_bsoa` tile addressing + LPR2 tree:

```glsl
uint dmp = p.K >> 8u;                 // 9 superblocks
uint tile = row >> 6u;                // /64
uint rt   = row & 63u;
uint didx = (tile * dmp + sb) * 64u + rt;
uint q0   = ((tile * dmp * 8u + bi) * 2u) * 64u + rt;
uint q1   = q0 + 64u;
uint ai   = (tile * dmp * 8u + bi) * 64u + rt;

// SOA == 2 branch, LPR == 2:
float s0 = 0.0, s2 = 0.0, s4 = 0.0, s6 = 0.0;
for (uint j = 0u; j < G; j += 8u) {
    s0 += group_dot_bsoa(wbase, ridx, j + ib + 0u);
    s2 += group_dot_bsoa(wbase, ridx, j + ib + 2u);
    s4 += group_dot_bsoa(wbase, ridx, j + ib + 4u);
    s6 += group_dot_bsoa(wbase, ridx, j + ib + 6u);
}
acc = (s0 + s4) + (s2 + s6);   // xor-1 is applied by the existing LPR>=2 reduction
```

`gemm_mmq_gu_q8.comp` - same three indices in `bsoa_load` (and in the `SOA == 2` arm of
`stage`, if that path is compiled):

```glsl
uint tile = wrow / 64u, rt = wrow - tile * 64u;
uint qidx = ((tile * (p.K >> 8u) * 8u + bi) * 2u + h) * 64u + rt;
uint aidx = (tile * (p.K >> 8u) * 8u + bi) * 64u + rt;
uint didx = (tile * (p.K >> 8u) + sb) * 64u + rt;
```

`tune.rs` / `engine.rs` - force the BSOA fmt-9 spec instead of replaying `3416`:

```rust
let bsoa = t.soa.is_some_and(|s| s.c == SOA_BLOCK) && t.fmt == 9;
let (rpw, wv, sgn) = if bsoa {
    (32usize, 4u32, 1u32)                       // fixed, not tuned
} else {
    (gpu::mmv6_rpw(t.fmt, t.k()), wv, if base == 2000 { 1 } else { 0 })
};
let mut spec = gpu::mmv6_spec_full(t.fmt, moe, t.k(), wv, Some(true), 0, 2, sgn, sorted, situ);
if bsoa { spec[10] = rpw as u32; }              // constant_id 10 == RPIO
// grid: t.rows().div_ceil(rpw * wv as usize)
```

In `mmv_moe` / `mmv_moe_situ`, **skip `mmv6_min_wgs` and the `BSOA -> WAVES >= 2` clamp
when `bsoa`**: with RPW=32/W4 the n=1 grid is 18 WGs/pair x 8 = 144, below the 160-WG
`dense_wgs_min`, so `mmv6_min_wgs` would silently drop to WAVES=2/1 and reintroduce the
n=1 underfill. Keep the `-bsoa` key (no `CANDIDATES_VERSION` bump); add `-tile64` to the
key or force the spec so a cached `3416` is never replayed against tile bytes.

---

## 6. Verification and bitwise evidence

All BSOA hashes equal canonical exactly (same per-row FP expression tree, same order):

| case | canonical | tile64 fix |
|---|---|---|
| n=1, 1 visit (8 experts) | `69e58a45105dcce8` | `69e58a45105dcce8` |
| n=1, 29 visits (232 experts) | `f00864577891cb3a` | `f00864577891cb3a` |
| n=2 | `da56f6cf3ae7f81d` | `da56f6cf3ae7f81d` |
| n=4 | `4f8f63087ee5e96a` | `4f8f63087ee5e96a` |
| n=8, 1 visit | `66e2933a82400270` | `66e2933a82400270` |
| n=8, 8 visits | `5fab9ad774d142f6` | `5fab9ad774d142f6` |
| prefill 2048 tok | `cd80cfcfe4a4be00` | `cd80cfcfe4a4be00` |

Negative control for the reduction tree: the naive LPR=1 sum (before adding the local
xor4/xor2/xor1 tree) produced `9ffff6516e9d26ea != 69e58a45105dcce8`, proving the tree is
required and that the final hashes are not tautological.

Shader stats (RADV, tile64 LPR2 W4 SGN1): VGPR 56, SGPR 108, 0 spills, LDS 12,288 B,
18 subgroups/SIMD. Shipped BSOA 3416 also 56 VGPR / 18 subgroups; the win is traffic,
not occupancy.

---

## 7. IQ2 fmt 6/7/8 transfer

The tile formula generalizes by element width (matching `model.rs::repack_expert_bsoa_iq2`):

| fmt | d | q plane | aux plane |
|---|---|---|---|
| 6 IQ2_XXS | `[T][9][64]` u16 | `[T][72][2][64]` **u16** | `[T][72][64]` **u32** |
| 7 IQ2_XS | `[T][9][64]` u16 | `[T][72][2][64]` **u32** | `[T][72][64]` **u8** |
| 8 IQ2_S | `[T][9][64]` u16 | `[T][72][2][64]` **u32** | `[T][72][64]` **u16** |
| 9 IQ3_XXS | `[T][9][64]` u16 | `[T][72][2][64]` u32 | `[T][72][64]` u32 |

Plane sizes are unchanged from `soa_layout_block`, so the zero-VRAM property holds for
all four. The same LPR=2 tree applies (G=72 for K=2304 in every one). `mmv6.comp` at HEAD
has a BSOA branch only for fmt 9; porting the fmt 6/7/8 decode branches is mechanical
(the SOA=1 `group_dot_soa` already has them), and the win mechanism is identical. Prefill
BSOA for fmt 6 already hash-matched canonical in the earlier probe
(`3cf09371027182a2` in both layout 0 and layout 2), so the tile index change is the only
new piece; it must be re-gated once for fmt 6/7/8 prefill hashes.

---

## 8. Risks / limits

* `tile64` is tied to `ff % 64 == 0` (already a boot invariant) and row tiles of 64;
  `p.M` for this model is 1152 (=18 tiles). A model with `ff % 64 != 0` is already
  rejected by the BSOA boot gate.
* The fixed BSOA spec bypasses the autotuner. That is deliberate: the tuner's cold pool
  and candidate set produced `3416`, which is worse than canonical at both batch sizes.
  If a future tune is desired, keep the `-tile64` key and constrain candidates to
  RPW in {16,32,64}, WAVES in {2,4,8}, SGN=1, TLDS=1, XLDS=2, UNR=0.
* The n=8 measurement uses 8 visits x 512 distinct experts (1.04 GB streamed per rep),
  not the full 29 x 64 = 3.8 GB. Each visit touches disjoint experts and the pool is 8x
  the 128 MB Infinity Cache, so every visit is cold like the production step; the absolute
  ms is per-visit and scales linearly.
* All results are gfx1030 / RADV. The layout is hardware-agnostic; the sector arguments
  assume 32-B sectors / 128-B lines (RDNA2 and later).

## 9. Reproduce

```bash
# decode (prototype tree/tile shader)
cd /tmp/bsoadec
./vkbench6 --spv mmv6_lpr1.spv --layout 0 --ntok 1 --visits 29 --nexp 232 --reps 10 --waves 4 --rpio 8 --sgn 1
./vkbench6 --spv mmv6_lpr1.spv --layout 2 --ntok 1 --visits 29 --nexp 232 --reps 10 --waves 4 --rpio 32 --btile 64 --sgn 1
./vkbench6 --spv mmv6_lpr1.spv --layout 2 --ntok 8 --visits 8  --nexp 512 --reps 10 --waves 4 --rpio 32 --btile 64 --sgn 1

# prefill (tile64 variant of gemm_mmq_gu_q8)
cd /tmp/guprobe
./vkbench4t --spv gu_tile64.spv --spec 9,1,16,4,32,1,1,0,0,1,2,64 --layout 2 --btile 64 \
            --grid 18,0,1 --ntok 2048 --reps 8 --raw 0 --soa 2
```

Artifacts: `/tmp/bsoadec/{vkbench6.c,mmv6_lpr1.comp,mmv6_base.spv,mmv6_lpr1.spv}`,
`/tmp/guprobe/{vkbench4.c,gu_tile64.comp,gu_tile64.spv}`. Repository untouched.
