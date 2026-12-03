# attn_pf LOWREG (bit 23): VGPR headroom, ≤32 KiB LDS, relb traffic cut

Target: `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp` (309 lines) and its
engine dispatch in `engine/src/engine.rs` (L4395-4450), selftest fixture in `engine/src/selftest.rs`
(L5745-5860).

Arm: replay bit `23` (`ARM_ATTN_PF_LOWREG`), env `CHERRY_ATTN_PF_LOWREG` (0 = HEAD, 1 = inline-bias
lowreg, 2 = Tb lowreg; default **0**), shader specialization constant id 6.
All numbers below are **measured**, not estimated, unless marked `[EST]`. Every measurement was taken
with this box's toolchain (Mesa 26.0.8-1ubuntu0.3, RADV NAVI21, ACO) via `RADV_DEBUG=shaderstats`; see §9
for the exact repro.

---

## 0. TL;DR and one correction to the brief

| | HEAD (production spec) | LOWREG=2 (production spec) |
|---|---|---|
| Pre-Sched VGPRs | **127** | **111** |
| Scheduled VGPRs | 128 | 128 |
| Spilled VGPRs / Scratch | 0 / 0 | 0 / 0 |
| LDS (true bytes) | 16,604 | 24,924 |
| Workgroups / CU (gfx1030) | **2 (already)** | 2 + 14 VGPR margin |
| relb global bytes (96 visits @4096) | 33.83 GB | **1.21 GB** (−96.4 %) |
| Static ISA instructions | 3,972 | 4,083 (+2.8 %) |

**The 172-VGPR figure is not reproducible at HEAD on this toolchain.** `attn_pf.comp` at HEAD compiles
to **123 pre-sched VGPRs** for block formats and **127** for the shipped `kvarn6 +
CHERRY_ATTN_PF_F16=1` production spec (23 spec shapes measured, §1; the maximum anywhere is 134, KVarN
2-bit) — i.e. the kernel is *already* at 2 WG/CU (VGPR 128 × 256 threads × 2 = 65,536 = the whole CU
register file), with 0 spills. The KB row (`kernel-kb/deadends.md`, 2026-12-01, "Pre-Sched 172 / 240
VGPRs (one workgroup per CU)") is either a pre-`kv_row32` / older-ACO measurement or was taken on the
DOT4 branch's own baseline; it is not the count the shipped shader gets today. Consequence for planning:

* the "double occupancy for 60-110 ms" projection in
  `scratch/research_attn_and_dense_gemm.md` (§1, "Reduce VGPRs to allow 2 WG/CU") is **not available**
  — it is already taken;
* there is exactly **one** spec shape that still exceeds 128 and loses a workgroup: KVarN **2-bit**
  (`KQ = 12`) at **134** pre-sched → **152** scheduled → 1 WG/CU. LOWREG=1/2 fixes it to 118/128;
* the real remaining lever at this kernel is **bytes**, and relb is 33.83 of the 86.20 GB the audit
  attributes to one 4096-token prefill (39 %). LOWREG cuts it 28× to 1.21 GB.

So the deliverable is unchanged in shape (bit 23, env flag, spec constant, ≤128 VGPR, 0 spills,
≤32 KiB LDS, both layer classes), but its value is (a) a 14-VGPR safety margin so 2 WG/CU cannot be
lost by the next lever, (b) the kvarn2 1→2 WG/CU fix, (c) the relb traffic cut. §7 brackets the ms win
honestly: **−5 to −104 ms, central −35 ms (275.14 → ~240 ms)**, decided by the A/B in §9, not by a model.

---

## 1. Re-measured baseline (all shipped spec shapes)

Repro: `glslc -O --target-env=vulkan1.3 -Ishaders` (build.rs verbatim) + a compute pipeline with a 256-B
push range and `requiredSubgroupSize` = 64 (wave64), 32 (wave32 / FP16 builds), `RADV_DEBUG=shaderstats
MESA_SHADER_CACHE_DISABLE=1`. `LDS true` = analytic (`Ks + Vs + Ks16 + Vs16 + Tb + AKS/BKS/CVS + LRL`);
shaderstats **floors the reported LDS size to a 4 KiB multiple**, so trust `LDS true` for the 32 KiB test.

### Shipped recipe = `kvarn_hi` (README "Best Known Default"), i.e. production

| KQ,VQ,KVB,VVB | FP16 | SRC32 | LOWREG | PreSched | Sched | Spill | LDS rep | LDS true | instr |
|---|---|---|---|---|---|---|---|---|---|
| 16,16,7,7 (kvarn6 full) | 1 | 0 | 0 | 127 | 128 | 0 | 16384 | 16604 | 3972 |
| 16,16,7,7 | 1 | 0 | 1 | 113 | 128 | 0 | 20480 | 20640 | 4753 |
| 16,16,7,7 | 1 | 0 | 2 | **111** | 128 | 0 | 24576 | 24892 | 4083 |
| 14,14,7,7 (kvarn4 full) | 1 | 0 | 0 | 125 | 128 | 0 | 16384 | 16604 | 3945 |
| 14,14,7,7 | 1 | 0 | 1 | 113 | 128 | 0 | 20480 | 20640 | 4726 |
| 7,7,7,7 (swa = f16) | 1 | 0 | 0 | 121 | 128 | 0 | 13312 | 13532 | 3077 |
| 7,7,7,7 | 1 | 0 | 1 | 113 | 128 | 0 | 17408 | 17568 | 3867 |
| 7,7,7,7 | 1 | 0 | 2 | **105** | 128 | 0 | 21504 | 21820 | 3197 |

### `balanced` block recipe (the audit's assumption; also the selftest fixtures)

| KQ,VQ,KVB,VVB | FP16 | SRC32 | LOWREG | PreSched | Sched | Spill | LDS rep | LDS true | instr |
|---|---|---|---|---|---|---|---|---|---|
| 2,2,7,7 (q6_0) | 0 | 1 | 0 | 123 | 128 | 0 | 22528 | 22716 | 4891 |
| 2,2,7,7 | 0 | 1 | 1 | 112 | 128 | 0 | 26624 | 26752 | 5543 |
| 2,2,7,7 | 0 | 1 | 2 | **106** | 128 | 0 | 30720 | 31036 | 4931 |
| 1,1,1,1 (q8_0) | 0 | 0 | 0 | 123 | 128 | 0 | 22528 | 22716 | 3494 |
| 1,1,1,1 | 0 | 0 | 1 | 112 | 128 | 0 | 26624 | 26752 | 4142 |
| 1,1,1,1 | 0 | 0 | 2 | 106 | 128 | 0 | 30720 | 31036 | 3534 |
| 5,4,5,4 (q4_1/q4_0) | 0 | 1 | 0 | 123 | 128 | 0 | 22528 | 22716 | 3691 |
| 5,4,5,4 | 0 | 1 | 2 | 106 | 128 | 0 | 30720 | 31036 | 3731 |
| 2,2,7,7 | 1 | 0 | 2 | 105 | 128 | 0 | 21504 | 21820 | 4565 |

### KVarN, FP32 staging (`CHERRY_ATTN_PF_F16=0`)

| KQ,VQ,KVB,VVB | LOWREG | PreSched | Sched | Spill | LDS rep | LDS true | instr |
|---|---|---|---|---|---|---|---|
| 14,14,7,7 (6-bit) | 0 | 125 | 128 | 0 | 25600 | 25788 | 4363 |
| 14,14,7,7 | 1 | 112 | 128 | 0 | 29696 | 29824 | 4987 |
| 14,14,7,7 | 2 | 109 | 128 | 0 | 33792 | **34108** | 4378 |
| **12,12,7,7 (2-bit)** | 0 | **134** | **152** | 0 | 25600 | 25788 | 4477 |
| 12,12,7,7 | 1 | 118 | **128** | 0 | 29696 | 29824 | 5182 |
| 12,12,7,7 | 2 | 118 | 128 | 0 | 33792 | 34108 | 4573 |

Two facts drive the design:

1. `Sched VGPRs == 128` for every shape RADV can fit — RADV computes `num_waves = 8` (2 WGs × 4
   wave64 / 8 wave32) and ACO clamps the allocation to 512 waves-copies / 4 = 128 VGPRs, spilling only
   if the pre-sched count cannot be scheduled inside that. So the operative limit is **pre-sched ≤ 128**
   (then sched = 128, spills = 0, 2 WG/CU). At 134 ACO gives up the clamp and lands on 152 → 1 WG/CU.
2. LOWREG must therefore target pre-sched ≈ 110, not "just under 128": the 2-WG decision is made by a
   register allocator that needs slack, and every future lever (another staged table, an index fix)
   spends from the same budget.

---

## 2. Live-range breakdown of `attn_pf.comp`

Thread model: 256 threads, 4 lanes per query, `3u*RT = 63` queries per workgroup (21 rows × 3 query
heads of kv head `g`; 252 live threads, 4 idle), each lane owns 32 of the 128 head dims (8 × vec4).
One thread = one (query, dim-slice) for the whole visit; `qi = t>>2`, `sl = t&3`.

### 2.1 Persistent across the whole `kb` loop (the irreducible core)

| item | source | VGPRs | notes |
|---|---|---|---|
| `qv[8]` | L107 | 32 | f32 query slice; reloading per block costs 8 vec4 LDG/block/lane — do not |
| `acc[8]` | L114 | 32 | f32 output accumulator, 32 dims |
| `rq[4]` | L118-119 | **16** | relb vector, **identical in the 4 lanes of a query** → replicated 4×, pure LDS material |
| `m`, `l`, `snk` | L116,120 | 3 | softmax running state |
| ints `qi,sl,ri,hj,r,live,pos,lo` | L104-119 | 6-9 | mostly lane-varying (VALU), some SGPR |
| push-constant bases (`p.q,p.r,p.base,...`) | `scalar` block | 0 | SGPRs |
| **subtotal** | | **≈ 91** | LOWREG: **≈ 75** |

`qv + acc = 64` is 52 % of the 123 measured pre-sched registers and is *not* removable: see §8 for the
measured/derived rejections of storing either in LDS (32 KiB each) or moving to 2 lanes per query.

### 2.2 Phase-local peaks

| phase | live set | VGPRs |
|---|---|---|
| staging (block formats) | `v[8]` (8) + `kv_row8` temps (lo4/hi/d/mn ≈ 4) + `kv,key,kpos,l8,idx` (5) + `kpos<khi` addressing (≈5) | **+22** |
| staging (KVarN) | `v[8]` + `la,lb,ba,bb` (16) + `cs,av,bv` (3) + `w` uvec4 + `xw` (5) + `tl`/`cb` u64 (4) + `h,crow,l8,kv,key` (5) + `kvn_codes8` window (4) | **+45** |
| bias (HEAD, L216-237) | `acc0` (1) + `bb` vec4 (4) + `dist,key,kpos` (3) | +8 |
| phase 1 (score) | `sc[16]` (16) + `d,s,m_blk,any_valid,key,kpos` (6) | +22 |
| phase 2 (value) | `pp` + transient Vs vec4 + `sc` reads | +6 |

Peak = §2.1 + §2.2:

* block formats: 91 + 22 = **113** `[EST]`, measured **123** (ACO scheduling slack, shared temporaries);
* KVarN: 91 + 45 = **136** `[EST]`, measured **125** (f32) / **127** (f16) / **134** (2-bit).

The KVarN staging phase is the peak, which is why the 2-bit build (widest code window, `kvn_codes8`
generic path) is the only one that breaks 128.

### 2.3 Measured elasticity (the numbers the design is built on)

Removing the *single* item `rq[4]` (16 nominal VGPRs) moved pre-sched by:

| spec | HEAD | LOWREG=1 (rq → LDS, Tb dropped) | Δ |
|---|---|---|---|
| 2,2,7,7 f32 | 123 | 112 | **−11** |
| 16,16,7,7 f16 | 127 | 113 | **−14** |
| 12,12,7,7 f32 | 134 | 118 | **−16** |
| 7,7,7,7 f16 (SWA) | 121 | 113 | **−8** |

i.e. the binding constraint really is the persistent set, and the realized gain is 8-16 VGPRs depending
on how much slack ACO had. Adding the LDS-staged relb rows (address + index registers, §5) costs back
+0 VGPRs in variant 1 (measured) and +5 in variant 2 (`Tb` index/addressing kept; 106 vs 111).

---

## 3. Occupancy math (gfx1030, RX 6900 XT)

| limit | HEAD production | LOWREG=2 production | 2 WG/CU needs |
|---|---|---|---|
| VGPR: 65,536 per CU | 128 × 256 = 32,768 | 32,768 | ≤ 32,768 per WG ✅ |
| LDS: 65,536 per CU (gfx10 = 64 KiB) | 16,604 | 24,924 | ≤ 32,768 per WG ✅ |
| wave slots: 16 wave32 (4 per SIMD32) | 2 WG × 8 = 16 | 16 | ≤ 16 ✅ |
| SGPR: no arm spills | SGPRs 108 (pre-sched 80), Spilled SGPRs 0 | same | — |

* gfx1030 wave64: 4 waves/WG, 4 wave slots per SIMD32 → 2 WGs = 8 waves = 2/SIMD.
* gfx1030 wave32 (the FP16 build, `pipe_w32`): 8 waves/WG → 2 WGs = 16 waves = 4/SIMD = the slot limit.
  **Do not add a third WG expectation**: 16 wave32 slots is the architectural maximum.
* LDS truth check for the tightest arm (variant 2, f32 + block formats): 31,036 × 2 = 62,072 ≤ 65,536 ✅.
  Variant 2 + f32 + KVarN = 34,108 → 68,216 ✗ → 1 WG/CU; hence the dispatch clamp in §6.4.

---

## 4. Transform design

Two edits, both bit-exact by construction (identical FMA order and identical operand values):

### T1 — per-query relb vector `rq[4]` moves to LDS
`rq` is a function of `qi` only (the 4 lanes of a query load the same 16 floats). Store it once per query
in LDS (the `sl == 0` lane writes), read it as a 4-lane broadcast. Removes 16 persistent VGPRs, adds
`64 × 5` vec4 = 5,120 B of LDS. Stride 5 vec4 (80 B) → bank = `(qi*20 + 4i + j) mod 32`, period 8 in `qi`,
i.e. 2-way conflict at worst across the 16 distinct `qi` of a wave (stride 4 vec4 would be 8-way: the
64 B stride maps 16 queries onto 2 banks — rejected).

### T2 — the block's relb rows move to LDS, indexed by `dist − dlo`
The bias needs `relb[min(pos − kpos, extent)]` for every (query, key). Within one key block and one
segment,

```
dist ∈ [ max(0, pos_first − (kb+KB−1)), min(extent−1, pos_last − kb) ]
```

and `pos_last − pos_first ≤ RT − 1 = 20` (positions of a segment are consecutive), so the whole block
needs **at most 36 distinct 64-B rows**, not `63 queries × 16 keys = 1008` lookups:

```
dhi = min(pos_last − kb, extent − 1)
dlo = min(max(0, pos_first − (kb + KB − 1)), dhi)
rows = dhi − dlo + 1 ≤ KB − 1 + RT = 36        (table sized 40)
```

Staged by 160 threads as one vec4 load each (`rr = t>>2`, `e = t&3`), into a 40 × 5 vec4 = 3,200 B table.
Global relb bytes per (tile, block, kv-head) fall from `63×16×64 B = 64.5 KiB` to `36×64 B = 2.25 KiB`
(28.7×). Across the 8 kv-head workgroups the same rows are read in the same instant → L2 hit, so the
DRAM-side relb cost collapses to ~0.15 GB. Note the rows are *contiguous* (`dist` consecutive), so each
staged row is a 64-B burst from an L1-resident 64 KiB table (`extent = 1024`).

**Barrier discipline (must hold exactly):**
* `Tb`/`RB` staging is written after the K/V staging loop and before the existing
  `barrier()` at L238, i.e. in the same epoch as the K/V stores — no new barrier, no new epoch;
* the reads happen in phase 1 (L249-264) after that barrier;
* the next iteration's `barrier()` at L127 orders the overwrite;
* the `RQ` write (T1) happens once per segment before the `kb` loop and is ordered by the L127 barrier;
* the staging block contains **no barrier and no subgroup op** (uniform control flow, `t < 160u`).

**Span guard (correctness belt, cheap):** if a future tick ever breaks the consecutive-position
invariant, `dhi − dlo` can exceed 39. The read path is therefore
`if (dist − dlo < 40u) LDS else global V4(p.relb + dist*64)`; the guard never fires under the
documented contract and costs one predicate per key.

### T3 — where the bias dot lives (the two arms of the bit)

* **LOWREG = 1 (inline bias).** Drop `Tb` entirely; compute `bias = Σ rq[i]·relb_row[i] − snk` inside
  the phase-1 key loop, i.e. 4× replicated across the lanes of a query (the *other* 3 lanes previously
  read the value the owning lane had written). Cost: +192 FMA and +12 vec4 LDS reads per lane-block
  (+30.8 G FMA over a 4096 prefill = +19 % of the kernel's 164 G FMA, but the kernel runs at 5.2 % of
  FP32 peak, so this is issue-slot noise). Frees `Tb` (4,284 B). Static +13 %. **Use for: f32 + KVarN**,
  where keeping `Tb` would breach 32 KiB.
* **LOWREG = 2 (Tb kept, LDS operands).** Keep the separate bias phase and `Tb`, but read both operands
  from LDS (`LRL[qi*5+i]`, `LRL[320 + (dist−dlo)*5 + i]`) instead of global. Bias work stays amortized
  over 4 lanes, so +0 arithmetic; only 16 `DS_READ.128` replace 16 `LDG.128` per lane-block. Static
  +2.8 %. **Use for: every FP16 build (production) and f32 + block formats.**

Why both: variant 2 is the cheaper dynamic arm but its LDS does not fit with `f32 staging + KVarN`
(34,108 B > 32,768 B). The dispatch clamps 2→1 for exactly that combination (§6.4); the shader carries
both paths behind the one spec constant.

### Arithmetic identity (why this is bit-exact and not merely equivalent)

```
HEAD:     Tb[qi][key] = acc0 − snk ;   s = d·p.scale + Tb[qi][key]
LOWREG=1: bias = acc0 − snk        ;   s = d·p.scale + (acc0 − snk)     // same 16 FMAs, same order
LOWREG=2: Tb[qi][key] = acc0 − snk ;   s = d·p.scale + Tb[qi][key]     // unchanged, operands from LDS
```

`acc0` is the same 16 sequential `acc0 += rq[i].x·b.x … acc0 += rq[i].w·b.w` in the same `i` order with
bit-identical `rq`/`relb` values, and the `d·scale + (…)` shape is unchanged, so ACO contracts the same
`v_fma_f32`. The 4-lane replication in variant 1 is deterministic (identical instruction sequence,
identical inputs).

---

## 5. Exact code

### 5.1 Shader: declarations (attn_pf.comp L31, L51, L58-60 region)

```glsl
layout(constant_id = 5) const uint SRC32 = 0u;
// Bit-23 arm: 0 = HEAD, 1 = rq/relb in LDS + inline bias (Tb dropped), 2 = rq/relb in LDS, Tb kept.
layout(constant_id = 6) const uint LOWREG = 0u;
...
shared float Tb[LOWREG != 1u ? 3u * RT : 1u][LOWREG != 1u ? KB + 1u : 1u];
// [0,320) = RQV (64 queries × 4 relb vec4, 80 B stride) ; [320,520) = RB (40 rows × 5 vec4)
shared vec4 LRL[LOWREG != 0u ? 520u : 1u];
```

`LOWREG = 0` reproduces HEAD byte-for-byte: measured identical static instruction count (4,891 /
3,972 / 3,494 for the three reference shapes) and identical *reported* LDS; the 1×1 `LRL` placeholder
adds 16 B of true LDS that no occupancy decision can see.

### 5.2 Shader: rq store (replaces L118-119)

```glsl
vec4 rq[LOWREG == 0u ? 4u : 1u];
if (LOWREG == 0u) {
    for (uint e = 0u; e < 4u; ++e) rq[e] = live ? V4(p.r + uint64_t(r) * 384u * 4u).v[(g * 3u + hj) * 4u + e] : vec4(0.0);
} else if (sl == 0u && live) {
    for (uint e = 0u; e < 4u; ++e) LRL[qi * 5u + e] = V4(p.r + uint64_t(r) * 384u * 4u).v[(g * 3u + hj) * 4u + e];
}
```

### 5.3 Shader: per-block `dlo/dhi` + row staging (new, immediately after L127 `barrier()`)

```glsl
uint dlo = 0u, dhi = 0u;                       // declared with kb_lo/kb_hi, before the loop
...
for (uint kb = kb_lo; kb < kb_hi; kb += KB) {
    barrier();
    if (LOWREG != 0u) {
        uint klast = kb + KB - 1u;
        uint first = pos_first > klast ? pos_first - klast : 0u;
        uint last  = pos_last  > kb    ? pos_last  - kb    : 0u;
        dhi = p.extent > 0u ? min(last, p.extent - 1u) : 0u;
        dlo = min(first, dhi);
        if (t < 160u) {                        // 40 rows × 4 vec4
            uint rr = t >> 2u, e = t & 3u;
            LRL[320u + rr * 5u + e] = (p.extent > 0u && first <= dhi && rr <= dhi - dlo)
                ? V4(p.relb + uint64_t(dlo + rr) * 64u).v[e] : vec4(0.0);
        }
    }
```

### 5.4 Shader: bias phase (L216-237) — variant 2 uses LDS operands, variant 1 compiles it out

```glsl
if (LOWREG != 1u && live) {
    for (uint e = 0u; e < KB / 4u; ++e) {
        uint key = sl * (KB / 4u) + e, kpos = kb + key;
        float bias = 0.0;
        if (kpos <= pos) {
            uint dist = min(pos - kpos, p.extent);
            float acc0 = 0.0;
            if (dist < p.extent) {
                if (LOWREG == 0u) {
                    for (uint i = 0u; i < 4u; ++i) { vec4 bb = V4(p.relb + uint64_t(dist) * 64u).v[i];
                        acc0 += rq[i].x*bb.x; acc0 += rq[i].y*bb.y; acc0 += rq[i].z*bb.z; acc0 += rq[i].w*bb.w; }
                } else if (dist - dlo < 40u) {
                    uint di = 320u + (dist - dlo) * 5u;
                    for (uint i = 0u; i < 4u; ++i) { vec4 a = LRL[qi * 5u + i], b = LRL[di + i];
                        acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w; }
                } else {   // span guard: 4-lane-replicated global fallback, never taken (§4 T2)
                    for (uint i = 0u; i < 4u; ++i) { vec4 a = LRL[qi * 5u + i], b = V4(p.relb + uint64_t(dist) * 64u).v[i];
                        acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w; }
                }
            }
            bias = acc0 - snk;
        }
        Tb[qi][key] = bias;
    }
}
```

### 5.5 Shader: score line (L257)

```glsl
float s;
if (LOWREG != 1u) {
    s = d * p.scale + Tb[qi][key];
} else {
    float acc0 = 0.0;
    uint dist = min(pos - kpos, p.extent);
    if (dist < p.extent) {
        if (dist - dlo < 40u) { uint di = 320u + (dist - dlo) * 5u;
            for (uint i = 0u; i < 4u; ++i) { vec4 a = LRL[qi * 5u + i], b = LRL[di + i];
                acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w; } }
        else { for (uint i = 0u; i < 4u; ++i) { vec4 a = LRL[qi * 5u + i], b = V4(p.relb + uint64_t(dist) * 64u).v[i];
                acc0 += a.x*b.x; acc0 += a.y*b.y; acc0 += a.z*b.z; acc0 += a.w*b.w; } }
    }
    s = d * p.scale + (acc0 - snk);
}
sc[key] = s;
```

Nothing else changes: grid `(n.div_ceil(21), 8, gz)` (L4449), push layout (160 B, L4434 assert),
`ksplit` gate, empty-chunk writes, `sidx` staging, `[[unroll]]` of both key loops (required: keeps
`sc[KB]` in VGPRs — do **not** unroll the `kb` loop or touch that attribute).

---

## 6. Engine wiring

### 6.1 Env flag (new, next to `attn_pf_f16`, engine.rs ~L792)

```rust
/// Bit-23 arm: attn_pf low-register build (rq/relb in LDS). 0 = HEAD, 1 = inline bias (Tb dropped),
/// 2 = Tb kept with LDS operands. Strict 0/1/2, default 0 until the paired A/B lands.
pub fn attn_pf_lowreg() -> u32 {
    static V: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        match std::env::var("CHERRY_ATTN_PF_LOWREG") {
            Ok(v) => match v.trim().parse::<u32>() {
                Ok(x @ (0 | 1 | 2)) => x,
                _ => panic!("CHERRY_ATTN_PF_LOWREG must be 0, 1 or 2 (got {v})"),
            },
            Err(_) => 0,
        }
    });
    *V
}
const ARM_ATTN_PF_LOWREG: u32 = 1 << 23;
```

### 6.2 One predicate for the arm bit and the dispatch (the file's stated invariant, L365-370)

```rust
/// attn_pf's LOWREG spec word for this visit; shared by arms_for and the dispatch so a CB can never be
/// recorded under one predicate and replayed under the other.
fn pf_lowreg(k: &K) -> u32 {
    if pf_visit(k) && k.spec != 2 { attn_pf_lowreg() } else { 0 }     // spec == 2 verify: HEAD pipeline
}
```

### 6.3 `arms_for` (after the `ARM_PF_NO_KVQ` block, L5424-5428)

```rust
if pf_lowreg(k) != 0 { a |= ARM_ATTN_PF_LOWREG; }
```

### 6.4 Dispatch (L4399-4404)

```rust
let mut lr = pf_lowreg(k);
// variant 2 + f32 staging + KVarN = 34,108 B LDS -> 1 WG/CU: fall back to variant 1 (29,824 B)
if lr == 2 && attn_pf_f16() == 0 && (sp[0] >= 12 || sp[1] >= 12) { lr = 1; }
let pspec = [sp[0], sp[1], sp[2], sp[3], attn_pf_f16(), src32 as u32, lr];
```

`pipe`/`pipe_w32` selection is untouched (the wave32 twin is chosen on `attn_pf_f16() != 0`; both arms
are wave32-safe: measured identical VGPR/LDS at `--subgroup 32` and 64).

### 6.5 Selftest fixture (selftest.rs L5768)

```rust
let p = g.pipe("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, crate::engine::attn_pf_f16(), src32 as u32, lr])?;
```

and run the fixture three times (`lr = 0, 1, 2`; skip 2 for f32+KVarN cases), asserting the `part`
buffers are **byte-identical** across arms (`assert_eq!` on the `Vec<f32>` bit patterns) in addition to
the existing CPU-mirror tolerances (m/l rel 1e-3, acc rel 2e-3). This is the regression test that would
catch a broken variant — the tolerance checks alone would not.

### 6.6 Defaults / rollout

1. Land with `CHERRY_ATTN_PF_LOWREG` unset (0) → HEAD code path, zero risk.
2. Enable 2 (or 1 where clamped) in the selftest and in `bespoke-infer/configs/shell-cherry-inkling2.toml`
   only after §9 passes.
3. After a second paired bench at 32768 tokens with ≥3 %, make `2` the code default (keep `=0` as the
   opt-out, matching `CHERRY_ATTN_PF_F16`'s convention).
4. Keep the bit forever: it is in the CB replay key (`arms` u32, `record_key` tuple at L5506) even though
   LOWREG changes no grid, push or dispatch set — the pipeline handle baked into a CB is chosen by this
   word, and future regrids of the arm must not leak across a toggle.

---

## 7. Traffic and ms projection vs 275.14 ms

### 7.1 relb bytes, before → after (4096 tok, chunk 2048, 96 visits; counts from the audit)

| class | visits | pairs | bias pairs (dist<1024) | relb now | relb LOWREG | KV now |
|---|---|---|---|---|---|---|
| full (window 0) | 16 | 201.38 M | 88.09 M | 5.64 GB | 0.20 GB | 12.0 GB |
| SWA (window 1024) | 80 | 440.46 M | 440.46 M | 28.19 GB | 1.01 GB | 39.9 GB |
| **total** | 96 | 641.84 M | 528.55 M | **33.83 GB** | **1.21 GB** | **51.95 GB** |

Modeled total bytes: 86.20 GB → **53.58 GB (−37.8 %)**. Measured effective rate today: 313.4 GB/s.

### 7.2 Three projections (the A/B decides; all three are stated because the mechanism is not yet measured)

| hypothesis | mechanism | full | SWA | total |
|---|---|---|---|---|
| (a) byte-proportional at 313 GB/s | audit's model (relb bytes are DRAM traffic) | 59.7 | 113.0 | **172.7 ms (−102)** |
| (b) relb L1/L2-resident, sector amplification 4× | 33.8 GB × 4 = 135 GB of L2→L1 traffic at ~1.8 TB/s ≈ 75 ms removed; 16 of 20-32 per-lane block LDG instructions disappear | 78-82 | 165-175 | **243-257 ms (−18…−32)** |
| (c) only instruction/L1 pressure | relb = 2/3 of per-block LDG but ~1 % of dynamic instructions | 83-86 | 181-186 | **264-272 ms (−3…−11)** |

Central estimate **−35 ms (275 → ~240 ms)**, ceiling −102 ms, floor −3 ms. Do not quote the ceiling as a
promise: the audit's 61 %-of-peak figure assumes relb is DRAM traffic, and the table is 64 KiB
(`extent = 1024`) so most of it is cache-resident — but the *sector waste* of the current pattern is real
(16-B lane loads at a 64-B stride → 4× amplification), which is what model (b) prices.

The 16 LDG.128 per lane-block that LOWREG removes are 50-80 % of the kernel's per-lane global loads
(staging is 4-16). That is the strongest argument for a real win and the mechanism to watch in the A/B:
if LOWREG=2 beats LOWREG=1, the win is instruction/LDS-side; if they tie and both beat 0, it is the bytes.

### 7.3 What LOWREG does **not** buy

Occupancy. HEAD is already 2 WG/CU for every shipped shape (§1/§3); the only 1-WG case is KVarN 2-bit
(134 → 152), which is not in the shipped recipe (`kvarn4..6`). LOWREG's occupancy value is the **+14-16
VGPR margin** (111-113 vs 127) that keeps the next lever from costing a WG, plus fixing kvarn2 to 118.

---

## 8. Rejected alternatives (so they are not re-litigated)

| idea | why not |
|---|---|
| KB 16 → 32 | `sc[32]` = +16 VGPR and staging doubles to ~51 KiB → 1 WG/CU on LDS; audit already prices it negative. KB 16 → 8 halves `sc` (−8 VGPR) but doubles barriers *and* halves K/V reuse per staging; no register need remains after T1/T2 (measured 106-111), so it is pure loss. |
| `acc[8]` or `qv[8]` to LDS | 32 KiB each per WG (63 queries × 128 dims × 4 B) → LDS becomes 48-58 KiB for the f32 build and 2 WG/CU dies. |
| 2 lanes per query (64 dims/lane) | `qv`+`acc` become 64+64 = 128 VGPRs for the persistent set alone; RT 21 → 10. |
| RT 42 / 512 threads (halves KV bytes 51.95 → 26 GB) | best byte win available (KV is the dominant term) but LDS becomes ≥43 KiB and 1 WG/CU = 8 wave64 slots; violates this task's ≤32 KiB / 2-WG contract and changes `grid.x`, `Tb`, `RQ` sizing. Separate ROI, not this bit. |
| score recompute in phase 2 (drop `sc[16]`) | −16 VGPR but +50 % per-pair FMA and +2× `Ks` LDS; unnecessary once 106-111 is reached, and it needs a divergence-proof identical expression (ACO CSE risk). |
| 8-key softmax sub-block (drop `sc` to 8) | numerically equivalent but not bit-exact (extra `acc` rescale per 8 keys) → forfeits the §9 bit-identity gate for a VGPR win we no longer need. |
| DOT4 / `dotPacked4x8EXT` scores | measured 240 pre-sched / +155 ms at 16k (deadend 2026-12-01). Do not re-arm. |
| packed f16 dots | ACO emits zero packed FP16 instructions (`v_dot2_f32_f16 = 0`); −4.4 % at 32k and the f16 error band breaks the CPU-mirror contract (deadend 2026-11-28). LOWREG is orthogonal and must not change FP16 staging. |
| precomputed per-query bias vector over `dist` | 63 queries × 1024 dists × 4 B = 252 KiB per tile, recomputed per segment; the block-local 36-row staging is strictly better. |

---

## 9. Verification plan

### 9.0 Preconditions

* `systemctl --user stop inkling2-bespoke.service` (VRAM), `--device 03:00.0`.
* `MESA_SHADER_CACHE_DISABLE=1` for **every** stats run — a warm `~/.cache/mesa_shader_cache` silently
  skips `RADV_DEBUG=shaderstats` for a repeat SPIR-V (hit this during this audit).
* Any in-process arm sweep must set `AUX_NO_REPLAY=1` (KB 2026-11-27: the decode CB cache replays the
  first arm and every later arm measures it).
* shaderstats reports LDS floored to 4 KiB; acceptance uses the analytic `LDS true` (§1 formula) or
  `reported + 4095 ≥ true`.

### 9.1 Shader statistics — the primary gate (per spec shape, both arms)

Fast loop (no model, seconds): `glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/x.spv
engine/shaders/attn_pf.comp`, then create a compute pipeline with a 256-B push range,
`requiredSubgroupSize = 64` (or 32), specialization words `0..6`, and read `RADV_DEBUG=shaderstats
MESA_SHADER_CACHE_DISABLE=1`. Reference harness used for every number in §1: `/tmp/pfspec/pipeline.c`
(a 120-line libvulkan program; `gcc -O1 -o pipeline pipeline.c -lvulkan`). Matrix to run — one row per
recipe slot and the SWA slot:

```
# production (kvarn_hi, FP16=1, wave32)      # balanced block recipe (FP16=0, wave64)
16 16 7 7 1 0 {0,1,2}                         2 2 7 7 0 1 {0,1,2}
14 14 7 7 1 0 {0,1,2}                         1 1 1 1 0 0 {0,1,2}
12 12 7 7 1 0 {0,1,2}                         5 4 5 4 0 1 {0,1,2}
 7  7 7 7 1 0 {0,1,2}                         2 3 7 7 0 1 {0,1,2}
```

Authoritative variant (the shipped binary, after wiring): run any prefill with the flag and read the
same fields out of the engine's own pipeline creation:

```
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats CHERRY_ATTN_PF_LOWREG=2 \
  $BIN --model /mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf --device 03:00.0 \
  selftest --filter attn_pf 2>&1 | grep -A22 'Compute Shader'
```

**Accept for every row:** `Pre-Sched VGPRs ≤ 128` (target 106-118), `VGPRs ≤ 128`,
`Spilled VGPRs = 0`, `Scratch size = 0`, `LDS true ≤ 32,768` (and `2 × LDS true ≤ 65,536`),
`LOWREG=0` rows bit-identical to HEAD's numbers (123/128/22,528; 127/128/16,384; 121/128/13,312).

### 9.2 Numeric parity (spec != 2 contract)

1. **Bit-identity, not tolerance.** Extend the `attn_pf` fixture (selftest.rs L5745-5860) to run arms
   0/1/2 on the same fixture bytes and `assert_eq!` the raw `part` words. Required by the arithmetic
   argument in §4; any diff means a staging-window bug (most likely `dlo`), not rounding.
   ```
   $BIN --device 03:00.0 selftest --filter attn_pf
   ```
   run once with the fixture forced through each arm (`CHERRY_ATTN_PF_LOWREG=0|1|2`), plus the KVarN
   fixture (`--filter kvarn`) which exercises the `LDS true` 29,824 / 34,108 shapes.
2. **Verify path untouched.** `pf_lowreg` returns 0 for `k.spec == 2`, so verify keeps the HEAD pipeline.
   Prove it: run `spec-check` with and without the flag and require identical output
   (`0 / 64` mismatches and identical accepted-token counts) — this is the L-020a4b frozen-verify contract:
   ```
   CHERRY_ATTN_PF_LOWREG=2 CHERRY_KV="$KV" CHERRY_MMQ=1 CHERRY_ATTN_PF_F16=1 \
   $BIN --model ... --device 03:00.0 --qsa ... --ram-kv \
     spec-check --draft /mnt/dura/models/inkling2/dflash2-Inkling-2-Mini-Q8_0.gguf --draft-max 7 \
     --prompt 300 --gen 128
   ```
3. **4096/32768 logit gate.** The 32k bit-identity gate that L-022/SWA-split needed: dump logits after a
   4096-token prefill with the flag 0 and 2 and `cmp` them (the arm is mathematically identity, so the
   files must match byte-for-byte, not just argmax).

### 9.3 Performance gate

* Paired A/B, separate processes (not in-process): `bench-ram`/prefill at **4096** and **32768** tokens,
  5 reps each, medians. Both arms must use the same `CHERRY_KV` recipe and `CHERRY_ATTN_PF_F16`.
* Accept the default flip at **≥3 %** prefill wall improvement at 4096 tok with no regression at 32768,
  and keep the arm selectable (`=0` opts out) either way.
* Attribute with §7.2: LOWREG=2 vs 1 tells you bytes vs instructions; if 0→1 and 0→2 both land in
  −3…−11 ms (model c), stop and file the number in `kernel-kb` as a measured negative/neutral, exactly
  like the `CHERRY_DSPARK_F16S` and `CHERRY_MIX32` rows.

### 9.4 Kernel-KB bookkeeping (mandatory per ground rule 0)

Record in `bespoke-infer/kernel-kb/` (schema in its README) with: platform `gfx1030`, operator
`inkling2 prefill attention (attn_pf)`, the measured VGPR/LDS table of §1, the §7.2 bracket and the
decided ms delta; add a `deadends.md` row for whichever of (a)/(b)/(c) is falsified so the next agent
does not re-derive the relb traffic model.

---

## 10. Risk register / invariants

1. **Staging window** is the only semantic change. It relies on `pos_last − pos_first ≤ RT−1` and on
   `dlo/dhi` covering every `dist` any lane of the segment will ask for; the §5 `dist − dlo < 40u` guard
   with a global fallback makes a broken assumption a slowdown, never a wrong logit.
2. **LDS bank behaviour**: 80-B row stride → ≤2-way conflicts. Do not "tidy" `LRL` to a 4-vec4 stride.
3. **Barrier count must not change** (5.3 adds none). Additional barriers were the reason KB 16→32 lost.
4. **`[[unroll]]` on both key loops stays.** Removing it turns `sc[KB]` into a stack array (scratch) and
   reintroduces the exact failure the dead-end `gemm_mmq v3` row records.
5. **Do not touch `ksplit`, `which`, the empty-chunk writes, or `sidx` staging.** They are coupled to
   `attn_merge`'s per-row chunk slots (L-022) and the SWA `lo` invariance.
6. **variant 2 + f32 + KVarN is forbidden** (34,108 B LDS): the clamp in §6.4 is part of the contract,
   not an optimization.
7. **Occupancy ceiling**: 2 WGs is the architectural maximum at 256 threads (VGPR × 2 = 65,536 exactly,
   16 wave32 slots exactly). Any future lever must come out of the remaining LDS (≤32 KiB) and VGPR
   (≤128) budgets, not from a third workgroup.
