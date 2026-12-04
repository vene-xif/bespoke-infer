# Engineering spec — load-time SoA repacking + L0/LDS LUT + occupancy for `ffn_gate_up_exps` (IQ3_XXS / IQ2_S / IQ2_XS / IQ2_XXS), gfx1030

Status: design complete, prototypes verified statically (no GPU run in this worker; repo read-only).
Companion file: `mmv6_soa.prototype.comp` (a full `mmv6.comp` copy with the SoA path wired in; `glslc` +
`spirv-val` clean, one `OpLoad %v2uint … Aligned 8` per SoA grid fetch).

Scope: decode `ffn_gate_up_exps` on CHERRY (RX 6900 XT, `gfx1030`, 507 GB/s GDDR6, 128 MB Infinity Cache).
Formats in the shipped UD-IQ3_XXS file: 13 layers IQ3_XXS, 9 IQ2_S, 1 IQ2_XS, 1 IQ2_XXS
(`bespoke-infer/cores/cherry-inkling2-vulkan/research/2026-11-29-gfx1030-roofline-audit.md:58`). Gate_up is 692.3 MiB/step (22.6 % of decode bytes,
725.9 MB), floor 1.432 ms @507; measured 2.17–2.38 ms/step = 304–335 GB/s = 60–66 %
(`...roofline-audit.md:341`). Decode n=1 is 13.3 ms/step at 241.8 GB/s effective.

---

## 0. Executive summary

Four independent, additive mechanisms, all bit-identical (pure permutation + identical FP expression order):

| # | mechanism | what changes | predicted gate_up effect |
|---|---|---|---|
| A | **Expert-local SoA planes**, 32 B aligned, zero padding for the production shape | 98/82/74/66 B blocks → d plane + byte-major planes; 8-lane group loads become one aligned `uvec2` (+ `u32`/`u16`) | removes the 2-byte-aligned `u16`-pair loads (`u32h`, `h16`, `u8a`) and the per-wavefront sector splits; ~2× fewer weight-load instructions and wavefronts |
| B | **`TLDS` LUT A/B** (L0/read-only table vs per-WG LDS copy) under the new layout | `TB()` source only; 1.5 KiB (IQ3) fits L0 | ±5 %, decided by measurement; LDS copy+barrier is 384 words at WAVES 8, 4× more copies at WAVES 2 |
| C | **Software-pipelined group loop (prefetch depth 1)** | load next group's `d/qs/aux` before decoding the current | hides the qs→index→LUT dependency chain; the current 120-VGPR/2-wave-per-SIMD kernel has little slack |
| D | **Occupancy / grid granularity sweep** | `WAVES 1/2/4/8`, `UNR 0/1/2`, `RPW 8/16`, dedup arm `PAIR_N` | grid is 28.8 waves/CU (already near-full), so D is about resident-wave count and tail balance, not fill |

Target: **400–450 GB/s in-engine** for gate_up (1.61–1.81 ms/step, −0.4…−0.8 ms/step), with a hard
`memcmp` bit-identity gate. Do not promise the same from a 218–225 GB/s cold rotating-pool harness until the
null-stream arm (§8.2) proves that harness's ceiling; see §7 for the arithmetic.

Non-goal: changing decode math, reduction order, SiTU epilogue, dedup semantics, prefill numerics.

---

## 1. Current implementation map (exact sites)

### 1.1 Host

| site | file:line | role |
|---|---|---|
| GGUF open | `engine/src/model.rs:175-179` | `Model::open` |
| **upload / repack hook** | `engine/src/model.rs:182-221` | `upload_card`: `plan.add(nbytes + 64)` at `:196`, `s.write(0, data)` at `:204`, `Tensor {…}` built at `:208` |
| `Tensor` | `engine/src/model.rs:126-144` | `addr, ty, fmt, dims, row_bytes, expert_bytes`; `k()`, `rows()` |
| format ids | `engine/src/model.rs:106-124` | IQ2_XXS=6, IQ2_XS=7, IQ2_S=8, IQ3_XXS=9 |
| gate_up decode dispatch | `engine/src/engine.rs:2242-2282` | `mmv_moe_situ` (mmv6 SITU=1, xdiv=8) |
| ungrouped fallback | `engine/src/engine.rs:2205-2240` | `mmv_moe` (may pick mmv/mmv3/mmv4 → **must be banned for SoA tensors**) |
| dedup gate_up | `engine/src/engine.rs:2337-2376` | `mmv6_dedup_gate_up` (opt-in `CHERRY_MOE_DEDUP_GU=1`) |
| dedup down | `engine/src/engine.rs:2306-2336` | `mmv6_dedup_down` (fmt 10/11 only; untouched) |
| call site | `engine/src/engine.rs:3516-3530` | `situ_fused = mmv_moe_situ(...)`; fallback `mmv_moe + situ` at `:3531-3549` |
| tune key/choice | `engine/src/tune.rs:146-148, 178-327`; `engine/src/engine.rs:1688-1700` | `tune_one`, `choice_s`; candidates include mmv/mmv3/mmv4/mmv6 |
| specs | `engine/src/gpu.rs:643-712` | `mmv6_fmt`, `mmv6_rpw`, `mmv6_spec_full`, `MMV6_SITU_IDX=12` |
| push layout | `engine/src/gpu.rs:723-760` | `Push`; Vulkan minimum 128 B, layout declares 256 B (`gpu.rs:431`) |
| tables | `engine/src/tables.rs:5-26` | `words()`: iq2xxs@0(512), iq2xs@512(1024), iq2s@1536(2048), iq3xxs@3584(256), ksigns@3840(128), iq4nl@3968, fp4@3984 |
| bench | `engine/src/selftest.rs:1894-2017` | `bench()` `BENCH_ONLY` filter, 20 reps, GPU timestamps |
| membw | `engine/src/selftest.rs:2034-2058` | streaming ceiling probe |
| selftest template | `engine/src/selftest.rs:355-470` | `situ_fuse_check` (the pattern for a new `soa_check`) |

### 1.2 Shaders

| site | file:line | role |
|---|---|---|
| spec constants | `shaders/mmv6.comp:11-25` | FMT, MOE, G, TLDS, WAVES, WGS, UNR, SGN, XLDS, KO, RPIO, SORTED, SITU |
| LUT/shared | `shaders/mmv6.comp:27-34` | `GRID_N`, `KS_OFF`, `WT[GRID_N+128]`, `SM`, `U16b` |
| helpers | `shaders/mmv6.comp:59-97` | `TB`, `u8a`, `u16a`, `u32h`, `h16`, `ld8` |
| group dot | `shaders/mmv6.comp:130-275` | per-format 32-weight decode |
| IQ3 branch | `shaders/mmv6.comp:262-273` | `blk = row + (g>>3)*98`, `aux @66+4ib`, `q01/q23 @2+8ib` |
| IQ2_S branch | `shaders/mmv6.comp:144-157` | `@82`: `d, qs[2..34], sg[34..66], qh[66+ib], sc[74+ib]` |
| main / rows | `shaders/mmv6.comp:278-372` | `RPW/LPR`, MoE pair, SITU pairing, `wr`, loop at `:345-352` |
| dedup | `shaders/mmv6_moe_dedup.comp:39-55, 220-275`; body `mmv6_moe_dedup_body.glsl:1-209` | LUT staged, `PAIR_N` bodies, `glo/ghi/gs` hoisted at `:191-207` |
| dq layout notes | `shaders/dq.glsl:1-3, 22-33, 163-173` | "in place (no repacking)", table map, IQ3 decoder |
| prefill RAW staging | `shaders/gemm_mmq_v5.comp:36-51, 103-132, 263-315`; `gemm_mmq.comp:20-70, 111-141, 258-275`; `gemm2.comp:38-48, 93-118, 167-222` | **must be adapted or SoA tensors read garbage** (§6.6) |

### 1.3 Facts from the kernel-kb / roofline audit that constrain the design

- `TLDS` defaults to 1 for fmt 6..11 (`gpu.rs:703`); every v19 IQ tune entry is `3002/3004/3008`, i.e. LDS
  table. "Stage the codebook in LDS" is already shipped — the open A/B is **L0/read-only vs LDS**, not staged
  vs not (`research-decode-bandwidth-ceiling.md:78`).
- IQ3 gate_up (48 visits) is 28.8 waves/CU; measured 60–66 % of 507. The audit's own D2 row says the grid is
  not the fill problem.
- dedup body hoists LUT reads out of the pair loop already; gate_up dedup is parity (1.00×) at 32/64 pairs.
- `mmv6` FMT=9 dedup is 120 VGPR, 0 spills (`kernel-kb/records/2026-11-29_mmv6-moe-dedup-paircount-specialization_attempt02.md`).
  RDNA2 SIMD VGPR file is 64 KiB → 120 VGPR × 64 lanes × 4 B = 30,720 B → **2 resident wave64/SIMD**.
- 8-lane-per-row group loads: the 8 lanes of a row are one contiguous 98 B superblock; a wave iteration
  therefore touches 4 gate + 4 up rows.
- The current load helpers are 2-byte-granular: `h16`/`u32h`/`u8a` (`mmv6.comp:68-71`) → 7 global load
  instructions per 32-weight group for IQ3 (`d` + 2×(qs) + 2×(`u16a`)+2×(`u16a`)), 5–7 for the IQ2s.

---

## 2. Exact GGML block layouts consumed today

Little-endian. `SB = K/256` superblocks per row (`K=2304 → SB=9`). Raw row bytes:
`row_bytes = 98·SB` (IQ3), `82·SB` (IQ2_S), `74·SB` (IQ2_XS), `66·SB` (IQ2_XXS)
(`sdk/weights/src/gguf.rs:70-92`; `row_bytes()` at `:147-150`).

### 2.1 IQ3_XXS — 98 B / 256 weights, 8 groups of 32 (`ib32 = 0..7`)

| offset | size | field | per-group layout |
|---:|---:|---|---|
| 0 | 2 | `d` fp16 | shared by the superblock |
| 2 | 64 | `qs[64]` grid indices | group `ib`: bytes `2+8ib .. 2+8ib+8` = 8 four-bit-grid indices, packed as `gq = (q[2l], q[2l+1])` per 8 weights |
| 66 | 32 | `aux[8]` u32 | group `ib` at `66+4ib`: 4 × 7-bit ksigns indices in bits `7l..7l+6`, 4-bit scale in bits `28..31` |

Decode per group (`mmv6.comp:262-273`, `dq.glsl:163-173`):
`db = d·(0.5 + (aux>>28))·0.5`; per `l=0..3`, unit = 8 weights:
`lo = G3[gq_byte(2l)]`, `hi = G3[gq_byte(2l+1)]`, `sign = KS[(aux>>(7l))&127]`, dot with `x[g·32+4l ..]`.

### 2.2 IQ2_S — 82 B / 256

| offset | size | field |
|---:|---:|---|
| 0 | 2 | `d` fp16 |
| 2 | 32 | grid low bytes, group `ib`: `2+4ib .. +4` |
| 34 | 32 | sign bytes, group `ib`: `34+4ib .. +4` |
| 66 | 8 | `qh[8]`, group `ib` at `66+ib` (2 high grid bits) |
| 74 | 8 | `scales[8]`, group `ib` at `74+ib` (low nibble for l=0,1; high for l=2,3) |

### 2.3 IQ2_XS — 74 B / 256

| offset | size | field |
|---:|---:|---|
| 0 | 2 | `d` fp16 |
| 2 | 64 | `qs[32]` u16, group `ib`: 4 u16 (`q01,q23`) at `2+8ib` = 9-bit grid index \| 7-bit ksigns index <<9 |
| 66 | 8 | `scales[8]`, group `ib` at `66+ib` |

### 2.4 IQ2_XXS — 66 B / 256

| offset | size | field |
|---:|---:|---|
| 0 | 2 | `d` fp16 |
| 2 | 64 | 8 groups × 8 B: 4 grid bytes then `aux` u32 (4×7-bit ksigns \| 4-bit scale <<28), group `ib` at `2+8ib` |

---

## 3. SoA layout (normative, zero padding for the production shape)

Key idea: because `ffn_gate_up_exps` is a **stacked expert tensor** (`dims=[2304, 2304, 128]`), the repack unit is
one **expert**, not the whole tensor. Each expert keeps `expert_bytes`; `wbase = p.w + e·expert_bytes` continues to
work in every consumer. Within an expert, fields are split into byte-major planes; every plane start and every
per-(row,superblock) chunk is 32 B aligned.

Notation: `R = dims[1]` (2304 for gate_up), `SB = K/256`. Production `R=2304, SB=9`.
`align32(x) = (x+31) & ~31`.

### 3.1 IQ3_XXS (fmt 9) — expert layout

| plane | offset | bytes | contents |
|---|---:|---:|---|
| `D` | `0` | `R·SB·2` | `d` fp16 of superblock `(r,sb)` at `(r·SB+sb)·2` |
| `QA` | `align32(R·SB·2)` | `R·SB·96` | chunk `(r,sb)` = `[qs 64 B][aux 32 B]`, verbatim bytes |

Production numbers: `D = 41,472`, `QA = 41,472`, `QA size = 1,990,656`, **expert_bytes = 2,032,128 = original**
(`882·2304`). All offsets `% 32 == 0`; zero padding.

Per lane (`r` = plane row index in `0..R`, group `g`, `ib = g&7`, `sb = g>>3`):

```
d      = f16(D  + (r*SB+sb)*2)
qs     = uvec2(QA + (r*SB+sb)*96 + ib*8)        // one Aligned-8 OpLoad -> global_load_dwordx2
aux    = u32 (QA + (r*SB+sb)*96 + 64 + ib*4)    // Aligned-4 OpLoad
```

The 8 lanes of a row read `qs` as 64 contiguous bytes and `aux` as 32 contiguous bytes: one sector run each, no
straddling, no `u16` funnel shifts. `d` is the same address for all 8 lanes (broadcast).

### 3.2 IQ2_S (fmt 8)

| plane | offset | bytes | contents |
|---|---:|---:|---|
| `D` | 0 | `R·SB·2` | `d` |
| `QSG` | `align32(R·SB·2)` | `R·SB·64` | chunk `(r,sb)` = 8 × `[qs 4 B][sign 4 B]` (group `ib` at `+8ib`) |
| `QHSC` | `align32(off(QSG)+R·SB·64)` | `R·SB·16` | 8 × u16 per chunk: low byte `qh`, high byte `sc` (group `ib` at `+2ib`) |

Production: `41,472 + 1,327,104 + 331,776 = 1,700,352 = 738·2304` — exact, zero padding.

```
vec2 qs_sg = uvec2(QSG + (r*SB+sb)*64 + ib*8)   // .x = grid u32, .y = sign u32
uint qhsc  = u16  (QHSC + (r*SB+sb)*16 + ib*2)  // qh = low byte, sc = high byte
```

### 3.3 IQ2_XS (fmt 7)

| plane | offset | bytes | contents |
|---|---:|---:|---|
| `D` | 0 | `R·SB·2` | `d` |
| `QS` | `align32(R·SB·2)` | `R·SB·64` | `qs` group `ib` at `(r·SB+sb)·64 + 8·ib` (4 u16) |
| `SC` | `align32(off(QS)+R·SB·64)` | `R·SB·8` | `scales[8]`, `ib` at `+ib` |

Production: `41,472 + 1,327,104 + 165,888 = 1,534,464 = 666·2304`, zero padding.

### 3.4 IQ2_XXS (fmt 6)

| plane | offset | bytes | contents |
|---|---:|---:|---|
| `D` | 0 | `R·SB·2` | `d` |
| `QA` | `align32(R·SB·2)` | `R·SB·64` | 8 × `[grid 4 B][aux 4 B]`, group `ib` at `+8ib` |

Production: `41,472 + 1,327,104 = 1,368,576 = 594·2304`, zero padding.

### 3.5 Generic rules (any R, SB, any of the four formats)

1. `off0 = 0; off_{i+1} = align32(off_i + size_i); total = align32(last_end)`.
   Extra bytes per expert ≤ 4×31 = 124 (only when `R·SB·2` etc. are not 32-multiples).
2. **Round `expert_bytes` up to 32** (`expert_bytes = align32(total)`): the per-expert base
   `wbase = p.w + e·expert_bytes` must keep the planes 32 B aligned for every `e`. For all four production
   formats the rounding is already 0 (values above are 32-multiples).
3. Stacked tensor size = `n_exp · expert_bytes`; `Plan`/arena sizing must use this, **not** `nbytes + 64`
   (see §6.2 — a 128-expert pad of up to 124 B each can exceed the 64 B slack).
4. Repack only when `dims.len()==3`, `K % 256 == 0`, and the tensor is `ffn_gate_up_exps.weight` (env-gated).
5. Byte copy is verbatim; no value is retyped, no scale is folded. Dequant is exactly today's math, only at new
   addresses → bit-identical outputs.

### 3.6 Why this is exactly zero cost on the shipped model

Verified with the real constants (`python3`, see §9.1): for `R=2304, SB=9` all four layouts have every plane
start, per-block chunk and expert stride 32 B aligned, and `sum(planes) == original`:
IQ3 `2,032,128`, IQ2_S `1,700,352`, IQ2_XS `1,534,464`, IQ2_XXS `1,368,576` bytes/expert. Whole-model gate_up
stays 692.3 MiB → **0 MiB extra VRAM** (the only growth in the whole plan is optional arm C/LUT tables in §5.4).

---

## 4. Shader changes — `mmv6.comp`

Validated prototype: `mmv6_soa.prototype.comp` (this directory) = `mmv6.comp` + the code below; it compiles with
`glslc -O --target-env=vulkan1.3 -Ishaders` and passes `spirv-val --target-env vulkan1.3 --scalar-block-layout`,
and every SoA grid fetch is a single `OpLoad %v2uint … Aligned 8` (8 in the module's unrolled branches, all
aligned; the `aux` fetch stays a 4-byte `OpLoad`).

### 4.1 Constants and push

```glsl
layout(constant_id = 13) const uint SOA = 0u;   // 1: plane layout (formats 6..9 only)

layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64v { uvec2 v[]; };

layout(push_constant, scalar) uniform P {
    ... existing fields, ending with `float beta, lb;`
    uint soa_a, soa_b, soa_c;   // expert-local plane byte offsets (d is always 0)
} p;
```

`soa_a/soa_b/soa_c` **append at the end** of the push struct (canonical sites keep every earlier offset; they
must append 3 zeros, §6.4). Push grows 112 → 124 B (mmv6) and 128 → 140 B (dedup), both < the 256 B layout size.

### 4.2 SoA group dot (verbatim from the validated prototype)

```glsl
float group_dot_soa(uint64_t wd, uint64_t wa, uint64_t wb, uint g) {
    uint ib = g & 7u, sb = g >> 3u, xo = g * 8u;
    float r = 0.0;
    if (FMT == 9u) {                   // IQ3_XXS: d | qaux[96/sb] = qs[64] + aux[32]
        float d = h16(wd + uint64_t(sb) * 2u);
        uvec2 qq = U64v(wa + uint64_t(sb) * 96u + uint64_t(ib) * 8u).v[0];
        uint aux = U32(wa + uint64_t(sb) * 96u + 64u + uint64_t(ib) * 4u).v[0];
        float s = 0.0;
        for (uint l = 0u; l < 4u; ++l) {
            uint q = ((l < 2u ? qq.x : qq.y) >> (16u * (l & 1u))) & 0xFFFFu;
            s += gd(TB(q & 255u), TB(q >> 8u), TB(KS_OFF + ((aux >> (7u * l)) & 127u)),
                    xv(xo + 2u * l), xv(xo + 2u * l + 1u));
        }
        r = d * (0.5 + float(aux >> 28)) * 0.5 * s;
    } else if (FMT == 8u) {             // IQ2_S: d | qsg[64/sb] | qhsc[16/sb]
        float d = h16(wd + uint64_t(sb) * 2u);
        uvec2 qs = U64v(wa + uint64_t(sb) * 64u + uint64_t(ib) * 8u).v[0];
        uint qhsc = u16a(wb + uint64_t(sb) * 16u + uint64_t(ib) * 2u);
        uint sc = qhsc >> 8, qh = qhsc & 255u, qs0 = qs.x, sg = qs.y;
        float s0 = 0.0, s1 = 0.0;
        for (uint l = 0u; l < 4u; ++l) {
            uint gi = ((qs0 >> (8u * l)) & 255u) | ((qh << (8u - 2u * l)) & 0x300u);
            float v = gd(TB(2u * gi), TB(2u * gi + 1u), (sg >> (8u * l)) & 255u,
                         xv(xo + 2u * l), xv(xo + 2u * l + 1u));
            if (l < 2u) s0 += v; else s1 += v;
        }
        r = d * 0.25 * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4)) * s1);
    } else if (FMT == 7u) {             // IQ2_XS: d | qs[64/sb] | sc[8/sb]
        float d = h16(wd + uint64_t(sb) * 2u);
        uvec2 qq = U64v(wa + uint64_t(sb) * 64u + uint64_t(ib) * 8u).v[0];
        uint sc = u8a(wb + uint64_t(sb) * 8u + uint64_t(ib));
        float s0 = 0.0, s1 = 0.0;
        for (uint l = 0u; l < 4u; ++l) {
            uint q = ((l < 2u ? qq.x : qq.y) >> (16u * (l & 1u))) & 0xFFFFu;
            uint gi = q & 511u;
            float v = gd(TB(2u * gi), TB(2u * gi + 1u), TB(KS_OFF + (q >> 9)),
                         xv(xo + 2u * l), xv(xo + 2u * l + 1u));
            if (l < 2u) s0 += v; else s1 += v;
        }
        r = d * 0.25 * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4)) * s1);
    } else if (FMT == 6u) {             // IQ2_XXS: d | qaux[64/sb] = (grid u32, aux u32) x 8
        float d = h16(wd + uint64_t(sb) * 2u);
        uvec2 ga = U64v(wa + uint64_t(sb) * 64u + uint64_t(ib) * 8u).v[0];
        uint gq = ga.x, aux = ga.y;
        float s = 0.0;
        for (uint l = 0u; l < 4u; ++l) {
            uint gi = (gq >> (8u * l)) & 255u;
            s += gd(TB(2u * gi), TB(2u * gi + 1u), TB(KS_OFF + ((aux >> (7u * l)) & 127u)),
                    xv(xo + 2u * l), xv(xo + 2u * l + 1u));
        }
        r = d * (0.5 + float(aux >> 28)) * 0.25 * s;
    }
    return r;
}
```

The `gd(...)` calls, operand order and the final scale expression are **character-for-character** the canonical
branches (`mmv6.comp:144-181, 262-273`). No FMA can be contracted differently: the expression tree is identical,
only addresses changed.

### 4.3 `main` (validated wiring)

```glsl
if (row < p.M) {
    uint ridx = PAIRED ? row + upper * p.M : row;
    uint64_t wr = wbase + uint64_t(ridx) * p.row_bytes;        // canonical (SOA = 0)
    if (SOA != 0u) {
        uint sbn = G >> 3u;                                     // superblocks per row = K/256
        uint64_t wd = wbase + uint64_t(ridx) * uint64_t(sbn) * 2u;
        uint64_t wa = wbase + uint64_t(p.soa_a) + uint64_t(ridx) * uint64_t(sbn) * (FMT == 9u ? 96u : 64u);
        uint64_t wb = wbase + uint64_t(p.soa_b) + uint64_t(ridx) * uint64_t(sbn) * (FMT == 8u ? 16u : 8u);
        if (UNR != 0u) for (uint g = ib; g < G; g += LPR) acc += group_dot_soa(wd, wa, wb, g);
        else [[dont_unroll]] for (uint g = ib; g < G; g += LPR) acc += group_dot_soa(wd, wa, wb, g);
    } else if (UNR != 0u) { ...existing... } else { ...existing... }
}
```

Notes:
- `ridx` is `0..R-1` for both SITU halves (the gate/up row mapping is unchanged: `row + upper*M`).
- `sb` stride expressions: IQ3 96, IQ2_S/IQ2_XS/IQ2_XXS 64 for plane A; IQ2_S 16, IQ2_XS 8 for plane B.
  Plane C is reserved (currently unused; all four formats fit into A+B).
- `p.M` is the gate row count for SITU=1 (unchanged), so `ridx < 2*M = R`.
- SOA=1 must only be set for fmt 6..9; add a debug-side assert/`ensure!` on the host.

### 4.4 Prefetch variant (`PF`, new constant id 14, or reuse `UNR=2`)

```
uint nsteps = G / LPR;               // 9 for gate_up, 18 at LPR=4
uvec2 q = load(..., ib); uint a = load_aux(..., ib); float d = load_d(..., ib);
for (uint it = 0; it + 1 < nsteps; ++it) {
    uvec2 qn; uint an; float dn;                       // issue next group's 3 loads first
    if (PF != 0u) { qn = load(next); an = load_aux(next); dn = load_d(next); }
    acc += dot_from(q, a, d, g);
    q = qn; a = an; d = dn;
}
acc += dot_from(q, a, d, last);
```

Bit-identity: the per-lane group order (`ib, ib+LPR, …`) and the FP expression are unchanged; only load issue
timing moves. Do **not** reorder `acc +=` across groups (that changes the reduction order). Keep `PF` a separate
specialization constant so the tuner can A/B it independently of `UNR`.

### 4.5 Dedup shader (`mmv6_moe_dedup.comp` + body)

- Add `SOA` at `constant_id = 9` (currently 0..8) and append `soa_a/b/c` at the **end** of the push struct, after
  `items, list` (`mmv6_moe_dedup.comp:58-66`); update the host assert `push.0.len() == 128` → 140.
- In `mmv6_moe_dedup_body.glsl` add a SoA branch identical to §4.2 but hoisting exactly what the canonical body
  hoists: `d`, `qs` uvec2, `aux`/`sg`, `qhsc`, then the per-pair dot. The FP expression for `rp[pi]` must remain
  identical (`d * (0.5+…) * 0.5 * s` etc.), or RADV contraction will break the dedup bit-identity contract
  (kernel-kb L-031/L-032 records).
- `PAIR_N` instantiation, epilogue and reduction are untouched.

### 4.6 Other shader knobs to sweep (no code changes)

`TLDS ∈ {0,1}` (LDS vs L0/read-only table), `SGN ∈ {0,2}` (existing compute-mask alternative, 8 KiB LDS `SM`),
`XLDS ∈ {0,1,2}`, `WAVES ∈ {1,2,4,8}`, `UNR ∈ {0,1}` + `PF ∈ {0,1}`, `RPIO ∈ {8,16}` (RPIO=16 → LPR=4, 16 rows
per wave; bit-identical per row but changes which lane owns which group; correctness must be proven by the
bit-diff, not assumed), `KO ∈ {0,1,2,3}` for diagnosis.

`SGN=2` builds `SM[512]` (8 KiB LDS) from bit math and is a third LUT strategy worth one arm on this card.

---

## 5. Host changes

### 5.1 `Tensor` / layout metadata (`engine/src/model.rs`)

```rust
#[derive(Clone, Copy, Debug)]
pub struct Soa { pub a: u32, pub b: u32, pub c: u32 }   // expert-local plane offsets; D is 0

pub struct Tensor { ... pub soa: Option<Soa> }
```

`soa` is `Some` only for repacked tensors. `row_bytes`/`expert_bytes` semantics:
- `row_bytes` stays the **canonical GGUF** row bytes (`98·SB`, …): prefill LDS tile sizing and every legacy
  sizing formula keep using it.
- `expert_bytes` becomes the **rounded SoA expert size** (equal to canonical for the production shapes). All
  per-expert addressing (`wbase + e·expert_bytes`) then works unchanged.
- Add `Tensor::soa_spec() -> u32` (0/1) and `Tensor::soa_push() -> (u32,u32,u32)`.

### 5.2 Layout + repack (`model.rs`)

```rust
fn align32(x: usize) -> usize { (x + 31) & !31 }

/// (a, b, c, total) expert-local offsets; None if fmt is not 6..=9 or K % 256 != 0.
pub fn soa_layout(fmt: u32, rows: usize, k: usize) -> Option<(usize, usize, usize, usize)> {
    let sb = k / 256;
    let d = rows * sb * 2;
    match fmt {
        9 => { let a = align32(d); let end = a + rows * sb * 96; Some((a, 0, 0, align32(end))) }
        8 => { let a = align32(d); let b = align32(a + rows * sb * 64); let end = b + rows * sb * 16;
               Some((a, b, 0, align32(end))) }
        7 => { let a = align32(d); let b = align32(a + rows * sb * 64); let end = b + rows * sb * 8;
               Some((a, b, 0, align32(end))) }
        6 => { let a = align32(d); let end = a + rows * sb * 64; Some((a, 0, 0, align32(end))) }
        _ => None,
    }
}

/// In-place-equivalent repack of one expert; `dst.len() == total`. Byte copies only.
fn repack_expert(fmt: u32, src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    for r in 0..rows { for s in 0..sb {
        let i = r * sb + s;                       // chunk index within the expert
        match fmt {
            9 => { let p = &src[i * 98..i * 98 + 98];
                   dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                   let q = a + i * 96;
                   dst[q..q + 64].copy_from_slice(&p[2..66]);
                   dst[q + 64..q + 96].copy_from_slice(&p[66..98]); }
            8 => { let p = &src[i * 82..i * 82 + 82];
                   dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                   let q = a + i * 64;
                   for g in 0..8 {
                       dst[q + 8 * g..q + 8 * g + 4].copy_from_slice(&p[2 + 4 * g..6 + 4 * g]);
                       dst[q + 8 * g + 4..q + 8 * g + 8].copy_from_slice(&p[34 + 4 * g..38 + 4 * g]);
                       dst[b + i * 16 + 2 * g] = p[66 + g];       // qh
                       dst[b + i * 16 + 2 * g + 1] = p[74 + g];   // sc
                   } }
            7 => { let p = &src[i * 74..i * 74 + 74];
                   dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                   dst[a + i * 64..a + i * 64 + 64].copy_from_slice(&p[2..66]);
                   dst[b + i * 8..b + i * 8 + 8].copy_from_slice(&p[66..74]); }
            6 => { let p = &src[i * 66..i * 66 + 66];
                   dst[i * 2..i * 2 + 2].copy_from_slice(&p[0..2]);
                   dst[a + i * 64..a + i * 64 + 64].copy_from_slice(&p[2..66]); }
            _ => unreachable!(),
        }
    }}
}
```

Upload path (`upload_card`, `model.rs:182-221`):
- compute `soa_layout` from `info.dims`; if `Some` and the env toggle is on and the tensor is
  `ffn_gate_up_exps.weight`, allocate a bounded per-expert scratch `Vec<u8>` (`expert_bytes ≤ 2.04 MiB`), repack
  each of the `dims[2]` experts from the mmap slice and `s.sub(e*eb, eb).write(0, &scratch)`.
  (Per-expert streaming keeps peak host RAM at ~2 MiB; a whole-tensor 260 MiB scratch is also acceptable but not
  needed.)
- `plan.add(soa_bytes_or_nbytes + 64)` — **not** the current `nbytes + 64`; use `n_exp*expert_bytes + 64`.
- Build `Tensor { expert_bytes: aligned_total, soa: Some(Soa{a,b,c}), .. }`.
- Gate: `CHERRY_IQ3_SOA` (default **off** for the first landing; flip only after the acceptance gates).
  Values: `0` canonical, `1` repack fmt 6..9 gate_up, `2` same + dedup gate_up arm.

### 5.3 Kernel gating (mandatory, or the model silently reads garbage)

With `t.soa.is_some()`:
1. `tune::key` must include `-soa` (bump `CANDIDATES_VERSION` to 24).
2. `tune_one`: skip every non-mmv6 candidate for a SoA tensor and run mmv6 with `SOA=1` + plane offsets;
   `mmv6_choice_situ` must set `spec[13]=1` and the push must carry the offsets (extend `mk_push`).
3. `mmv_moe_situ` must be the only ungrouped gate_up path: `situ_fuse_on()` may not disable it for SoA tensors
   (ignore `CHERRY_NO_SITU_FUSE` and assert), and if `mmv_moe_situ` would return false
   (`!wave64 || !mmv6_fmt`) the host must `bail!` instead of falling through to `mmv_moe`.
4. The dedup arm (`CHERRY_MOE_DEDUP_GU=1`) must use the SoA dedup spec/push, or be refused for SoA tensors.
5. `mmv7_moe`, `mmv3`, `mmv4`, `mmv` are never dispatched on a SoA tensor (assert in debug builds).
6. Prefill: `gemm_moe` must select the RAW=1 variants and pass the plane offsets (§6.6); a SoA tensor with a
   RAW=0 or non-adapted kernel must `bail!` before dispatch.

### 5.4 Optional LUT arms (host side, `tables.rs`)

The base design changes **no table bytes**: `TB()` keeps reading `tabs` at `T_IQ3XXS` etc.
Optional arms, measured once and kept only if they pay (ground rule 4):

| arm | cost | change |
|---|---|---|
| C1 `SGN=2` | +8 KiB LDS/WG | existing `SM` path; no table change |
| C2 pair-LUT for IQ3 | +512 KiB VRAM (one buffer, not per tensor) | `pair[65536] = uvec2(G3[i], G3[j])`, indexed by the 16-bit `qq`; turns 8 grid reads/group into 4, at L2 latency. Only adopt if §8 shows LUT issue is the limit |
| C3 pre-expanded sign masks | +4 B per (expert,row,sb) = +4.08 % IQ3 weights | plane of 4 mask bytes/group + packed 4-bit scales; removes 4 ksigns reads/group. Conflicts with "zero extra VRAM"; A/B only |

Table footprints for the LDS/L0 decision (`tables.rs:5-26`, `dq.glsl:22-31`): IQ3 grid 1 KiB + ksigns 512 B =
**1.5 KiB** (fits the 16 KiB L0 and is a trivial LDS copy); IQ2_S grid 8 KiB + 512 B = **8.5 KiB** (LDS staging
becomes 8.5 KiB/WG; at WAVES 8 this is the arm where L0 is expected to win); IQ2_XS 4.5 KiB; IQ2_XXS 2.5 KiB.

---

## 6. Integration surface that must not be missed

### 6.1 Consumer inventory for `ffn_gate_up_exps` (fmt 6..9), from a full grep

| consumer | reached when | SoA handling |
|---|---|---|
| `mmv6.comp` (SITU=1 / plain) | decode, `mmv_moe_situ`, `mmv_moe` | new §4 code |
| `mmv6_moe_dedup.comp` | `CHERRY_MOE_DEDUP_GU=1` | §4.5 |
| `gemm_mmq_v5.comp` | prefill, `CHERRY_MMQ=1` (default) | §6.6 |
| `gemm_mmq.comp` (v4) | prefill, mmq v4 tile | §6.6 |
| `gemm2.comp` | prefill when mmq off | §6.6 |
| `mmv` / `mmv3` / `mmv4` | tuner candidates / fallbacks | **ban** for SoA tensors |
| `mmv7_moe` | grouped decode | never for fmt 6..9 (`mmv7_fmt` excludes them) |
| selftest `gemm_mmq_check`, `situ_fuse_check`, `bench` | tests | add SoA arms / append zeros |

### 6.2 `Plan` sizing bug to fix

`model.rs:196` adds `nbytes + 64` for every tensor. With SoA, the size is `n_exp*align32(soa_total)`; per-expert
padding up to 124 B × 128 experts = 15.9 KiB can exceed the 64 B slack → out-of-range `write` or a slice too
small for the last expert. Compute the exact SoA size in the plan.

### 6.3 Expert-base alignment

`expert_bytes = align32(total)` is required (not merely nice): `wbase = w_base + e·expert_bytes` must keep
`D/QA/QSG` 32 B aligned. The production numbers already satisfy this; the rounding is the generic safety net.

### 6.4 All `mmv6`/dedup push sites must append the 3 offsets

Engine: `mmv_moe` (`engine.rs:2214-2233`), `mmv_moe_situ` (`:2256-2280`), `mmv6_dedup_down`
(`:2310-2334`), `mmv6_dedup_gate_up` (`:2345-2374`). Tuner: `tune::mk_push` (`tune.rs:103-124`).
Selftest: 17 `p(tabs.addr)` sites (`selftest.rs:185,293,334,395,405,435,619,644,654,810,821,834,843,851,1864,1865,1974`)
plus the new `soa_check`. Dedup assert `push.0.len() == 128` → 140 (`engine.rs:2333, 2372`).
Appending at the end keeps every existing byte offset; canonical sites append `.u(0).u(0).u(0)`.

### 6.5 Tune key / cached choices

Existing `~/.cache/cherry-inkling2/tune-*.json` has no SoA entries; bump `CANDIDATES_VERSION` to 24 so old
choices are not reused against a different memory layout. The SoA key must include `soa` (else a canonical
choice can be replayed against SoA weights).

### 6.6 Prefill RAW staging (required before enabling SoA in `serve`)

Prefill already stages one superblock per row into LDS and decodes from the **canonical** byte offsets with
`rmis = a & 3`. Trick: for SoA tensors, build the same canonical field order in LDS but **dword-align `d`**, and
set `rmis = 0`:

- LDS row layout (`RWW` unchanged): word 0 = `d` (low 16 bits, high 16 pad), then `qs/grid` at byte 4, then the
  remaining fields at canonical offsets +2.
- IQ3: 4 (d) + 64 (qs) + 32 (aux) = 100 B = 25 words = `RWW` (existing `((98+2+3)/4)|1 = 25`). Decode offsets:
  qs `o+4+8ib+2l`, aux `o+68+4ib`, `o=0`.
- IQ2_S: 4 + 32 + 32 + 8 + 8 = 84 B = 21 words (`((82+2+3)/4)|1 = 21`); offsets 4/36/68/76.
- IQ2_XS: 4 + 64 + 8 = 76 B = 19 words; offsets 4/68.
- IQ2_XXS: 4 + 64 = 68 B = 17 words; offsets 4/68 (per group `[grid4][aux4]` preserved).
- `raw_load`/`raw_commit` (`gemm_mmq_v5.comp:103-132`, `gemm_mmq.comp:114-141`, `gemm2.comp:93-118`): replace
  the single 98 B misaligned copy with three plane copies per staged row (`d` u16 → LDS word 0; 16/8 dwords from
  the A plane; 8 dwords from the B/C plane), and write `RMIS[r] = 0`. All source offsets are aligned; the
  existing canonical decode code needs only the `+2` offset shift (constants above), not a rewrite.
- Also force `RAW=1`: the `RAW=0` global-decode path in `gemm_mmq_v5.comp:263-311`/`gemm_mmq.comp:258-275` reads
  canonical bytes directly from `row_bytes`; for SoA tensors, select the RAW=1 tile variants (host), or
  bail. `gemm2`'s `dq16(..., row_bytes, ...)` global path has the same rule.
- Push/spec plumbing: add a `SOA` specialization constant and `soa_a, soa_b` **appended at the end** of each
  prefill push (`gemm_mmq_v5.comp:53-58`, `gemm_mmq.comp`, `gemm2.comp:86-90`); the canonical sites append zeros.
  The plane offsets are expert-local, exactly as in mmv6; no other prefill field changes.
- Verification: the existing `gemm_mmq_check` already compares prefill GEMM vs `gemm2` on real bytes; add a SoA
  arm (repack one expert copy on device, run both layouts, require rel L2 ≤ 1e-2 and, for the *same* kernel,
  bit-identical where the tile path is identical).

### 6.7 `bench-mmv` / `AUX_PROF` / replay

Any in-process env sweep must run with `AUX_NO_REPLAY=1` or `AUX_PROF=1` (the decode replay cache keys on batch
shape and replays the first arm; kernel-kb dead-end 2026-11-27). `BENCH_ONLY=ffn_gate_up` selects the tensor in
`bench()` (`selftest.rs:1907`).

---

## 7. Why the expected gain is what it is (and what would falsify it)

### 7.1 What the repack removes

Per 32-weight group, per lane, IQ3:

| | canonical | SoA |
|---|---|---|
| global load instructions | 7 (`h16`, 2×`u16a` per `u32h`, ×3) | 3 (`h16` + one `Aligned-8` `uvec2` + one `u32`) |
| weight bytes fetched by the 8-lane row group | 96 B in 4 sector-straddling pieces | 64 B + 32 B contiguous, sector-exact |
| address math | `u32h` funnel/shift reconstruction, `&3` misalignment | direct `base + ib*8` |
| LUT reads | 12 | 12 (arm C2: 8) |

IQ2_S: 7 → 3 global loads; IQ2_XS: 6 → 3; IQ2_XXS: 5 → 2.

Per-wave effect: a wave iteration covers 4 gate + 4 up rows. The canonical `u16`-pair loads split each 8-lane
group into ~2 wavefronts per instruction; SoA's aligned `uvec2` is one coalesced 64 B run per row group. Total
weight-load wavefronts drop ~2×. That is the primary, testable claim: **KO=1 (loads only) should move
materially**, and the null-stream arm should already be near 490–500 GB/s on both layouts (the bytes are
contiguous either way over a full row, so DRAM sector waste is small once L2 merges adjacent superblocks).

### 7.2 Honest prediction table (in-engine, gate_up 2.17–2.38 ms = 304–335 GB/s)

| arm | predicted gate_up GB/s | basis |
|---|---|---|
| A only (SoA, same TLDS/WAVES/UNR) | +8…+18 % → 330–395 | ~2× fewer weight-load wavefronts; DRAM bytes ~unchanged |
| A + C (prefetch 1) | +12…+28 % → 340–430 | hides qs→LUT→dot chain at 2 resident waves/SIMD |
| A + C + D (WAVES 2, LUT arm best) | **+18…+40 % → 360–470** | target band 400–450; ceiling from the dot4 kernels' 441 GB/s on the same card/pools |
| dedup arm on top (n=4/8) | 1.00–1.05× over A+C | dedup already saves duplicate-expert bytes; layout is orthogonal |

Step-level: gate_up 725.9 MB → 1.55–1.69 ms at 430–470 GB/s vs 2.17–2.38 → **−0.5…−0.8 ms/step**
(4–6 % of a 12–13 ms step).

Falsifiers (must be reported, not hidden):
- `KO=1` on the canonical layout already ≥ 430 GB/s → the load structure is **not** the limiter; A will buy
  little, and the effort should move to D/dedup/prefill.
- Null-stream on the 218–225 GB/s cold rotating pool ≤ 300 GB/s → **that harness cannot show 400+ for any
  kernel**; the target must be restated against the in-engine stream or a pool that is genuinely streamable.
- SoA minus canonical < 5 % at KO=0 but ≥ 10 % at KO=1 → issue/latency is masked by another stall; pursue
  prefetch/occupancy before adopting.

---

## 8. Microbenchmark plan (A/B first, engine second)

### 8.1 Standalone Vulkan harness (no engine, no model changes)

Files: `/tmp/iq3soa_test.c` (copy of the `/tmp/deduptest.c` style: raw Vulkan compute, GPU timestamps,
interleaved arms, 8 warm-ups + 24 medians), `/tmp/iq3soa.comp` = `mmv6.comp` with the §4 patch (or copy
`mmv6_soa.prototype.comp` and add the LUT/prefetch constants), plus the canonical `mmv6.comp`.

Build:
```bash
glslc -O --target-env=vulkan1.3 -I/…/engine/shaders -o /tmp/mmv6.spv        /…/engine/shaders/mmv6.comp
glslc -O --target-env=vulkan1.3 -I/…/engine/shaders -o /tmp/mmv6_soa.spv    /tmp/mmv6_soa.comp
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/mmv6_soa.spv
cc -O2 -o /tmp/iq3soa_test /tmp/iq3soa_test.c -lvulkan -lm
```

Data: real GGUF tensor `blk.<L>.ffn_gate_up_exps.weight` (mmap, read-only; L in the 13 IQ3 layers for FMT 9;
pick one layer per format from the audit's list). Build the SoA twin on the host with §5.2.

Buffers/pools (match the existing cold protocol):
- `cold`: 128 experts × 2 rotating layers (IQ3: 496.2 MiB; IQ2_S: 2×208 MiB), deterministic routes:
  32 pairs → 20 unique, 64 pairs → 38 unique. Dispatch `i` uses layer `i%2`, so every dispatch streams a
  different ~1/2 of a >IC pool.
- `in-engine-like`: use the real `blk.9` tensor (248 MiB layer) with 8 pairs per dispatch and no rotation —
  this is the number to compare against 2.17–2.38 ms.
- `x`: one f32 row (2304), copied to all 64 activation rows (SITU xdiv = 8), fixed seed.

Arms (matrix; report median µs + GB/s of unique-expert bytes):
```
layout   ∈ {canonical, soa}
TLDS     ∈ {0 (L0/read-only tabs), 1 (LDS copy)}
SGN      ∈ {0, 2}
WAVES    ∈ {1, 2, 4, 8}
UNR      ∈ {0, 1, PF=1}
RPIO     ∈ {8, 16}
SITU     ∈ {1}                       (gate_up; keep the fused epilogue)
KO       ∈ {0, 1, 2, 3}              (diagnosis only: 1 loads-only, 2 no-LUT, 3 no-x)
pairs    ∈ {8, 32, 64}
```
Plus a **null-stream kernel** per layout: read each plane with `uvec4` grid-stride loads, same 80-CU grid; this
is the DRAM ceiling for that tensor/pool (expected 480–505; if it is 220, the pool is the problem).

Modes:
- `diff` — for every format and every arm: canonical vs SoA outputs must be `memcmp`-equal (u32 bits of
  `b.act`), 0 different. This is the hard gate; no timing claim without it.
- `cold` — the matrix on the rotating pool; medians only.
- `ko` — KO 0..3 × layouts at production WAVES; prints the decomposition (loads / LUT / x).
- `null` — null-stream ceiling per layout/pool.
- `dedup` — `mmv6_moe_dedup` SoA vs canonical, `PAIR_N` 1..8 × WAVES {2,4,8} (WAVES 2 is the cold-DRAM
  winner on the down projection; test it first for gate_up), 32/64 pairs, bit-diff + cold.
- `wave32` (optional, last) — only via a *new* SITU kernel: a 32-lane subgroup cannot use
  `subgroupShuffleXor(acc, 32)`, so each lane holds two accumulators for rows `r` and `r+ff` (same x, two weight
  streams). Sweep it against the wave64 kernel at the same rows/wave; reject on any bit-diff.

Timing rules (from the kb): GPU timestamps, 8 warm-ups, 24 interleaved medians (A,B,A,B…), report the median
ratio (not cross-run absolute); state the clock/thermal state; every arm in the same process.

### 8.2 Engine-level A/B (after the standalone `diff` is green)

```bash
# 1. bit-exactness of the new selftest (canonical vs SoA on one real expert)
cargo build --release -p cherry-inkling2-vulkan
CHERRY_IQ3_SOA=1 /mnt/dura/inkling/bin/cherry-inkling2-vulkan --model … --device 03:00.0 \
  selftest --filter soa          # 0 bit-different across all four formats + SITU on/off
# 2. prefill must be bit-clean through the adapted RAW staging
… selftest --filter mmq          # existing gemm_mmq parity, now with the SoA arm
# 3. kernel-time A/B (fresh process per arm; never two arms in one replay cache)
AUX_NO_REPLAY=1 AUX_PROF=1 CHERRY_IQ3_SOA=0 … bench   # baseline: moe_gate_up_situ ms/step
AUX_NO_REPLAY=1 AUX_PROF=1 CHERRY_IQ3_SOA=1 … bench   # adopt only if gate_up >= 10 % faster
# 4. logits / spec gate
… spec-check --widths 0,1,3,7      # 0 mismatches (SoA must be bit-identical)
… forward … && python tools/kl.py  # KL gate unchanged (ideally identical logits)
# 5. full step, 12x512, both arms interleaved
CHERRY_ADAPTIVE_W=0.45 … bench
```

Acceptance gates (all must hold):
1. `selftest --filter soa`: 0 bit-different, all four formats, SITU 0/1, `TLDS` 0/1, WAVES 1/2/4/8.
2. `selftest --filter mmq` with SoA: rel L2 ≤ 1e-2, 0 nonfinite, and the SoA/canonical outputs of the same
   prefill kernel bit-identical where the tile is identical.
3. `spec-check` widths 0,1,3,7: 0 mismatches; KL gate equal to the canonical arm.
4. `moe_gate_up_situ` ≥ 10 % faster at n=1 with `AUX_PROF`, and no other stage regresses (prefill included).
5. Whole-step ≥ 2 % at 12×512 (`bench`), else reject per ground rule 4 and record the measurement.

Record in `kernel-kb/records/2026-11-30_iq3-soa-repack_attemptNN.md` with the required header; add a dead-end
line for any arm that loses (e.g. `SGN=2`, pair-LUT, wave32) and, if the cold-pool 218–225 proves to be the
harness ceiling, a dead-end line stating that exact fact.

---

## 9. Verification performed in this worker (no GPU)

### 9.1 Permutation + dequant equality (Python, real tables from `sdk/weights`)

Implemented the canonical decoders for all four formats and the proposed SoA plane split, on randomized blocks
with valid fp16 `d` (63 blocks each for IQ3_XXS/IQ2_S at 7 rows × 9 sb; 45 each for IQ2_XS/IQ2_XXS at 5 rows × 9 sb):
- All four: repack → unrepack is byte-identical, the shader's per-lane addressing slices (`8ib`, `ib`, `2ib`)
  match the canonical bytes they replace, and every block dequantizes to the same 256 values.
- Plane sizes for 7 rows × 9 sb: IQ3 `126 / 6,048`; IQ2_S `126 / 2,016 / 2,016 / 1,008`; IQ2_XS `126 / 4,032 / 504`;
  IQ2_XXS `126 / 4,032`.
- Production offsets (`R=2304, SB=9`): every plane offset and every expert size is a 32-B multiple and exactly
  the original bytes for all four formats (§3.1–3.4, §3.6). Zero padding.

### 9.2 Shader

- `mmv6_soa.prototype.comp` compiles: `glslc -O --target-env=vulkan1.3 -Ishaders` → 249,924 B SPIR-V;
  `spirv-val --target-env vulkan1.3 --scalar-block-layout` → OK.
- SPIR-V inspection: `OpLoad %v2uint … Aligned 8` on the SoA grid fetch (one per branch), confirming the
  64-bit aligned load the layout is designed around; the `aux`/`u16` loads stay 4-/2-byte aligned.

### 9.3 Not verified (GPU-owned)

No timing, no VGPR count, no selftest run: the live service owns the card and this worker was read-only/no-GPU.
All GPU gates are listed in §8.2 and are mandatory before adoption.

---

## 10. Risks and mitigations

| risk | consequence | mitigation |
|---|---|---|
| a prefill kernel not adapted | silently wrong prefill (garbage weights) | consumer inventory §6.1, `bail!` on RAW=0 for SoA, SoA arm in `gemm_mmq_check`, KL gate |
| `row_bytes` semantic split | other kernels mis-address | `row_bytes` stays canonical; only `soa`-aware kernels use plane offsets; debug assert every dispatch |
| `Plan` sizing with padded experts | OOB write / truncated last expert | `n_exp*align32(total)+64` in `Model::upload_card`; assert at upload |
| expert stride not 32-aligned | misaligned `uvec2` (UB / split loads) | `expert_bytes = align32(total)`; production values already compliant |
| tuner replays a canonical choice | wrong output or slow path | key includes `-soa`; per-tensor assert `mmv6_fmt && wave64`; no fallback to `mmv_moe` |
| push size/offset drift | silent field shift in every kernel | append at end only; update dedup assert 128→140; grep all push sites §6.4 |
| RADV FMA contraction changes | 1–4 ULP diffs, bit-diff fails | copy the canonical expression tree verbatim; never add a runtime pair loop (existing L-032 lesson) |
| `U64v` alignment on odd rows | split 64-bit loads | align32 plane starts + 96/64/16/8 chunk strides; `ib*8`; asserted sizes |
| prefill RAW staging changes tile LDS | prefill NaN/regression | LDS row still `RWW` words; offsets +2; run `gemm_mmq_check` + 4k prefill parity |
| boot cost | +1–2 s | per-expert scratch, sequential 3-stream copies; optional (env off) |

Rollback: `CHERRY_IQ3_SOA=0` skips the repack entirely at load; no shader path changes for canonical tensors
(`SOA=0` is the current code plus 3 appended zero constants).

---

## 11. Implementation order (file-by-file)

1. **P0 host skeleton** — `model.rs`: `Soa` struct, `soa_layout`, `repack_expert`, `Tensor.soa`, upload hook,
   plan sizing; `gpu.rs`: `MMV6_SOA_IDX=13`, `mmv6_spec_full(..., soa)`, `mmv6_spec_soa`; push append at all
   sites; `tune.rs`: key/candidates; `engine.rs`: hard gates (§5.3). No behavior change with `CHERRY_IQ3_SOA=0`.
2. **P1 decode SoA** — `mmv6.comp` §4 (use the prototype as the diff base); `selftest.rs`: `soa_check`
   (four formats × SITU 0/1 × TLDS 0/1 × WAVES 1/2/4/8, canonical vs SoA `memcmp`).
3. **P2 dedup SoA** — `mmv6_moe_dedup.comp`/body, constants, push, bit-diff vs canonical (`diff` mode).
4. **P3 prefill staging** — the three RAW loaders (§6.6), force RAW=1 for SoA, add the `gemm_mmq_check` SoA arm.
5. **P4 tuning** — LUT arm, prefetch, WAVES/RPIO sweep (§8.1 `cold`), pick the per-format best; adopt per ground
   rule 4.
6. **P5 optional** — pair-LUT (C2), expanded signs (C3), wave32 variant. Wave32 needs a *new* kernel: with a
   32-lane subgroup the SITU pairing `subgroupShuffleXor(acc, 32)` is illegal; the alternative is two
   accumulators per lane over rows `r` and `r+ff` (same x, two weight streams). Low priority, do last.

Docs on adoption: `engine/LOG.md` (new L-number), `kernel-kb/records/…`, README best-known-config if the
default flips.

---

## Appendix A — exact per-format lane loads (production `K=2304`, `SB=9`)

| fmt | canonical per group | SoA per group |
|---|---|---|
| IQ3 | `h16(blk)`, `u32h(blk+2+8ib)`, `u32h(blk+6+8ib)`, `u32h(blk+66+4ib)` = 7 loads | `h16(wd+2sb)`, `U64v(wa+96sb+8ib)`, `U32(wa+96sb+64+4ib)` = 3 loads |
| IQ2_S | `h16`, `u32h(+2+4ib)`, `u32h(+34+4ib)`, `u8a(+66+ib)`, `u8a(+74+ib)` = 7 | `h16`, `U64v(wa+64sb+8ib)`, `u16a(wb+16sb+2ib)` = 3 |
| IQ2_XS | `h16`, `u32h(+2+8ib)`, `u32h(+6+8ib)`, `u8a(+66+ib)` = 6 | `h16`, `U64v(wa+64sb+8ib)`, `u8a(wb+8sb+ib)` = 3 |
| IQ2_XXS | `h16`, `u32h(+2+8ib)`, `u32h(+6+8ib)` = 5 | `h16`, `U64v(wa+64sb+8ib)` = 2 |

## Appendix B — file/line index for the diff

```
model.rs   126-144 Tensor, 175-179 open, 182-221 upload_card (196 plan, 204 write, 208 Tensor)
engine.rs  1688-1700 choice_s, 2205-2240 mmv_moe, 2242-2282 mmv_moe_situ,
           2306-2336 dedup_down, 2337-2376 dedup_gate_up, 3406-3410 dedup specs,
           3516-3530 situ call site, 3531-3549 fallback
tune.rs    33-52 min_wgs, 54-81 choice/situ, 103-124 mk_push, 142 CANDIDATES_VERSION, 178-327 tune_one
gpu.rs     116 ALIGN, 423-462 pipe, 643-712 mmv6 fmt/rpw/spec
mmv6.comp  11-25 constants, 27-34 LUT/shared, 59-97 helpers, 130-275 group_dot,
           262-273 IQ3, 144-157 IQ2_S, 278-372 main (345-352 loop)
dedup      mmv6_moe_dedup.comp:39-55,220-275; body.glsl:1-209; epilogue.glsl:1-26
dq.glsl    22-33 table map, 163-173 IQ3, 300-310 dq8s
prefill    gemm_mmq_v5.comp:36-51,103-132,263-315; gemm_mmq.comp:20-70,111-141,258-275;
           gemm2.comp:38-48,93-118,167-222
tables.rs  5-26
selftest.rs 355-470 situ_fuse_check, 1894-2017 bench, 2034-2058 membw
build.rs   1-30
```

## Appendix C — commands run to validate this spec (no GPU)

```bash
cd bespoke-infer/cores/cherry-inkling2-vulkan/engine
glslc -O --target-env=vulkan1.3 -Ishaders -o /tmp/mmv6_soa.spv mmv6_soa.prototype.comp
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/mmv6_soa.spv
spirv-dis /tmp/mmv6_soa.spv | grep 'OpLoad %v2uint'      # Aligned 8
python3 …                                                 # permutation + dequant equality, §9.1
```
