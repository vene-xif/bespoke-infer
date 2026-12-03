# SPEC — Block-Major BSOA (pf2) for IQ2 gate_up and NVFP4 down on `cherry-inkling2-vulkan`

**Status:** prototype-verified on the card; implementation-ready. Repo untouched (read-only task).
**Base:** `main @ e80ab51` + the in-progress fmt-9 BSOA (`spec_pf_gu_q8_bsoa.md`, `CHERRY_GU_BSOA`, replay bit 27).
**Platform:** RX 6900 XT (gfx1030 / NAVI21), RADV Mesa 26.0.8, glslc 2026.1, `MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats,nocache` for the static numbers.
**Probe tree:** `/tmp/bsoa2probe` (`gu_iq2.comp`, `down_nvfp4.comp`, `dec_dedup.comp` + `dec_dedup_body.glsl`, `vkbench5.c`; logs `f_{6,7,8}_{0,2}.log`, `fd_{0,2}_64.log`, `fd_0_32.log`, `dec_{0,2}.log`, `stats_*.txt`).

**Decision**

1. **ADOPT IQ2 (fmt 6 / 7 / 8) gate_up BSOA.** Clean: it reuses the fmt-9 BSOA layout switch, decode already has a BSOA framework (`mmv6.comp group_dot_bsoa`), and grouped decode already forces gate_up off mmv7 (`soa_gu`). Measured **−14.2 % / −37.1 % / −38.2 %** (fmt 6/7/8) per 2048-token chunk, output hash identical; BSOA fmt 7/8 additionally drop **208 → 128 VGPR (2 WGs/CU)**.
2. **DEFER NVFP4 (fmt 11) down BSOA.** It is a real but *small* win: **−5.6 % prefill** (2.6598 → 2.5107 ms per 2048-chunk) and **−6.3 %** on the dedup GEMV; hash identical. The hypothesised −17…−23 % does not exist on this tile: the down GEMM is compute-bound at **39.6 → 41.9 TOPS** (≈ 20 TMAC/s). It is not clean, because grouped decode (`n ≥ 2`) routes fmt-11 down through **mmv7/dq16**, which has no BSOA branch (a fourth reader, plus a push-ABI change), or it must give up grouped decode. Ship only if the owner accepts ~15 ms per 4096-token pass for that extra surface; the exact patch is given in §8 and is verified for prefill + dedup decode.

---

## 0. Executive facts (measured, this card)

| fact | value |
|---|---|
| gate_up tensors | 24 physical layers; **13 fmt 9, 11 IQ2** (`blk.0` XXS, `blk.4` XS, `blk.{1,2,3,5,6,7,8,12,18}` S) |
| gate_up MoE slots / forward step | 48 = prelude 6 x1 + core 12 x3 + coda 6 x1 |
| **IQ2 gate_up slots** | **19** = 1 IQ2_XXS + 1 IQ2_XS + **17 IQ2_S** — exactly the prompt's 19/48. Layers: `blk.0` XXS, `blk.4` XS, `blk.{1,2,3,5,6,7,8,12,18}` S; slots = prelude `{0..5}` x1 + core `{6,7,8,12}` x3 + coda `{18}` x1 = 19 |
| fmt 9 gate_up slots | 29 (unchanged by this spec) |
| down slots | **44 fmt 11 (NVFP4)** + 4 fmt 10 (IQ4_NL) |
| expert bytes | fmt 6 `66·9·2304 = 1,368,576`; fmt 7 `74·9·2304 = 1,534,464`; fmt 8 `82·9·2304 = 1,700,352`; fmt 11 `648·2304 = 1,492,992` |
| BSOA expert bytes | **identical to canonical, byte-for-byte permutation, no padding** (asserted by the plan) |
| VRAM delta | **0 B** (same arena; `expert_bytes` unchanged, also the split-K y stride) |
| IQ2 gate_up repacked bytes | 1·175.2 + 1·196.4 + 17·217.6 MiB ≈ **4.0 GiB** |
| NVFP4 down repacked bytes | 20·191.1 MiB ≈ **3.7 GiB** |

Prefill, 2048-token chunk (the engine's `--chunk 2048`; best of 8 runs × 5 reps):

| kernel | canonical (shipped path) | BSOA pf2 | delta | YHASH |
|---|---|---|---|---|
| IQ2_XXS gate_up (`RAW=1`) | 5.1318 ms | **4.4040 ms** | **−14.2 %** | `dd490120cfedac39` = |
| IQ2_XS gate_up (`RAW=1`) | 7.8433 ms | **4.9336 ms** | **−37.1 %** | `9adb1f0a851a3c68` = |
| IQ2_S gate_up (`RAW=1`) | 8.0045 ms | **4.9487 ms** | **−38.2 %** | `0a9420796d7ee4e1` = |
| NVFP4 down (`RAW=0 TK=64`, shipped default) | 2.6598 ms | **2.5107 ms** | **−5.6 %** | `8f82358289056721` = |
| NVFP4 down (`RAW=0 TK=32`) | 2.7475 ms | — | −8.6 % vs TK32 | same |

Decode (mmv6 MoE-dedup down, the shipped fmt-11 decode kernel; `WAVES=2 RPW=16 MAXR=4`, n=8 / 64 pairs, 20 reps × 8 runs):

| | canonical | BSOA | delta | hash |
|---|---|---|---|---|
| `mmv6_moe_dedup` fmt 11 | 0.1488 ms | **0.1394 ms** | **−6.3 %** | `be34733741670d3c` = |

Static gates (shaderstats, cold cache):

| module | VGPR | spills VGPR/SGPR | LDS | Scratch | occupancy |
|---|---|---|---|---|---|
| gu fmt 6 `RAW=1` | 128 | 0 / 0 | 23,552 | 0 | 2 WG/CU |
| **gu fmt 6 BSOA** | **128** | **0 / 0** | **14,336** | 0 | 2 WG/CU |
| gu fmt 7 `RAW=1` | **208** | 0 / 0 | 25,600 | 0 | **1 WG/CU** |
| **gu fmt 7 BSOA** | **128** | **0 / 0** | **15,360** | 0 | 2 WG/CU |
| gu fmt 8 `RAW=1` | **208** | 0 / 0 | 26,624 | 0 | **1 WG/CU** |
| **gu fmt 8 BSOA** | **128** | **0 / 0** | **15,360** | 0 | 2 WG/CU |
| down fmt 11 TK=64 canonical | 128 | 0 / 0 | 31,744 | 0 | 2 WG/CU |
| **down fmt 11 BSOA TK=64** | **128** | **0 / 0** | **31,744** | 0 | 2 WG/CU |
| dedup down canonical / BSOA | 64 / 64 | 0 / 0 | 2,048 / 2,048 | 0 | — |

Projection per 4096-token pass (= 2 chunks; IQ2 slot counts from the GGUF + slot map):

- IQ2 gate_up: 2 × (0.7278 + 2.9097 + 17 × 3.0558) = **−111.2 ms** on the probe's 298 ms baseline (−37.3 %). Scaled to the task's 260 ms baseline → **≈ 163 ms, −97 ms**.
- NVFP4 down: 2 × 44 × 0.1491 = **−13.1 ms** on 263 ms (−5.0 %) → **≈ 250 ms**.
- MoE GEMMs: 652 + 313.55 = 965.6 ms → ≈ 841 ms (−12.9 %) [INFERENCE: before other kernel interactions].
- Decode: −0.009 ms/step on the ~0.15 ms `moe_down` stage (no regression; tiny gain).

---

## 1. IQ2 gate_up BSOA — format

`rows = 2*ff = 2304`, `sb = K/256 = 9`, `bi = sb*8+ib = K-block index` (0..71). All planes expert-local; `d` is `[sb][row]` (block-major — note this differs from the fmt-9 BSOA, which kept `d` row-major; block-major is a free extra win for the one 2-B field per superblock).

```
PLANE            INDEX                      ELEMENT     SIZE (bytes)
d      @ 0       [sb][row]                  f16         rows*sb*2   = 41,472 (all fmts)
q      @ soa_a   fmt6: [bi][h][row]         u16         32 B/row/sb
                 fmt7: [bi][h][row]         u32         64 B/row/sb
                 fmt8: [bi][h][row]         u32         64 B/row/sb   (low16 q bytes 2h,2h+1; high16 sign bytes 2h,2h+1)
extra  @ soa_b   fmt6: [bi][row]            u32         32 B/row/sb   (canonical aux dword)
                 fmt7: [bi][row]            u8           8 B/row/sb   (canonical scale byte)
                 fmt8: [bi][row]            u16         16 B/row/sb   (low byte qh, high byte sc)
```

`soa_a = align32(rows*sb*2)`; `rows*sb*2 = 41,472` is already 32-B aligned, so no padding. `soa_b = soa_a + qsize`. Totals:

- fmt 6: 41,472 + 663,552 + 663,552 = **1,368,576**
- fmt 7: 41,472 + 1,327,104 + 165,888 = **1,534,464**
- fmt 8: 41,472 + 1,327,104 + 331,776 = **1,700,352**

All equal `canonical = block_bytes * (k/256) * rows`; the plan must return `None` (and the boot path must fail closed) otherwise.

### 1.1 Canonical → BSOA permutation (`model.rs`)

```rust
/// block-major planes for a repacked IQ2 gate_up expert. `bi = s*8 + ib`.
fn repack_expert_bsoa_iq2(fmt: u32, src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    let (bb, qsz) = match fmt { 6 => (66, 32), 7 => (74, 64), 8 => (82, 64), _ => unreachable!() };
    for row in 0..rows {
        for s in 0..sb {
            let p = &src[(row * sb + s) * bb..(row * sb + s) * bb + bb];
            dst[(s * rows + row) * 2..(s * rows + row) * 2 + 2].copy_from_slice(&p[0..2]);
            for ib in 0..8usize {
                let bi = s * 8 + ib;
                match fmt {
                    6 => {
                        for h in 0..2 {
                            let q = a + ((bi * 2 + h) * rows + row) * 2;
                            dst[q..q + 2].copy_from_slice(&p[2 + 8 * ib + 2 * h..2 + 8 * ib + 2 * h + 2]);
                        }
                        let x = b + (bi * rows + row) * 4;
                        dst[x..x + 4].copy_from_slice(&p[2 + 8 * ib + 4..2 + 8 * ib + 8]);
                    }
                    7 => {
                        for h in 0..2 {
                            let q = a + ((bi * 2 + h) * rows + row) * 4;
                            dst[q..q + 4].copy_from_slice(&p[2 + 8 * ib + 4 * h..2 + 8 * ib + 4 * h + 4]);
                        }
                        dst[b + bi * rows + row] = p[66 + ib];
                    }
                    8 => {
                        for h in 0..2 {
                            let q = a + ((bi * 2 + h) * rows + row) * 4;
                            dst[q..q + 2].copy_from_slice(&p[2 + 4 * ib + 2 * h..2 + 4 * ib + 2 * h + 2]);
                            dst[q + 2..q + 4].copy_from_slice(&p[34 + 4 * ib + 2 * h..34 + 4 * ib + 2 * h + 2]);
                        }
                        let x = b + (bi * rows + row) * 2;
                        dst[x] = p[66 + ib];
                        dst[x + 1] = p[74 + ib];
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}
```

(Every source byte appears once; keep the existing `soa_repack_b` loop and dispatch on `fmt`.)

### 1.2 Plan / upload plumbing

- `soa_layout_block(fmt, rows, k)`: accept `6 | 7 | 8 | 9`; sizes above. `soa_plan_b` unchanged except `ggml_block_bytes(fmt)` already covers 6/7/8/9.
- `Model::layout_of`: today only `.ffn_gate_up_exps.weight` and `fmt == 9 && gate_up_bsoa_on()`. Change to: for a gate_up tensor, if `gate_up_bsoa_on()` and `fmt ∈ {6,7,8,9}` → `soa_plan_b(fmt)`; fail closed if `None`. Replace the existing `repack_expert_bsoa` with a `match fmt { 9 => old, 6|7|8 => new }`.
- `upload_card` needs no change: `eb = total == canonical`, arena sized `eb*nexp + 64`, no extra VRAM. `row_bytes` stays canonical (`594/666/738`).
- Prefill load cost: one extra host permutation per expert (~4.0 GiB of copied bytes for the IQ2 tensors); measure boot time, the fmt-9 repack cost was +1.3 s for 3.38 GiB.

### 1.3 Prefill shader (`gemm_mmq_gu_q8.comp`, pf2 SOA == 2 path)

The fmt-9 pf2 already has `bsoa_load` / `bsoa_decode_w` / `xpre_*` and the one-barrier-per-32-K loop. Only the two BSOA functions gain the IQ2 branches (code exactly as measured; `TM=128`, `rows=2*p.M`, `h = t/TM`, `r = t & (TM-1)`, `bi = kb`, `wrow = row_addr(r)`):

```glsl
void bsoa_load(uint k0, out uint qd, out uint aux, out uint dd) {
    // ... fmt 9 branch unchanged ...
    dd = uint(U16(g_wbase + uint64_t(sb * rows + wrow) * 2ul).v[0]);   // IQ2: d block-major
    if (FMT == FMT_IQ2_XXS) {
        qd  = uint(U16(g_wbase + uint64_t(p.soa_a) + uint64_t((bi*2u + h) * rows + wrow) * 2ul).v[0]);
        aux = U32 (g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow) * 4ul).v[0];
    } else if (FMT == FMT_IQ2_XS) {
        qd  = U32 (g_wbase + uint64_t(p.soa_a) + uint64_t((bi*2u + h) * rows + wrow) * 4ul).v[0];
        aux = uint(U8 (g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow)).v[0]);
    } else { // IQ2_S
        qd  = U32 (g_wbase + uint64_t(p.soa_a) + uint64_t((bi*2u + h) * rows + wrow) * 4ul).v[0];
        aux = uint(U16(g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow) * 2ul).v[0]);
    }
}

void bsoa_decode_w(uint b, uint qd, uint aux, uint dd) {
    // fmt 9 branch unchanged ...
    float d = unpackHalf2x16(dd).x;
    int wp[4]; float wsc;
    if (FMT == FMT_IQ2_XXS) {
        wsc = d * (0.5 + float(aux >> 28u)) * 0.25;
        [[unroll]] for (uint l2 = 0u; l2 < 2u; ++l2) {
            uint gi = (qd >> (8u*l2)) & 255u;
            uint sg = U32(p.tabs).v[T_KSIGNS + ((aux >> (7u*(2u*h + l2))) & 127u)];
            wp[2u*l2]      = apply_sign_mask4_z(U32(p.tabs).v[T_IQ2XXS + 2u*gi],     SM[sg & 15u]);
            wp[2u*l2 + 1u] = apply_sign_mask4_z(U32(p.tabs).v[T_IQ2XXS + 2u*gi + 1u], SM[sg >> 4u]);
        }
    } else if (FMT == FMT_IQ2_XS) {
        wsc = d * (0.5 + float((aux >> (4u*h)) & 15u)) * 0.25;
        [[unroll]] for (uint l2 = 0u; l2 < 2u; ++l2) {
            uint q  = (qd >> (16u*l2)) & 0xFFFFu;
            uint gi = q & 511u;
            uint sg = U32(p.tabs).v[T_KSIGNS + (q >> 9u)];
            wp[2u*l2]      = apply_sign_mask4_z(U32(p.tabs).v[T_IQ2XS + 2u*gi],     SM[sg & 15u]);
            wp[2u*l2 + 1u] = apply_sign_mask4_z(U32(p.tabs).v[T_IQ2XS + 2u*gi + 1u], SM[sg >> 4u]);
        }
    } else { // IQ2_S
        uint qs = qd & 0xFFFFu, sgs = qd >> 16u;
        uint qh = aux & 255u, sc = aux >> 8u;
        wsc = d * (0.5 + float((sc >> (4u*h)) & 15u)) * 0.25;
        [[unroll]] for (uint l2 = 0u; l2 < 2u; ++l2) {
            uint l  = 2u*h + l2;
            uint gi = ((qs >> (8u*l2)) & 255u) | ((qh << (8u - 2u*l)) & 0x300u);
            uint sg = (sgs >> (8u*l2)) & 255u;
            wp[2u*l2]      = apply_sign_mask4_z(U32(p.tabs).v[T_IQ2S + 2u*gi],     SM[sg & 15u]);
            wp[2u*l2 + 1u] = apply_sign_mask4_z(U32(p.tabs).v[T_IQ2S + 2u*gi + 1u], SM[sg >> 4u]);
        }
    }
    [[unroll]] for (uint k4 = 0u; k4 < 4u; ++k4) Wi[b][4u*h + k4][r] = wp[k4];
    Ws[b][HALF_SCALE ? h : 0u][r] = wsc;
}
```

Everything else (the `SOA == 2` main loop, `SM` init, `xpre_load/xpre_commit`, `RAW`/`KO` paths) is already in the fmt-9 pf2 landing; the IQ2 `SM[16]` init (`if (FMT <= FMT_IQ2_S && t < 16) SM[t] = sign_mask4(t)`) is already present. The host dispatch must pass `RAW = 0` and `SOA = soa_flag() = 2` for BSOA gate_up (today the fused dispatch hardcodes `RAW = 1`; change word 7 to `if bsoa {0} else {1}`).

**Why it wins:** at `RAW=1` the IQ2 tile stages 66/74/82-B superblocks into `RW[]` and decodes from LDS; fmt 7/8 additionally blow up to **208 VGPR** (one WG/CU). BSOA reads each field with one coalesced load (a wave of 32 lanes = one contiguous 128–512-B run), drops LDS by ~10 KiB, and lands at 128 VGPR / 2 WGs/CU. The fmt-6 win is smaller because its `RAW=1` tile was already 128 VGPR.

### 1.4 Decode reader (`mmv6.comp group_dot_bsoa`, IQ2 branch)

Gate_up under a repacked tensor is forced off the grouped/dedup paths by the existing `soa_gu` / BSOA guards; it decodes through `mmv6`'s `group_dot_bsoa` (one lane owns a whole 32-weight block). Extend it exactly as follows (`row` = `ridx`, `rows = 2*p.M` for SITU=1):

```glsl
// fmt 6: d = h16(wbase + (sb*rows + row)*2)
//        gq = u16(a + ((bi*2)*rows+row)*2) | (u16(a + ((bi*2+1)*rows+row)*2) << 16)
//        aux = u32(b + (bi*rows+row)*4)
// fmt 7: q01 = u32(a + ((bi*2)*rows+row)*4); q23 = u32(a + ((bi*2+1)*rows+row)*4);
//        sc  = u8 (b + bi*rows+row)
// fmt 8: a0 = u32(a + ((bi*2)*rows+row)*4); a1 = u32(a + ((bi*2+1)*rows+row)*4);
//        qs = (a0 & 0xFFFF) | (a1 & 0xFFFF)<<16 ; sg = (a0>>16) | (a1>>16)<<16
//        hxsc = u16(b + (bi*rows+row)*2); qh = hxsc & 255; sc = hxsc >> 8
```

then reuse `group_dot_bsoa`'s per-`l` `gd(...)`/scale tree with the canonical `dB`/`0.25` factors. The weight-field decode is proven bit-identical by §0 (the prefill BSOA path uses the same tables and produced identical hashes from identical bytes); the mmv6 lane remap is the only new code and must be gated by the existing `soa` selftest (extend it to fmt 6/7/8 canonical-vs-BSOA `to_bits` diffs, as the fmt-9 fixture does).

**SITU wave clamp:** `tune.rs` currently raises `WAVES >= 2` for BSOA only when `t.fmt == 9` (`mmv6_choice_s`, the SITU sector-fill clamp). Extend that predicate to `fmt ∈ {6,7,8,9} && soa.c == SOA_BLOCK`; otherwise a one-wave SITU choice reads half-populated 32-B sectors. The `-bsoa` tune key already separates the choices.

**Not affected / must stay refused:** `mmv6_moe_dedup` gate_up (already refuses BSOA); `mmv7` gate_up (`g_gu = grouped && !soa_gu` already forces per-row `mmv6`); `gemm2` (boot requires MMQ); tune key already carries `-bsoa`.

### 1.5 Gates

- Replay bit **27** (`ARM_GU_BSOA`) is already set for all K; extend the boot assert's "fmt 9 existence" to "fmt 6/7/8/9 existence" and the repackability error message.
- GPU: `cargo test -p bespoke-cherry-inkling2` (selftest `soa` arms for fmt 6/7/8), shaderstats ≤ 128 VGPR / 0 spills / 0 scratch / 2 WGs/CU for each fmt, `pf_bench_gate.sh` 4096-token ABBA, KL on the 4-case prefill + 21-case decode, `--spec-check --widths 0,1,3,7` (0 mismatches).
- Expected card result: IQ2 gate_up **≈ −97 ms per 4096-token pass**; whole prefill ≈ −4…−6 % (2020 → ~1900 ms) [INFERENCE].

---

## 2. NVFP4 down BSOA — format (verified, recommend defer)

`rows = M = 2304`, `K = 1152`, `bi = K/32-block index` (0..35), `h = 0/1` (16-value sub-block).

```
values @ soa_a = 0      [bi][h][row]  uvec2 (8 B = canonical bytes 4 + 8*j .. +8,
                                       j = 2*(bi&1)+h)                = rows*(K/32)*16 = 1,327,104 B
scales @ soa_b = 1,327,104  [bi][row]  u16 (canonical bytes 2*(bi&1), 2*(bi&1)+1) = rows*(K/32)*2 = 165,888 B
total = 1,492,992 B = 648 * 2304 = canonical
```

Repack (per expert, `b64 = 0..K/64-1`, `p = src + (row*(K/64) + b64)*36`):

```rust
for j in 0..4 {  // j = 2*(bi&1)+h
    let qidx = 4*b64 + j;
    dst[a + (qidx*rows + row)*8 .. +8].copy_from_slice(&p[4 + 8*j .. 4 + 8*j + 8]);
}
dst[b + ((2*b64)      * rows + row)*2 .. +2].copy_from_slice(&p[0..2]);
dst[b + ((2*b64 + 1)  * rows + row)*2 .. +2].copy_from_slice(&p[2..4]);
```

Shader path (`gemm_mmq_v5.comp`, `SOA == 2`, `FMT == 11`, **TK = 64**, BUF stays 2 → LDS 31,744 B, 2 WGs/CU):

```glsl
void bsoa_dn_load(uint k0, out uvec2 xv, out uint sc) {
    uint kb = k0 >> 5u, r = gl_LocalInvocationID.x >> 1u, h = gl_LocalInvocationID.x & 1u;
    uint rows = p.M, wrow = g_m0 + r;
    xv = U64v(g_wbase + uint64_t(p.soa_a) + uint64_t((kb*2u + h)*rows + wrow)*8ul).v[0];
    sc = uint(U16(g_wbase + uint64_t(p.soa_b) + uint64_t(kb*rows + wrow)*2ul).v[0]);
}
void bsoa_dn_decode(uint b, uint blk32, uvec2 xv, uint sc) {
    uint r = gl_LocalInvocationID.x >> 1u, h = gl_LocalInvocationID.x & 1u;
    if (g_m0 + r < p.M) {
        Ws[b][2u*blk32 + h][r] = UE4M3[(sc >> (8u*h)) & 255u];
        Wi[b][8u*blk32 + 4u*h][r]     = fp4_packed4(xv.x, 0u);
        Wi[b][8u*blk32 + 4u*h + 1u][r] = fp4_packed4(xv.x, 1u);
        Wi[b][8u*blk32 + 4u*h + 2u][r] = fp4_packed4(xv.y, 0u);
        Wi[b][8u*blk32 + 4u*h + 3u][r] = fp4_packed4(xv.y, 1u);
    }
}
```

The activation prefetch is the shipped fmt-11 `stage_x_q` load moved one step ahead (`uvec4` at `+h*16`, `permute_fp4_x` at commit, `Xs` on `h==0`, **guard `tok < TN`** — omitting that guard was the only bug found and it corrupted LDS). The main loop is the same 1-barrier-per-TK structure as pf2, with `NK = TK/32` unrolled prefetch slots, `dots(b, k0>>5)`. Force `TK = 64` for a BSOA down tensor (both `TK=32/64` are bit-identical; TK=64 is 2.5 % faster in the probe).

### 2.1 Why the win is only −5.6 %

Per workgroup: 128 rows × 64 tokens × 1152 K = 9.44 M MACs against 83 KiB of weights → **114 MACs/byte**. Measured 52.66 G MACs in 2.6598 ms = **19.8 TMAC/s (39.6 TOPS)** canonical, **20.9 TMAC/s (41.9 TOPS)** BSOA. The kernel is compute/issue-bound, not L1-transaction-bound; coalescing recovers only the load-issue + barrier slack. Do not expect the IQ3 gate_up −18 % here — the gate_up tile is far more load/issue-limited (and fmt 7/8 were at 1 WG/CU).

### 2.2 Decode readers — the blocker for "clean"

- `mmv6_moe_dedup_body.glsl` fmt-11 branch + `mmv6_dedup_down`: **verified** (−6.3 %, hash identical) with the patch in §8.1 (planes base `g_wa/g_wb`, `wr = ridx`).
- `mmv6.comp group_dot_bsoa` fmt-11: same formula as the dedup body (§8.1), for the ungrouped non-dedup path.
- **`mmv7.comp` / `dq16.glsl` (grouped decode, `n ≥ 2`) has no BSOA branch and its push has no `soa` words.** This is the blocker. Either:
  - extend `dq16()` + the `mmv7` push with `soa_a/soa_b` and a BSOA fmt-11 branch (new replay bit), or
  - set `g_dn = grouped && !soa_dn` so 2..8-row batches use the verified `mmv6_moe_dedup` and n>8 uses `mmv6` — both BSOA-capable; this gives up grouped-down decode and must be A/B'd for batched decode.
- `gemm2` (non-MMQ prefill fallback) cannot read BSOA: boot must require the v5 down path (`mmq_active && mmq_v5 && XQ && TK 64-aligned`).

Given the size of this surface for −13 ms/pass, **the recommendation is defer**, unless the owner wants the prefill number and accepts the grouped-decode work.

---

## 3. Replay bits / toggles

- IQ2 gate_up: reuse **bit 27** `ARM_GU_BSOA` and `CHERRY_GU_BSOA=1`; extend the boot asserts to fmt 6/7/8 and the `CHERRY_GATE_UP_SOA` interaction unchanged.
- NVFP4 down (if adopted): new strict `CHERRY_DN_BSOA` (default 0) and `ARM_DN_BSOA = 1 << 30` (bits 11/15/22/30/31 free; 27 is gate_up BSOA). Set it for all K when the down tensor is BSOA. The down v5 dispatch already passes `t.soa_flag()` in spec word 11, so the shader switch is automatic once the tensor is repacked.
- No push-ABI change for IQ2 (gu push already carries `soa_a/b/c`); the down v5 push already does too. `mmv6_moe_dedup` already carries `soa_a/b/c`.

---

## 4. Verification checklist (all must pass before a default leaves 0)

1. Static: 99/99 `glslc -O --target-env=vulkan1.3 -Iengine/shaders` + `spirv-val`; specialized defaults via `spirv-opt --set-spec-const-default-value`.
2. Shaderstats cold cache: gu fmt 6/7/8 BSOA ≤ 128 VGPR, 0 spills, Scratch 0, LDS 14,336/15,360; down BSOA TK=64 128 VGPR / 31,744 LDS (2 WGs/CU); dedup 64 VGPR.
3. Bit gates: selftest `soa` canonical-vs-BSOA for fmt 6/7/8 (gate_up) and fmt 11 (down + dedup), 0 `to_bits` diffs; `--spec-check --widths 0,1,3,7` 0 mismatches.
4. GPU ABBA 4096 tokens (2 × 2048): IQ2 gate_up −≈97 ms; KL on 4-case prefill + 21-case decode; logits top-1 unchanged.
5. Load-time: measure boot seconds with the extra 4.0 GiB (gate_up) / 3.7 GiB (down) permutations.
6. Rollback: env toggle 0 restores canonical bytes at upload; the replay bit prevents CB cross-replay.

---

## 5. Risks / when not to apply

- **Don't mix layouts**: every reader of the tensor must be BSOA-aware. For IQ2 gate_up that is `gemm_mmq_gu_q8` (prefill), `mmv6` (decode) and the tune key; the grouped/dedup gate_up paths are already excluded by design (`soa_gu`, boot asserts). For fmt 11 down it is `gemm_mmq_v5`, `mmv6`, `mmv6_moe_dedup`, **and `mmv7`/`dq16`** (or a grouped fallback).
- **No padding**: `expert_bytes` is also the split-K y stride; a plan whose total ≠ canonical must fail boot, not pad.
- **`spec == 2`**: the auto paths already select the same kernels; `mmv7` is never used for spec 2, so only the v5/mmv6 readers apply there.
- **`AUX_EMU=1`**: no canonical-byte emulation exists for a layout override; refuse (same as fmt 9).
- **`CHERRY_MOE_TN128` / A256**: the BSOA gu path is the RM=8 / RN=4 / TK=32 tile; keep the fmt-9 boot asserts (no TN128/A256/dedup-GU).
- **fmt 10 (IQ4_NL)**: untouched; BSOA is fmt 6/7/8/9 gate_up and fmt 11 down only.

---

## 6. Repro (probe)

```sh
cd /tmp/bsoa2probe
# gate_up: layout 0 = canonical, RAW=1 = shipped path; layout 2 = BSOA, SOA=2
./vkbench5 --spv gu_iq2.spv --fmt 8 --geo 0 --layout 0 --spec 8,1,16,4,32,1,1,1,0,1,0 --ntok 2048 --grid 18,0,1 --reps 5 --runs 8
./vkbench5 --spv gu_iq2.spv --fmt 8 --geo 0 --layout 2 --spec 8,1,16,4,32,1,1,0,0,1,2 --ntok 2048 --grid 18,0,1 --reps 5 --runs 8
# down: v5 spec [FMT,MOE,TX,RN,TK,KS,WSKIP,RAW,KO,XQ,RM,SOA,REGX]
./vkbench5 --spv down_nvfp4.spv --fmt 11 --geo 1 --layout 0 --spec 11,1,16,4,64,1,1,0,0,1,8,0,0 --ntok 2048 --grid 18,0,1 --reps 5 --runs 8
./vkbench5 --spv down_nvfp4.spv --fmt 11 --geo 1 --layout 2 --spec 11,1,16,4,64,1,1,0,0,1,8,2,0 --ntok 2048 --grid 18,0,1 --reps 5 --runs 8
# decode dedup (geo 2; 140-B push, WAVES=2 RPW=16 MAXR=4, native 64-lane subgroups)
./vkbench5 --spv dec_dedup.spv --fmt 11 --geo 2 --layout 0 --spec 11,36,1,2,128,16,0,4,1,0 --ntok 8 --cap 4 --grid 72,64,1 --reps 20 --runs 8
./vkbench5 --spv dec_dedup.spv --fmt 11 --geo 2 --layout 2 --spec 11,36,1,2,128,16,0,4,1,2 --ntok 8 --cap 4 --grid 72,64,1 --reps 20 --runs 8
```

`vkbench5` asserts `soa_b + exsz == expert_bytes` for both layouts; the `YHASH` line is the bit gate.

---

## 7. Exact diff summary (IQ2 adoption)

| file | change |
|---|---|
| `engine/src/model.rs` | `soa_layout_block`: fmt 6/7/8 sizes; IQ2 dispatch in `repack_expert_bsoa`; `layout_of`: fmt 6/7/8 under `CHERRY_GU_BSOA`; boot assert message/count. |
| `engine/shaders/gemm_mmq_gu_q8.comp` | `bsoa_load` / `bsoa_decode_w` IQ2 branches (above); no other change. |
| `engine/shaders/mmv6.comp` | `group_dot_bsoa` IQ2 field reads (above). |
| `engine/src/engine.rs` | fused dispatch word 7: `RAW = 0` when `soa_flag()==2`; extend boot asserts to fmt 6/7/8; selftest arm list. |
| `engine/src/selftest.rs` | extend the `soa` fixture to fmt 6/7/8 canonical-vs-BSOA and the mmv6 reader. |
| `engine/src/tune.rs` | extend the BSOA+SITU `WAVES >= 2` clamp from `fmt == 9` to `fmt ∈ {6,7,8,9}` (the `-bsoa` key and `SOA` spec are already generic). |

## 8. NVFP4 down patch (if adopted)

### 8.1 Dedup body / mmv6 BSOA fmt-11 (verified in isolation)

```glsl
// mmv6_moe_dedup_body.glsl fmt 11, and the mmv6.comp group_dot_bsoa fmt-11 branch
uint64_t blk = SOA == 2u ? 0ul : row + uint64_t(g >> 1) * 36u;
uint s0 = 2u * (g & 1u);
uint sc = SOA == 2u
    ? u16a(g_wb + (uint64_t(g) * uint64_t(p.M) + uint64_t(uint(row))) * 2ul)
    : u16a(blk + s0);
for (uint h = 0u; h < 2u; ++h) {
    uint qv[2];
    for (uint i = 0u; i < 2u; ++i) {
        if (SOA == 2u) {
            uvec2 v = U64v(g_wa + (uint64_t(2u*g + h) * uint64_t(p.M) + uint64_t(uint(row))) * 8ul).v[0];
            qv[0] = v.x; qv[1] = v.y;
        } else {
            qv[i] = u32h(blk + 4u + (s0 + h) * 8u + 4u * i);
        }
        /* canonical lo/hi FP4 table math unchanged */
    }
}
```

`mmv6_moe_dedup.comp`/`mmv6.comp`: for `SOA == 2`, set `g_wa = wbase + soa_a`, `g_wb = wbase + soa_b`, `g_wd = wbase`, and pass `wr = ridx` (block-major planes are indexed by (block,row), not by a row byte address).

### 8.2 Remaining work for a clean ship

1. `mmv7.comp` + `dq16.glsl`: add `SOA`/`soa_a`/`soa_b` to the mmv7 push and a fmt-11 BSOA branch in `dq16()` (values `[bi][h][row]` uvec2 at `g_wa`, scale u16 at `g_wb`); new replay bit 30. **Or** `g_dn = grouped && !soa_dn` and measure the grouped-down fallback.
2. Boot asserts: wave64, `mmq_active && mmq_v5 && mmq_xq`, down fmt 11, `TK` 64-aligned, dedup maxr range, no `AUX_DN` override, no `CHERRY_MOE_TN128`.
3. Selftest: fmt-11 BSOA vs canonical `to_bits` for the v5 tile (TK32/64), `mmv6`, `mmv6_moe_dedup`, and mmv7 (if kept).
4. ABBA/ KL/ spec-check as in §4. Measured expectation: **−13 ms/pass prefill, −0.01 ms/step decode**; if that is not worth the mmv7 surface, leave `CHERRY_DN_BSOA=0`.
