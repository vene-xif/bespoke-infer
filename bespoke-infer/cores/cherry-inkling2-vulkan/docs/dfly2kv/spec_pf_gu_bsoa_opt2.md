# Spec — `gemm_mmq_gu_q8.comp` BSOA opt2: LDS IQ2 LUTs + `dd` hoist + 64-bit xprefetch

Scope: `engine/shaders/gemm_mmq_gu_q8.comp` only (prefill fused gate_up, `SOA == 2u`, `RAW = 0u`, `RN = 4u` from `engine.rs:5177-5179`, `TM = 128`, `TN = 64`, `BUF = 2` at L60). Baseline 468.7 ms. All three changes must be **100 % bitwise identical** (same Q8_1 output bytes, same `YHASH`), add no barrier, no push/grid/replay-bit change, no VRAM change. Engine, selftest and other shaders untouched. Read-only task: no repo edits, no GPU run here.

Ground rules already consulted: `kernel-kb/index.md`, `kernel-kb/hardware/gfx1030/occupancy.md` (1 KiB LDS allocation granularity; 2 WG/CU = ≤32 KiB/WG; VGPR ≤128), `kernel-kb/deadends.md`, `engine/LOG.md` L-064…L-068, `engine/SPEC.md`. Implementation must create one `kernel-kb/records/2026-12-02_gu-bsoa-opt2_attempt01.md` and an `engine/LOG.md` entry (next free: L-072) with measured results.

## 1. IQ2 codebooks in LDS for SOA=2 (fmt 6/7/8 only)

### 1a. Conditional declarations — insert after L71 (the `SM` declaration)

```glsl
// BSOA-only IQ2 codebooks: exact table extents from dq.glsl:25-29 (mirrors dq16.glsl:6-8).
// Specialization-constant conditionals: fmt 9 keeps WT[384]+SM[256] and pays 8 B for these;
// fmt 6/7/8 keep WT[1] and pay only their own grid (+ksigns) here.
const bool  IQ2_LDS   = SOA == 2u && FMT >= FMT_IQ2_XXS && FMT <= FMT_IQ2_S;
const uint  IQ2_GRID  = FMT == FMT_IQ2_XXS ? 512u : FMT == FMT_IQ2_XS ? 1024u : 2048u;
const bool  IQ2_HASKS = FMT == FMT_IQ2_XXS || FMT == FMT_IQ2_XS;
shared uint IQ2G [IQ2_LDS ? IQ2_GRID : 1u];                 // grid words, verbatim from p.tabs
shared uint IQ2KS[IQ2_LDS && IQ2_HASKS ? 128u : 1u];        // T_KSIGNS, verbatim from p.tabs
```

`SOA`, `FMT` are `layout(constant_id=…)` at L40/L50, so all sizes are SPIR-V specialization constants (same mechanism as `WT` at L69). Do not touch `WT` (L69) or `SM` (L70-71): fmt 9's IQ3 tables stay exactly as shipped; `SM[16]` for fmt 6/7/8 is still the sign-mask table and is not replaced.

### 1b. Cooperative load — insert inside the `SOA == 2u` arm, immediately before the existing `barrier()` at L664

```glsl
if (IQ2_LDS) {
    uint lo = FMT == FMT_IQ2_XXS ? T_IQ2XXS : FMT == FMT_IQ2_XS ? T_IQ2XS : T_IQ2S;
    for (uint i = t; i < IQ2_GRID; i += 256u) IQ2G[i] = U32(p.tabs).v[lo + i];
    if (IQ2_HASKS)
        for (uint i = t; i < 128u; i += 256u) IQ2KS[i] = U32(p.tabs).v[T_KSIGNS + i];
}
barrier();   // L664 unchanged: now publishes WT / SM / IQ2G / IQ2KS
```

256 lanes stride 256 dwords: 2 iterations (fmt 6), 4 (fmt 7), 8 (fmt 8), 1 for the 128-word ksigns loop (`t < 128`). Uniform addresses per iteration → coalesced 4-B loads; **no new barrier**; the tables are immutable for the whole dispatch. L611-614 (`SM[t] = sign_mask4(t)`) and L615-619 stay as they are.

### 1c. Replace decode reads in `bsoa_decode_w` (L421-465) — only the memory space changes

| fmt | lines | old | new |
|---|---|---|---|
| 6 IQ2_XXS | L430, L431-432 | `U32(p.tabs).v[T_KSIGNS + …]`, `U32(p.tabs).v[T_IQ2XXS + 2u*gi]` / `+1u` | `IQ2KS[…]`, `IQ2G[2u*gi]` / `IQ2G[2u*gi+1u]` |
| 7 IQ2_XS | L439-441 | `T_KSIGNS + (q>>9u)`, `T_IQ2XS + 2u*gi` / `+1u` | `IQ2KS[q>>9u]`, `IQ2G[2u*gi]` / `IQ2G[2u*gi+1u]` |
| 8 IQ2_S | L451-452 | `T_IQ2S + 2u*gi` / `+1u` | `IQ2G[2u*gi]` / `IQ2G[2u*gi+1u]` (no ksigns; signs inline) |
| 9 | L454-461 | already `WT[…]` / `SM[…]` | unchanged |

Keep `gi`, `sg`, `apply_sign_mask4_z`, `SM[sg & 15u]`, `SM[sg >> 4u]`, `wsc` and the `Wi`/`Ws` writes (L463-464) verbatim. A `p.tabs` u32 and an LDS `uint` hold the same 32 bits, so all FP results are bit-identical. This removes 6 global codebook loads/tile for fmt 6/7 and 4 for fmt 8 in `bsoa_decode_w`.

### 1d. Exact LDS byte math

Declared bytes, current file (L62-84), `BUF = 2`, `TM = 128`, `TN = 64`, `RAW = 0`:

`Wi` 8,192 + `Ws` 1,024 (fmt 6/9, HALF_SCALE=0) or 2,048 (fmt 7/8) + `Wm` 4 + `Xi` 4,096 + `Xs` 512 + `Xsum` 4 + `WT` 4 (fmt 6/7/8) or 1,536 (fmt 9) + `SM` 64 (fmt 6/7/8) or 1,024 (fmt 9) + `FP4_LUT` 4 + `RW` 4 + `RMIS` 4.

| fmt | current true B | new LDS B | new true B | ceil/1 KiB | 2 WG |
|---|---:|---:|---:|---:|---:|
| 6 IQ2_XXS | 13,912 | 512·4 + 128·4 = **2,560** | **16,472** | 17,408 | 34,816 |
| 7 IQ2_XS  | 14,936 | 1,024·4 + 128·4 = **4,608** | **19,544** | 20,480 | 40,960 |
| 8 IQ2_S   | 14,936 | 2,048·4 = **8,192** | **23,128** | 23,552 | 47,104 |
| 9 IQ3_XXS | 16,408 | **0** | **16,408** | 17,408 | 34,816 |

Worst case +8 KiB more than the LOG L-067 shaderstats figures (14,336 / 15,360 B; `[INFERENCE]` the +424 B analytic delta is compiler padding/internal LDS) still gives 16,896 / 19,968 / 23,552 B, i.e. ≤24 KiB per WG. RN=8 selftest shape (`TN = 128`) adds 4,608 B → max 27,736 B (28 KiB allocated, 56 KiB for 2 WG). Every format stays ≤32 KiB/WG and ≤64 KiB for 2 WG/CU with ≥8 KiB margin. Verify with `reported + 1023 >= analytic_true` per `occupancy.md:10-13`; do **not** use the floored shaderstats number for occupancy.

## 2. Super-block `dd` hoist (L399-418, L421-423, L665-699)

`d` lives in the `[tile][sb][64]` plane, `sb = kb >> 3u`; it is constant for 8 consecutive K steps. Cache the *converted float* in one private register (add `float g_d;` next to `uint g_r, g_h;` at L103), so the `U16` load and `unpackHalf2x16` both vanish for 7 of 8 steps.

```glsl
void bsoa_load(uint k0, out uint qd, out uint aux, bool first) {
    uint kb = k0 >> 5u, sb = kb >> 3u;
    if (first || (kb & 7u) == 0u)                    // first = the k0 = kb prefetch (L678)
        g_d = unpackHalf2x16(uint(U16(g_dbase + uint64_t(sb * 128u)).v[0])).x;
    // qd / aux branches L405-417 unchanged, with BSOA_QW / BSOA_AW offsets
}

void bsoa_decode_w(uint b, uint qd, uint aux) {
    uint r = g_r, h = g_h;
    float d = g_d;                                    // was: unpackHalf2x16(dd).x (L423)
    ...
}
```

Call-site edits in `main()` (L662-705): `uint qd, aux, dd;` → `uint qd, aux;` (L665); `uint q0, a0, d0;` → `uint q0, a0;` (L668); L678 `bsoa_load(kb, q0, a0, true)` (forced: `g_d` has no value yet — equivalent to the literal `k0 == 0u` prefetch condition, but correct for any slice origin since shipped `kb % 256 == 0`); L679 `bsoa_decode_w(0u, q0, a0)`; L686 `bsoa_load(kb + TK, qd, aux, false)`; L694 `bsoa_decode_w(nb, qd, aux)`; L699 `bsoa_load(k0 + 2u * TK, qd, aux, false)`. The guard is the **only** new control flow: no barrier, no LDS write.

Prefetch is two tiles ahead, so the update at L699 (k0+2TK) happens after `bsoa_decode_w(nb, …)` at L694 and is consumed one iteration later — exactly when `kb` crosses an 8-step boundary. Bit-identical: the cached `g_d` is the same `unpackHalf2x16(U16).x` value, and `sb`/`rt`/row base are unchanged.

Global loads in `bsoa_load`: 3/step → 2 + 1/8 per step (24 → 17 dwords per 8 K steps, −29 % ≈ 1/3), plus no repeated `unpackHalf2x16`. Contingency if `g_d` ever lands in scratch: keep the identical guard but thread `dd` as the existing `out uint` (load `dd = floatBitsToUint(g_d)`); the load cut is unchanged.

## 3. `xpre_load` (L468-475) — one dwordx2 + guarded scale load

```glsl
void xpre_load(uint k0, uint pass, out uint w0, out uint w1, out float dv) {
    uint t = gl_LocalInvocationID.x;
    uint part = t & 3u;
    uint64_t xb = g_xa[pass] + uint64_t(k0 >> 5u) * 40ul;
    uvec2 q = U64v(xb + uint64_t(8u * part)).v[0];   // U64v: common.glsl:22, align 8
    w0 = q.x;                                        // xb + 8*part + 0 (old L472)
    w1 = q.y;                                        // xb + 8*part + 4 (old L473)
    dv = 0.0;
    if (part == 0u && g_xok[pass]) dv = F32(xb + 32ul).v[0];   // old L474
}
```

`xpre_commit` (L477-484) and all three call sites (L682, L688, L701) stay verbatim: only `part == 0u` stores `dv`, so the guarded lanes have exactly the same value (0.0 for out-of-range tokens). 256→256 dwordx2 loads per pass (2 U32 → 1 U64 per lane), and F32 scale loads 256→64 per pass (75 % fewer; more when tokens are invalid). Alignment: 40 B per Q8_1 block is a multiple of 8 and `g_xa` derives from the 256-B-aligned buffer base, so every `xb + 8*part` is 8-B aligned; verify the disassembly shows `global_load_dwordx2` (one `OpLoad` of `uvec2`), not two dword loads.

## Bit-exactness summary

1. Codebook bits copied verbatim from immutable `p.tabs` to LDS, same indices, same FP tree; no changed arithmetic order.
2. `g_d` is the identical f16→f32 conversion, refreshed on the same `sb` changes; no scale is reused across a superblock boundary (two-ahead prefetch ordering shown above).
3. The 64-bit load returns the same two dwords in the same order; the guarded `dv` is the value already discarded by `xpre_commit` in 3/4 lanes and all invalid tokens.

No change to push layout (124 B), dispatch spec `[fmt,1,16,4,32,1,wskip,0,0,1,2]`, grid, `TK`, `BUF`, barrier count/order, output epilogue (L717-764), decode path `mmv6`, or replay bit 27.

## VGPR / resource check (static gate; no GPU run in this task)

- Opt 1: LDS arrays consume 0 VGPR; codebook-load loop adds ≤2 transient VGPRs (`i`, loaded word) and one uniform `lo`; its live ranges die before L664 and do not overlap `g_acc`/dot temporaries. Expect 0 persistent VGPR delta.
- Opt 2: `g_d` adds 1 persistent float VGPR but deletes `dd` + `d0` (−2) → net −1, fewer `unpackHalf2x16` temporaries.
- Opt 3: `w0`/`w1` remain one dwordx2 pair (2 VGPRs); `dv` and the predicate reuse existing lanes; no new live range across the barrier.
- Gate for each BSOA specialization fmt 6/7/8: cold-cache `RADV_DEBUG=shaderstats` → **VGPR ≤128, 0 spills, Scratch 0, LDS true as tabulated, ≥2 WG/CU**; SPIR-V: codebook reads are `lds.*` (no `global_load` from `p.tabs` inside `bsoa_decode_w`), one `global_load_dwordx2` in `xpre_load`, and the `d` U16 load only inside the guarded block. Failure of any of these stops adoption.
- Remaining owner gate (not run here): `glslc -O --target-env=vulkan1.3` + `spirv-val` on all shaders, `cargo build`/`cargo test`, `selftest --filter bsoa` 0 FAIL with both wrong-reader controls and the swapped-q-half mutation still detecting diffs, 4096-token prefill byte-identical to the 468.7 ms baseline (same `YHASH`), then paired ABBA (accept only a >10 ms win with no other tag >1 ms), decode/spec-check unchanged. Keep `CHERRY_GU_BSOA` opt-in at 0.
