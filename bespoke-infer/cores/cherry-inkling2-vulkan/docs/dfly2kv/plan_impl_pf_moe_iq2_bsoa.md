# Implementation Plan — IQ2 (fmt 6/7/8) gate_up Block-Major BSOA (pf2)

Target core: `bespoke-infer/cores/cherry-inkling2-vulkan`. Scope is **IQ2 gate_up only**; NVFP4 down BSOA deferred (spec §2/§8). Reuses `CHERRY_GU_BSOA=1` and replay bit 27. `CANDIDATES_VERSION` stays **27**.

Base: `main @ e80ab51` plus the in-progress fmt-9 BSOA landing. All edits are guarded so canonical bytes / `CHERRY_GU_BSOA=0` remain byte-identical.

## 0. Gate preconditions (must already hold)

- `CHERRY_MMQ=1`, `CHERRY_GU_FUSE_Q8=1`, `CHERRY_SITU_Q8=1`, wave64, XQ=1.
- `CHERRY_MOE_DEDUP_GU=0`, `CHERRY_MOE_TN128=0`, `CHERRY_A256=0`, `AUX_GU=(64,16,32)`, `hp.ff % 64 == 0`.
- `AUX_EMU` unset (no canonical-byte emulation for a layout override).
- Model has at least one fmt 6/7/8/9 `ffn_gate_up_exps.weight` (boot assert updated).

## 1. Rust model layer — `engine/src/model.rs`

### 1.1 `soa_layout_block`

Replace the fmt-9-only guard with per-format plane sizes. `d` is **block-major** (`[sb][row]`) for IQ2, row-major (`[row][sb]`) for fmt 9; the `a`/`b`/total arithmetic is the same shape, only the expert-local permutation differs.

```rust
pub fn soa_layout_block(fmt: u32, rows: usize, k: usize) -> Option<(usize, usize, usize)> {
    if !matches!(fmt, 6 | 7 | 8 | 9) || k == 0 || k % 256 != 0 { return None; }
    let sb = k / 256;
    let d = rows * sb * 2;
    let a = align32(d);
    let (qs, extra) = match fmt {
        6 => (rows * sb * 32, rows * sb * 32),   // q 2B/h*2h, aux u32
        7 => (rows * sb * 64, rows * sb * 8),     // q u32*2, aux u8
        8 => (rows * sb * 64, rows * sb * 16),    // q u32*2, aux u16
        9 => (rows * sb * 64, rows * sb * 32),    // fmt-9 BSOA
        _ => unreachable!(),
    };
    let b = a + qs;
    let total = b + extra;
    Some((a, b, total))
}
```

Totals (must equal canonical, `total == canonical` gate in `soa_plan_b`): fmt6 1,368,576; fmt7 1,534,464; fmt8 1,700,352; fmt9 2,032,128.

### 1.2 `repack_expert_bsoa` dispatch

Rename the old fmt-9-only function to `repack_expert_bsoa_fmt9` and add the IQ2 permutation from spec §1.1. Dispatch:

```rust
fn repack_expert_bsoa(fmt: u32, src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    match fmt {
        9 => repack_expert_bsoa_fmt9(src, dst, rows, sb, a, b),
        6 | 7 | 8 => repack_expert_bsoa_iq2(fmt, src, dst, rows, sb, a, b),
        _ => unreachable!(),
    }
}
```

`repack_expert_bsoa_iq2` is the spec §1.1 block: `d` block-major `dst[(s*rows+row)*2] = p[0..2]`; for each `ib` (0..8), `bi = s*8+ib`:
- fmt6: q two u16 at `a + ((bi*2+h)*rows+row)*2` from `p[2+8*ib+2*h..]`; aux u32 at `b + (bi*rows+row)*4` from `p[2+8*ib+4..2+8*ib+8]`.
- fmt7: q two u32 at `a + ((bi*2+h)*rows+row)*4` from `p[2+8*ib+4*h..]`; aux u8 at `b + bi*rows+row` from `p[66+ib]`.
- fmt8: q two u32 at `a + ((bi*2+h)*rows+row)*4`, low 16 bits q bytes `p[2+4*ib+2*h..]`, high 16 bits sign bytes `p[34+4*ib+2*h..]`; aux u16 at `b + (bi*rows+row)*2`, low byte `p[66+ib]`, high byte `p[74+ib]`.

`soa_repack_b` already calls `repack_expert_bsoa`; just make it pass `fmt` through (it already does).

### 1.3 `Model::layout_of`

```rust
if fmt == 9 && gate_up_bsoa_on() {
    let r = soa_plan_b(9, &info.dims)...; return Ok(Some(r));
}
if gate_up_bsoa_on() && matches!(fmt, 6 | 7 | 8) {
    let r = soa_plan_b(fmt, &info.dims)
        .ok_or_else(|| anyhow::anyhow!("CHERRY_GU_BSOA: {n} is not exactly BSOA-repackable"))?;
    return Ok(Some(r));
}
Ok(soa_plan(fmt, &info.dims))
```

`gate_up_bsoa_on()` stays strict 0/1 and panics on `AUX_EMU=1`.

## 2. Boot asserts — `engine/src/engine.rs` (lines ~2046-2072)

```rust
if !name.ends_with(".ffn_gate_up_exps.weight")
    || !matches!(crate::model::fmt_of(info.ty).ok(), Some(6) | Some(7) | Some(8) | Some(9)) {
    continue;
}
// ...
ensure!(di.is_some() && matches!(crate::model::fmt_of(di.unwrap().ty).ok(), Some(10) | Some(11)),
        "CHERRY_GU_BSOA: {name} has no mmq down fmt (10/11)");
// ...
ensure!(any, "CHERRY_GU_BSOA: model has no fmt 6/7/8/9 gate_up");
```

## 3. SITU wave clamp — two sites (red-team B4)

- `engine/src/tune.rs` line 98: `if situ && matches!(t.fmt, 6 | 7 | 8 | 9) && t.soa.is_some_and(|s| s.c == SOA_BLOCK)`.
- `engine/src/engine.rs` line 3349: same predicate.

## 4. Prefill shader — `engine/shaders/gemm_mmq_gu_q8.comp`

Replace `bsoa_load` and `bsoa_decode_w` (currently fmt-9-only) with format-branched versions. Keep `SM[16]` init (`if (FMT <= FMT_IQ2_S && t < 16) SM[t] = sign_mask4(t);`).

`bsoa_load` (spec §1.3):

```glsl
void bsoa_load(uint k0, out uint qd, out uint aux, out uint dd) {
    uint t = gl_LocalInvocationID.x;
    uint r = t & (TM - 1u), h = t / TM;
    uint kb = k0 >> 5u, ib = kb & 7u, sb = kb >> 3u;
    uint rows = 2u * p.M;
    uint wrow = row_addr(r);
    uint bi = sb * 8u + ib;
    // IQ2: d is block-major; fmt 9 keeps row-major d.
    dd = (FMT >= FMT_IQ2_XXS && FMT <= FMT_IQ2_S)
        ? uint(U16(g_wbase + uint64_t(sb * rows + wrow) * 2ul).v[0])
        : uint(U16(g_wbase + uint64_t(wrow * (p.K >> 8u) + sb) * 2ul).v[0]);
    if (FMT == FMT_IQ2_XXS) {
        qd  = uint(U16(g_wbase + uint64_t(p.soa_a) + uint64_t((bi*2u + h) * rows + wrow) * 2ul).v[0]);
        aux = U32 (g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow) * 4ul).v[0];
    } else if (FMT == FMT_IQ2_XS) {
        qd  = U32 (g_wbase + uint64_t(p.soa_a) + uint64_t((bi*2u + h) * rows + wrow) * 4ul).v[0];
        aux = uint(U8 (g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow)).v[0]);
    } else if (FMT == FMT_IQ2_S) {
        qd  = U32 (g_wbase + uint64_t(p.soa_a) + uint64_t((bi*2u + h) * rows + wrow) * 4ul).v[0];
        aux = uint(U16(g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow) * 2ul).v[0]);
    } else { // fmt 9
        qd  = U32 (g_wbase + uint64_t(p.soa_a) + uint64_t((bi*2u + h) * rows + wrow) * 4ul).v[0];
        aux = U32 (g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow) * 4ul).v[0];
    }
}
```

`bsoa_decode_w` (spec §1.3): fmt9 branch unchanged; IQ2 branches exactly as spec:
- fmt6: `wsc = d * (0.5 + float(aux >> 28u)) * 0.25`; for `l2=0..2`: `gi=(qd>>(8*l2))&255`; `sg=U32(p.tabs).v[T_KSIGNS+((aux>>(7*(2*h+l2)))&127)]`; `wp[2*l2]=apply_sign_mask4_z(U32(p.tabs).v[T_IQ2XXS+2*gi], SM[sg&15])`; `wp[2*l2+1]=... SM[sg>>4]`.
- fmt7: `wsc = d * (0.5 + float((aux>>(4*h))&15)) * 0.25`; for `l2=0..2`: `q=(qd>>(16*l2))&0xFFFF`; `gi=q&511`; `sg=U32(p.tabs).v[T_KSIGNS+(q>>9)]`; decode via `T_IQ2XS`.
- fmt8: `qs=qd&0xFFFF; sgs=qd>>16; qh=aux&255; sc=aux>>8`; `wsc=d*(0.5+float((sc>>(4*h))&15))*0.25`; for `l2=0..2`: `l=2*h+l2`; `gi=((qs>>(8*l2))&255)|((qh<<(8-2*l))&0x300)`; `sg=(sgs>>(8*l2))&255`; decode via `T_IQ2S`.

Then `Wi[b][4*h+k4][r]=wp[k4]`, `Ws[b][HALF_SCALE?h:0][r]=wsc`.

Host dispatch word 7 is already `if gu.soa.is_some_and(|s| s.c == SOA_BLOCK) {0} else {1}` (line 5149) — no change.

## 5. Decode reader — `engine/shaders/mmv6.comp` `group_dot_bsoa`

Current function is fmt-9-only. Add format branches. `rows = (SITU != 0 ? 2 : 1) * p.M`. `d` addressing: IQ2 uses `sb * rows + row` (block-major); fmt9 uses `row * (p.K>>8) + sb` (row-major).

```glsl
float group_dot_bsoa(uint64_t wbase, uint row, uint g) {
    uint ib = g & 7u, sb = g >> 3u, xo = g * 8u;
    uint bi = sb * 8u + ib;
    uint rows = (SITU != 0u ? 2u : 1u) * p.M;
    float d;
    if (FMT >= FMT_IQ2_XXS && FMT <= FMT_IQ2_S) d = h16(wbase + uint64_t(sb * rows + row) * 2ul);
    else d = h16(wbase + uint64_t(row * (p.K >> 8u) + sb) * 2ul);
    if (FMT == FMT_IQ2_XXS) {
        uint gq = u16(wbase + uint64_t(p.soa_a) + uint64_t((bi*2u)*rows+row)*2ul)
                | (u16(wbase + uint64_t(p.soa_a) + uint64_t((bi*2u+1u)*rows+row)*2ul) << 16);
        uint aux = u32(wbase + uint64_t(p.soa_b) + uint64_t(bi*rows+row)*4ul);
        float s = 0.0;
        for (uint l = 0u; l < 4u; ++l) {
            uint gi = (gq >> (8u*l)) & 255u;
            uint sg = U32(p.tabs).v[T_KSIGNS + ((aux >> (7u*l)) & 127u)];
            s += gd(TB(2u*gi), TB(2u*gi+1u), TB(KS_OFF + (sg & 127u)),
                    xv(xo + 2u*l), xv(xo + 2u*l + 1u));
        }
        return d * (0.5 + float(aux >> 28u)) * 0.25 * s;
    } else if (FMT == FMT_IQ2_XS) {
        uint q01 = u32(wbase + uint64_t(p.soa_a) + uint64_t((bi*2u)*rows+row)*4ul);
        uint q23 = u32(wbase + uint64_t(p.soa_a) + uint64_t((bi*2u+1u)*rows+row)*4ul);
        uint sc  = u8 (wbase + uint64_t(p.soa_b) + uint64_t(bi*rows+row));
        float s0 = 0.0, s1 = 0.0;
        for (uint l = 0u; l < 2u; ++l) {
            uint q  = (q01 >> (16u*l)) & 0xFFFFu;
            uint gi = q & 511u;
            uint sg = U32(p.tabs).v[T_KSIGNS + (q >> 9u)];
            float v = gd(TB(2u*gi), TB(2u*gi+1u), TB(KS_OFF + (sg & 127u)),
                         xv(xo + 2u*l), xv(xo + 2u*l + 1u));
            s0 += v;
        }
        for (uint l = 2u; l < 4u; ++l) {
            uint q  = (q23 >> (16u*(l-2u))) & 0xFFFFu;
            uint gi = q & 511u;
            uint sg = U32(p.tabs).v[T_KSIGNS + (q >> 9u)];
            float v = gd(TB(2u*gi), TB(2u*gi+1u), TB(KS_OFF + (sg & 127u)),
                         xv(xo + 2u*l), xv(xo + 2u*l + 1u));
            s1 += v;
        }
        return d * 0.25 * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4u)) * s1);
    } else if (FMT == FMT_IQ2_S) {
        uint a0 = u32(wbase + uint64_t(p.soa_a) + uint64_t((bi*2u)*rows+row)*4ul);
        uint a1 = u32(wbase + uint64_t(p.soa_a) + uint64_t((bi*2u+1u)*rows+row)*4ul);
        uint qs  = (a0 & 0xFFFFu) | ((a1 & 0xFFFFu) << 16);
        uint sg  = (a0 >> 16u) | ((a1 >> 16u) << 16);
        uint hxsc = u16(wbase + uint64_t(p.soa_b) + uint64_t(bi*rows+row)*2ul);
        uint qh = hxsc & 255u, sc = hxsc >> 8u;
        float s0 = 0.0, s1 = 0.0;
        for (uint l = 0u; l < 2u; ++l) {
            uint gi = ((qs >> (8u*l)) & 255u) | ((qh << (8u - 2u*l)) & 0x300u);
            uint sgi = (sg >> (8u*l)) & 255u;
            float v = gd(TB(2u*gi), TB(2u*gi+1u), TB(KS_OFF + (sgi & 127u)),
                         xv(xo + 2u*l), xv(xo + 2u*l + 1u));
            // NOTE: spec uses SM[sgi & 15] etc via gd's table index; keep canonical gd contract.
            s0 += v;
        }
        for (uint l = 2u; l < 4u; ++l) { /* analogous with s1, qs/sg/qh/sc shifted */ }
        return d * 0.25 * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4u)) * s1);
    } else { // fmt 9
        // existing code
        uint q01 = ...; uint q23 = ...; uint aux = ...;
        ... return d * (0.5 + float(aux >> 28)) * 0.5 * s;
    }
}
```

Keep the `group_dot_bsoa` call sites unchanged (`ridx` passed, SITU handling unchanged). Production decode stays on the original tensor; this function is exercised by selftest only (red-team M2).

## 6. Selftest — `engine/src/selftest.rs` `bsoa_check`

Generalize from fmt-9-only to fmt 6/7/8/9:

- Filter GGUF tensors by `fmt ∈ {6,7,8,9}` instead of `f == 9`.
- Pick first available fmt (prefer `blk.9` for fmt9; add `blk.0` for XXS, `blk.4` for XS, `blk.1` for S).
- Per-format: `canon_eb = rb * rows`; `soa_repack(fmt,...)` and `soa_repack_b(fmt,...)`.
- Mutation offset depends on fmt: fmt6 → `h1 = h0 + 2` (2-byte q element); fmt7/8/9 → `h1 = h0 + 4`.
- Use `mmv6_spec_full(fmt, ...)` and `mmv6_spec_soa(spec, kind)` with correct `g_tlo` table loads (fmt6→`T_IQ2XXS`, fmt7→`T_IQ2XS`, fmt8→`T_IQ2S`, fmt9→`T_IQ3XXS`).
- Keep mutation negative control asserting `d1 > 0`, `d2 > 0`, `dm > 0`, finite output, for both SITU 0/1.

Gate invocation: both `--filter soa` (row-major, fmt 6/7/8/9) and `--filter bsoa` (block-major, fmt 6/7/8/9) must report 0 `to_bits` diffs.

## 7. Verification (exact commands)

Build:
```sh
cd bespoke-infer/cores/cherry-inkling2-vulkan
CHERRY_GU_BSOA=1 CHERRY_GU_FUSE_Q8=1 CHERRY_SITU_Q8=1 CHERRY_MMQ=1 \
  cargo build --release --bin cherry-inkling2-vulkan
```

Static compile + validate:
```sh
glslc -O --target-env=vulkan1.3 -Iengine/shaders -o /tmp/gemm_mmq_gu_q8.spv engine/shaders/gemm_mmq_gu_q8.comp
glslc -O --target-env=vulkan1.3 -Iengine/shaders -o /tmp/mmv6.spv engine/shaders/mmv6.comp
spirv-val /tmp/gemm_mmq_gu_q8.spv /tmp/mmv6.spv
```

Shaderstats (cold cache):
```sh
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats,nocache \
CHERRY_GU_BSOA=1 CHERRY_GU_FUSE_Q8=1 CHERRY_SITU_Q8=1 CHERRY_MMQ=1 \
  ./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter bsoa
```
Expected: gu fmt 6/7/8 BSOA ≤ 128 VGPR, 0 spills, scratch 0, LDS 14,336 / 15,360; occupancy 2 WG/CU.

Selftest:
```sh
CHERRY_GU_BSOA=1 CHERRY_GU_FUSE_Q8=1 CHERRY_SITU_Q8=1 CHERRY_MMQ=1 \
  ./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter bsoa
CHERRY_GU_BSOA=1 CHERRY_GU_FUSE_Q8=1 CHERRY_SITU_Q8=1 CHERRY_MMQ=1 \
  ./target/release/cherry-inkling2-vulkan --device 03:00.0 selftest --filter soa
```
Both must report 0 `to_bits` diffs for fmt 6/7/8/9.

Spec-check:
```sh
CHERRY_GU_BSOA=1 CHERRY_GU_FUSE_Q8=1 CHERRY_SITU_Q8=1 CHERRY_MMQ=1 \
  ./target/release/cherry-inkling2-vulkan spec-check /mnt/dura/models/inkling2/inkling2.tokens \
  --widths 0,1,3,7
```
Must report 0 mismatches.

ABBA (4096 tokens = 2 × 2048 chunks), fresh process per arm, `AUX_NO_REPLAY=1`:
```sh
AUX_NO_REPLAY=1 CHERRY_GU_BSOA=0 ... ./target/release/cherry-inkling2-vulkan Forward ... --chunk 2048 --last-only
AUX_NO_REPLAY=1 CHERRY_GU_BSOA=1 ... ./target/release/cherry-inkling2-vulkan Forward ... --chunk 2048 --last-only
```
Expected IQ2 gate_up ≈ −97 ms per 4096-token pass; whole prefill ≈ 2020 → ~1900 ms.

KL / decode: run the existing 4-case prefill + 21-case decode suite; logits top-1 unchanged; decode −0.009 ms/step on `moe_down`.

## 8. Risk checklist

- d-plane addressing flips row-major → block-major for IQ2 in both Rust repack and both shaders; fmt 9 unchanged. Do not unify.
- `group_dot_bsoa` IQ2 branches are separate FP trees; do not reuse fmt-9's combined q addressing.
- Production decode stays on the original tensor; `group_dot_bsoa` is selftest-only until a future adoption.
- No padding: `total == canonical` gate; `expert_bytes` unchanged; VRAM delta 0 B.
- `CANDIDATES_VERSION` stays 27; `-bsoa` tune key segregates choices.