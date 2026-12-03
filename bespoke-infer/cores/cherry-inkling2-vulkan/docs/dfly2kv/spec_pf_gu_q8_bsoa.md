# SPEC — Block-Major BSOA (pf2) for IQ3_XXS gate_up on `cherry-inkling2-vulkan`

**Status:** implementation-ready specification, not yet applied (repo is read-only for this task).
**Base:** `main @ e80ab51` (`cherry-inkling2: attn_pf INT8 v_dot4 QK + packed f16 PV (CHERRY_ATTN_PF_F16=6, 1.85s / 2,214 tok/s, attn_pf 205ms, KL 0.00351, 0/128 spec-check)`).
**Target:** VENE-adjacent CHERRY core `bespoke-infer/cores/cherry-inkling2-vulkan`, IQ3_XXS (`fmt = 9`) `ffn_gate_up_exps` only.
**Source research:** `scratch/research_gu_q8_raw_bypass.md` (same card, same dispatch shape, bit-identical harness).
**Decision:** in-place boot repack to *block-major* SoA (`BSOA`, layout id `2`), one shared buffer for prefill + decode/verify, zero extra VRAM. Prefill reads it directly from global in `gemm_mmq_gu_q8.comp` with the pf2 register-prefetch loop. Decode keeps the existing 8-lanes-per-row mapping and only changes addresses: at `RPW = 8`, one wave covers exactly 8 consecutive rows, so each `[bi][half]` dword is a full 32-byte sector — sector traffic is identical to the shipped row-major SoA. The only decode cost is one extra dword load per 32-weight group (two 4-B qs halves instead of one 8-B qs pair). This is the zero-regression path; do **not** redesign the GEMV mapping.

---

## 0. Executive facts

| fact | value |
|---|---|
| fmt 9 `ffn_gate_up_exps` physical layers | **13**: `blk.{9,10,11,13,14,15,16,17,19,20,21,22,23}` |
| fmt 9 MoE slots per forward step | **29 / 48** |
| prelude slots (0–5) | 0 fmt 9 |
| core passes (6–17, 3 passes) | 8 fmt 9 per pass = **24 slots**: pass 1 `{9,10,11,13,14,15,16,17}`, pass 2 `{27,28,29,31,32,33,34,35}`, pass 3 `{39,40,41,43,44,45,46,47}` |
| coda slots (18–23) | **5**: `{19,20,21,22,23}` |
| if “96 visits” means 48 gate_up + 48 down MoE dispatches per step | 29 of the 96 are fmt 9 gate_up (the only affected visits); all 13 fmt 9 gate_up tensors also have down fmt 11 (`blk.9–19`) or fmt 10 (`blk.20–23`) |
| expert bytes, canonical | `98 × (2304/256) × 2304 = 2,032,128` |
| expert bytes, BSOA | **2,032,128** exactly (byte permutation, no padding) |
| VRAM delta | **0 B** (same arena allocation; `expert_bytes` unchanged, also the split-K stride) |
| fmt 9 weight bytes | 13 × 128 × 2,032,128 = **3,381,460,992 B = 3.149 GiB** |
| prefill result (isolated) | RN=4 shipped RAW=1 4.898 ms → BSOA pf2 **3.990 ms** (−18.5 %) |
| prefill result (isolated, this workstation re-run of the merged production shader) | shipped RAW=1 best **5.0550 ms**; BSOA pf2 best **4.2186 ms**; output hash `cd80cfcfe4a4be00` identical |
| production-shader cold-cache shaderstats (merged source, `/tmp/guprobe/prod_bsoa.spv`) | **VGPR 128, SGPR 108, 0 VGPR/SGPR spills, ScratchSize 0, LDS 16,384 B, code 10,452 B, 1,889 static instructions, 8 subgroups/SIMD, pre-sched VGPR 106** |
| decode delta | expected sector-identical / instruction +1 per group; hard gate below |

No fmt 9 tensor exists in the prelude. Layers 6–17 (core) run three times through the loop; layers 18–23 (coda) run once. `blk.12` is IQ2_S (fmt 8), not fmt 9.

---

## 1. BSOA format

### 1.1 Plane offsets (expert-local, `rows = 2 × ff = 2304`, `sb = K/256 = 9`)

```
d    @ 0                       [row][sb]                     2 B/row/sb      41,472 B
qs   @ soa_a = 41,472          [sb][ib][half][row]  dword    64 B/row/sb  1,327,104 B
aux  @ soa_b = 1,368,576       [sb][ib][row]        dword    32 B/row/sb    663,552 B
total = 2,032,128 B           (canonical expert size, no padding)
```

`soa_c` is repurposed from “reserved 0” to the **layout id**:
- `1` = existing row-major SoA (`d | qs+aux per superblock`, shipped default);
- `2` = BSOA.

The specialization constant `SOA` carries `1` or `2`. `soa_c` in the push constant remains unused by shaders and is still emitted, so no push-layout change.

### 1.2 Canonical → BSOA byte permutation

Canonical record for `(row, sb)` is 98 B at `p = row*882 + sb*98`:

```
p[0..2]        d (f16)
p[2+8*ib + h*4 .. +4]   qs dword for group ib, half h (h = 0 lanes 0..15, h = 1 lanes 16..31)
p[66+4*ib .. +4]        aux dword (4 × 7-bit sign indices | 2-bit scale in bits 28..29)
```

Exact host repack (`model.rs`):

```rust
fn repack_expert_bsoa(src: &[u8], dst: &mut [u8], rows: usize, sb: usize, a: usize, b: usize) {
    for row in 0..rows {
        for s in 0..sb {
            let p = &src[(row * sb + s) * 98..(row * sb + s) * 98 + 98];
            // d plane is unchanged: [row][sb]
            dst[(row * sb + s) * 2..(row * sb + s) * 2 + 2].copy_from_slice(&p[0..2]);
            for ib in 0..8 {
                for h in 0..2 {
                    let di = a + (((s * 8 + ib) * 2 + h) * rows + row) * 4;
                    dst[di..di + 4].copy_from_slice(&p[2 + 8 * ib + h * 4..2 + 8 * ib + h * 4 + 4]);
                }
                let di = b + ((s * 8 + ib) * rows + row) * 4;
                dst[di..di + 4].copy_from_slice(&p[66 + 4 * ib..66 + 4 * ib + 4]);
            }
        }
    }
}
```

Every source byte appears exactly once; `total == canonical` is asserted by `soa_plan_b`. For the production shape `rows*sb*2 = 41,472` is already 32-B aligned, so `a = d` and no padding exists.

### 1.3 Host plan and dispatch choice

`model.rs`:

```rust
pub const SOA_ROW: u32 = 1;
pub const SOA_BLOCK: u32 = 2;

pub fn soa_layout_block(fmt: u32, rows: usize, k: usize) -> Option<(usize, usize, usize)> {
    if fmt != 9 || k == 0 || k % 256 != 0 { return None; }
    let sb = k / 256;
    let d = rows * sb * 2;
    let a = align32(d);
    let qs = rows * sb * 64;
    let b = a + qs;
    Some((a, b, b + rows * sb * 32))
}

pub fn soa_plan_b(fmt: u32, dims: &[usize]) -> Option<(Soa, usize)> {
    if dims.len() != 3 { return None; }
    let (k, rows) = (dims[0], dims[1]);
    let (a, b, total) = soa_layout_block(fmt, rows, k)?;
    let canonical = 98 * (k / 256) * rows;
    (total == canonical).then_some((
        Soa { a: a as u32, b: b as u32, c: SOA_BLOCK }, total))
}
```

Existing `soa_layout` / `soa_plan` keep `fmt 6/7/8` and non-BSOA `fmt 9`; change `soa_plan` to set `c: SOA_ROW` instead of `0`, and `Tensor::soa_flag()` to `self.soa.map_or(0, |s| s.c)`. This is the only ABI-visible change: row-major SoA stays `SOA = 1`; BSOA is `SOA = 2`.

Upload path (`Model::upload_card`):

- replace the `soa_of` closure with a fallible `layout_of(name) -> Result<Option<(Soa, usize)>>`:
  - `fmt == 9 && gate_up_bsoa_on()` → `soa_plan_b` else `soa_plan`;
  - if BSOA is armed for a fmt 9 tensor and `soa_plan_b` returns `None`, **fail boot** (`anyhow::bail!("CHERRY_GU_BSOA: {name} is not exactly BSOA-repackable")`) instead of silently uploading canonical bytes;
  - if `CHERRY_GU_BSOA=1`, it overrides `CHERRY_GATE_UP_SOA` for fmt 9 only; fmt 6/7/8 continue to follow `CHERRY_GATE_UP_SOA`.
- use `soa_repack_b` for BSOA; `row_bytes` stays canonical `882`, `expert_bytes` becomes/remains `2,032,128`.
- per-expert upload remains one 2.04 MiB host scratch at a time; no extra GPU allocation.

`gate_up_bsoa_on()` in `model.rs`:

```rust
/// CHERRY_GU_BSOA: strict 0/1, default 0. In-place BSOA repack of fmt 9 ffn_gate_up_exps.
pub fn gate_up_bsoa_on() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        if std::env::var("AUX_EMU").is_ok_and(|v| v == "1") {
            panic!("CHERRY_GU_BSOA=1 has no canonical-byte emulation path (AUX_EMU=1)");
        }
        match std::env::var("CHERRY_GU_BSOA") {
            Ok(v) => match v.trim() {
                "0" => false,
                "1" => true,
                _ => panic!("CHERRY_GU_BSOA must be 0 or 1 (got {v})"),
            },
            Err(_) => false,
        }
    });
    *ON
}
```

### 1.4 Boot-time fail-closed preconditions

Because the layout is in-place, every path that can read a fmt 9 gate_up must be BSOA-aware or unreachable. In `Engine::new`, after `set_mmq_support` and before/around `upload_card`:

```rust
if crate::model::gate_up_bsoa_on() {
    ensure!(mmq_active(), "CHERRY_GU_BSOA requires CHERRY_MMQ=1 + shaderIntegerDotProduct");
    ensure!(mmq_xq(), "CHERRY_GU_BSOA requires XQ=1 (unset CHERRY_MMQ_NO_XQ)");
    ensure!(gu_fuse_q8_on(), "CHERRY_GU_BSOA requires CHERRY_GU_FUSE_Q8=1");
    ensure!(situ_q8_on(), "CHERRY_GU_BSOA requires CHERRY_SITU_Q8=1");
    ensure!(!moe_dedup_gu(), "CHERRY_GU_BSOA requires CHERRY_MOE_DEDUP_GU unset/0");
    ensure!(!moe_tn128(), "CHERRY_GU_BSOA requires CHERRY_MOE_TN128 unset/0");
    ensure!(!mmq_a256(), "CHERRY_GU_BSOA requires CHERRY_A256 unset/0");
    let (gtn, gtx, _) = moe_gu();
    ensure!(gtn == 64 && gtx == 16, "CHERRY_GU_BSOA requires AUX_GU/CHERRY defaults (64,16,32)");
    ensure!(hp.ff % 64 == 0, "CHERRY_GU_BSOA requires ff % 64 == 0");
    ensure!(any fmt 9 gate_up exists, "CHERRY_GU_BSOA: model has no fmt 9 gate_up");
    ensure!(every fmt 9 gate_up has a mmq down fmt (10 or 11), "...");
}
```

These conditions keep the fused prefill dispatch (`gemm_mmq_gu_q8`, TN=64) the only prefill reader, and the decode path the BSOA-aware `mmv6`. If a future config can bypass the fused dispatch, the runtime guard in `gemm_moe` (below) fails instead of reading wrong bytes.

---

## 2. Prefill: exact `gemm_mmq_gu_q8.comp` BSOA pf2 diff

### 2.1 Dispatch spec

In `engine.rs` (`record_into`, prefill fused branch):

```rust
let bsoa = gu.soa.is_some_and(|s| s.c == crate::model::SOA_BLOCK);
let raw = if bsoa { 0 } else { 1 };       // BSOA is a RAW=0 path by construction
let spec = [gu.fmt, 1, 16, 4, 32, 1, wskip(), raw, 0, 1, gu.soa_flag()];
let p = k.mmq_pipe("gemm_mmq_gu_q8", &spec)?;
```

Production BSOA word vector: `[9, 1, 16, 4, 32, 1, 1, 0, 0, 1, 2]`.
`gemm_moe` gets a hard guard:

```rust
ensure!(!t.soa.is_some_and(|s| s.c == SOA_BLOCK),
    "BSOA gate_up must dispatch gemm_mmq_gu_q8 (set CHERRY_GU_FUSE_Q8=1)");
```

The `raw = soa.is_some() || ...` rule must therefore be split: `raw` stays 1 for row-major SoA (`c == 1`), but BSOA (`c == 2`) must get 0; the only caller of `gemm_moe` with a BSOA tensor is already forbidden.

### 2.2 Shader functions (append after `stage()`)

```glsl
// BSOA split staging (SOA = 2, RAW = 0): the three coalesced weight words are loaded into registers
// BEFORE the dots and decoded into Wi/Ws AFTER them, so the global latency overlaps the dot phase.
void bsoa_load(uint k0, out uint qd, out uint aux, out uint dd) {
    uint t = gl_LocalInvocationID.x;
    uint r = t & (TM - 1u), h = t / TM;
    uint kb = k0 >> 5u, ib = kb & 7u, sb = kb >> 3u;
    uint rows = 2u * p.M;
    uint wrow = row_addr(r);
    uint bi = sb * 8u + ib;
    qd  = U32(g_wbase + uint64_t(p.soa_a) + uint64_t((bi * 2u + h) * rows + wrow) * 4ul).v[0];
    aux = U32(g_wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + wrow) * 4ul).v[0];
    dd  = uint(U16(g_wbase + uint64_t(wrow * (p.K >> 8u) + sb) * 2ul).v[0]);
}

void bsoa_decode_w(uint b, uint qd, uint aux, uint dd) {
    uint t = gl_LocalInvocationID.x;
    uint r = t & (TM - 1u), h = t / TM;
    float d = unpackHalf2x16(dd).x;
    float wsc = d * (0.5 + float(aux >> 28u)) * 0.5;
    uint si0 = (aux >> (7u * 2u * h)) & 127u;
    uint si1 = (aux >> (7u * (2u * h + 1u))) & 127u;
    int wp[4];
    wp[0] = apply_sign_mask4(WT[qd & 255u], SM[2u * si0]);
    wp[1] = apply_sign_mask4(WT[(qd >> 8u) & 255u], SM[2u * si0 + 1u]);
    wp[2] = apply_sign_mask4(WT[(qd >> 16u) & 255u], SM[2u * si1]);
    wp[3] = apply_sign_mask4(WT[qd >> 24u], SM[2u * si1 + 1u]);
    [[unroll]] for (uint k4 = 0u; k4 < 4u; ++k4) Wi[b][4u * h + k4][r] = wp[k4];
    Ws[b][0u][r] = wsc;
}

void xpre_load(uint k0, uint pass, out uint w0, out uint w1, out float dv) {
    uint t = gl_LocalInvocationID.x;
    uint part = t & 3u;
    uint64_t xb = g_xa[pass] + uint64_t(k0 >> 5u) * 40ul;
    w0 = U32(xb + uint64_t(2u * part) * 4ul).v[0];
    w1 = U32(xb + uint64_t(2u * part + 1u) * 4ul).v[0];
    dv = g_xok[pass] ? F32(xb + 32ul).v[0] : 0.0;
}

void xpre_commit(uint b, uint pass, uint w0, uint w1, float dv) {
    uint t = gl_LocalInvocationID.x;
    uint tok = pass * 64u + (t >> 2u);
    uint part = t & 3u;
    Xi[b][2u * part][tok] = int(w0);
    Xi[b][2u * part + 1u][tok] = int(w1);
    if (part == 0u) Xs[b][tok] = dv;
}
```

`U16`/`U32`/`F32` are the existing `dq.glsl` accessors. `row_addr(r)` is the existing gate/up mapping (rows 0..63 gate, 64..127 up). `p.M = ff = 1152`, `rows = 2304`.

### 2.3 Steady-state loop (one barrier per step)

Insert as the `else if (SOA == 2u)` arm of the existing `if (RAW != 0u) ... else ...` in `main`:

```glsl
} else if (SOA == 2u) {
    // BSOA, 1 barrier/step, weight AND activation words prefetched a step ahead into registers.
    barrier();       // publish WT
    uint qd, aux, dd;
    uint xw0[TN / 64u], xw1[TN / 64u];
    float xd[TN / 64u];
    uint q0, a0, d0;
    bsoa_load(kb, q0, a0, d0);
    bsoa_decode_w(0u, q0, a0, d0);
    [[unroll]] for (uint pass = 0u; pass < TN / 64u; ++pass) {
        uint w0, w1; float dv;
        xpre_load(kb, pass, w0, w1, dv);
        xpre_commit(0u, pass, w0, w1, dv);
    }
    if (kb + TK < end) {
        bsoa_load(kb + TK, qd, aux, dd);
        [[unroll]] for (uint pass = 0u; pass < TN / 64u; ++pass)
            xpre_load(kb + TK, pass, xw0[pass], xw1[pass], xd[pass]);
    }
    barrier();
    for (uint k0 = kb; k0 < end; k0 += TK) {
        uint b = uint(((k0 - kb) / TK) & 1u), nb = b ^ 1u;
        if (k0 + TK < end) {
            bsoa_decode_w(nb, qd, aux, dd);
            [[unroll]] for (uint pass = 0u; pass < TN / 64u; ++pass)
                xpre_commit(nb, pass, xw0[pass], xw1[pass], xd[pass]);
        }
        if (k0 + 2u * TK < end) {
            bsoa_load(k0 + 2u * TK, qd, aux, dd);
            [[unroll]] for (uint pass = 0u; pass < TN / 64u; ++pass)
                xpre_load(k0 + 2u * TK, pass, xw0[pass], xw1[pass], xd[pass]);
        }
        if (KO != 2u && (WSKIP == 0u || wave_tok0 < g_n_tok)) dots(b);
        barrier();   // publish nb / retire b
    }
} else {
    /* existing canonical / row-major-SoA path unchanged */
}
```

`BUF` stays 2 because `RAW == 0`. `RW`/`RMIS` are unreferenced and eliminated by ACO for this specialization; LDS is `Wi 8192 + Ws 1024 + Xi 4096 + Xs 512 + WT 1536 + SM 1024 = 16,384 B` exactly. Do **not** add an `SOA == 3` row-major dword prototype arm to production.

### 2.4 Verified static result

Merged production source (`/tmp/guprobe/prod_bsoa.comp`, this workstation, `glslc -O --target-env=vulkan1.3`, `spirv-val` green):

```
VGPR 128  SGPR 108  Spilled VGPR 0  Spilled SGPR 0  Scratch 0
LDS 16384  Code 10452  Instructions 1889  Pre-Sched VGPR 106  Subgroups/SIMD 8
```

`64 KiB / 16,384 B = 4 workgroups/CU`. The same harness reports `YHASH=cd80cfcfe4a4be00` for both shipped RAW=1 and BSOA pf2 at 2048 tokens, RN=4, cap 64 (28,? nonzero y words, identical `y0/y1`), so the merged shader is bit-identical to ships.

---

## 3. Decode / spec==2 verify: every reader, and the exact BSOA reader

### 3.1 Inventory of shaders that can read fmt 9 `ffn_gate_up_exps`

| shader | path | BSOA handling |
|---|---|---|
| `mmv6.comp` | decode n=1 (`mmv_moe_situ`, `mmv_moe`) and verify n=2..8 / spec==2 (`mmv_moe_situ`; grouped off for spec==2) | **add BSOA reader** (below) |
| `mmv6_moe_dedup.comp` + body | opt-in `CHERRY_MOE_DEDUP_GU=1` only | **forbidden** with BSOA: boot assert + runtime guard; default is off |
| `mmv6_moe_dedup.comp` (down) | fmt 11/10 down, never gate_up | unaffected (no `soa`) |
| `mmv7.comp` | grouped decode / down | gate_up is never routed here when `t.soa.is_some()` (`g_gu = grouped && !soa_gu`), and `mmv7_fmt` excludes 9; no change |
| `mmv.comp`, `mmv3.comp`, `mmv4.comp` | decode fallbacks | banned for every SoA tensor by `tune`/`mmv_moe` asserts; BSOA is `soa.is_some()`, so unreachable |
| `gemm_mmq_gu_q8.comp` | prefill fused gate_up | **BSOA pf2 path** (§2) |
| `gemm_mmq.comp` | prefill gate_up if fusion off | unreachable: boot asserts `CHERRY_GU_FUSE_Q8=1`, TN=64, no A256/TN128; runtime `gemm_moe` guard |
| `gemm_mmq_v5.comp` | A256 / TN128 gate_up | unreachable: boot asserts `!CHERRY_A256`, `!CHERRY_MOE_TN128` |
| `gemm2.comp` | prefill if `CHERRY_MMQ=0` | unreachable: boot asserts `mmq_active()` |
| `gemm2_gf.comp` | dense control only | never gate_up |

`spec == 2` verify specifically: `grouped = false`, `dedup` may be true for n=2..8 but `moe_dedup_gu()` is false; gate_up therefore goes through `mmv_moe_situ` → `mmv6` with SITU=1. With BSOA this `mmv6` pipeline gets `SOA=2` and reads the same in-place buffer. Down dedup (fmt 11/10) is untouched.

### 3.2 Why the existing mapping is already sector-perfect for BSOA

`mmv6` maps `RPW = 8` rows per wave, 8 lanes per row (`LPR = 8`). A 64-lane wave covers 8 rows when SITU=0, and 4 gate + 4 matching up rows when SITU=1 (`RPP = 4` pairs). For BSOA:

- `qs` half0: lane `(row, ib)` reads `a + ((bi*2+0)*rows + row)*4`. For a fixed `bi`, the 8 lanes of a row read different `bi` (stride `2*rows*4 = 18,432 B`), but the same `(bi, half)` across consecutive rows is consecutive dwords. One 32-B sector holds 8 rows.
- SITU=0: one wave covers 8 consecutive rows → each `(bi, half)` field load is exactly **one full 32-B sector** per `bi`. One instruction touches 8 sectors (8 `ib` values), 100 % useful.
- SITU=1: one wave covers 4 gate + 4 up rows; each half-sector is 16 B, and the next wave (`WAVES >= 2`) covers rows 4..7 / M+4..M+7, completing the same sectors. At `WAVES = 1` every sector would be half-used, so **BSOA forces `WAVES >= 2` for the SITU=1 pipeline**. The existing SITU tune normally lands on WAVES 8; the host clamp makes the invariant explicit for every choice.
- `qs` half1 and `aux`: same shape, same sector counts.
- `d`: row-major `[row][sb]`; identical to the shipped SoA read.

The shipped row-major SoA `qs` load reads one 8-B `U64v` per lane: 8 lanes of a row read 64 B contiguous = 2 sectors; 8 rows = 16 sectors. BSOA uses two instructions, each 8 sectors = 16 sectors total. **Sector traffic is identical**; only the instruction count changes (one extra 4-B load per group). Decode is DRAM-bound (gate_up is 22.6 % of decode bytes, measured 94–99 % of the DRAM ceiling), so this is expected neutral. This is why the 8-lane mapping is retained and the lane-per-row “coalesced” redesign is rejected: it would shrink the n=1 grid 8× (288 → 36 wave-classes) and is not needed for traffic.

### 3.3 Exact `mmv6.comp` change

Add near the other format helpers:

```glsl
// BSOA (SOA = 2, fmt 9): the qs halves for one (sb, ib) are separate row-contiguous dwords.
// One wave covers 8 rows and 8 lanes per row, so each field load is 8 full 32-B sectors.
float group_dot_bsoa(uint64_t wbase, uint row, uint g) {
    uint ib = g & 7u, sb = g >> 3u, xo = g * 8u;
    uint bi = sb * 8u + ib;
    uint rows = (SITU != 0u ? 2u : 1u) * p.M;   // 2*ff for the paired gate/up wave, M otherwise
    float d = h16(wbase + uint64_t(row * (p.K >> 8u) + sb) * 2u);
    uint q01 = U32(wbase + uint64_t(p.soa_a) +
                   uint64_t((bi * 2u + 0u) * rows + row) * 4ul).v[0];
    uint q23 = U32(wbase + uint64_t(p.soa_a) +
                   uint64_t((bi * 2u + 1u) * rows + row) * 4ul).v[0];
    uint aux = U32(wbase + uint64_t(p.soa_b) + uint64_t(bi * rows + row) * 4ul).v[0];
    float s = 0.0;
    for (uint l = 0u; l < 4u; ++l) {
        uint q = ((l < 2u ? q01 : q23) >> (16u * (l & 1u))) & 0xFFFFu;
        s += gd(TB(q & 255u), TB(q >> 8u), TB(KS_OFF + ((aux >> (7u * l)) & 127u)),
                xv(xo + 2u * l), xv(xo + 2u * l + 1u));
    }
    return d * (0.5 + float(aux >> 28)) * 0.5 * s;
}
```

In `main`, under `if (SOA != 0u)`, branch before the row-major plane setup:

```glsl
if (SOA == 2u) {
    if (UNR != 0u) {
        for (uint g = ib; g < G; g += LPR) acc += group_dot_bsoa(wbase, ridx, g);
    } else {
        [[dont_unroll]] for (uint g = ib; g < G; g += LPR) acc += group_dot_bsoa(wbase, ridx, g);
    }
} else {
    uint sbn = G >> 3u;
    uint64_t wd = wbase + uint64_t(ridx) * uint64_t(sbn) * 2u;
    uint64_t wa = wbase + uint64_t(p.soa_a) + uint64_t(ridx) * uint64_t(sbn) * (FMT == 9u ? 96u : 64u);
    uint64_t wb = wbase + uint64_t(p.soa_b) + uint64_t(ridx) * uint64_t(sbn) * (FMT == 8u ? 16u : 8u);
    /* existing group_dot_soa loop, unchanged */
}
```

`RPW`/`RPIO` stays **8**; `mmv6_rpw(fmt, k)` is not changed, so grid, waves, occupancy and all reduction orders are unchanged. `group_dot_bsoa` repeats the exact FP expression tree of `group_dot_soa` (`s += gd` l=0..3, then `d * (0.5 + …) * 0.5 * s`), so every output bit is preserved.

`tune.rs`:

```rust
pub fn mmv6_spec_soa(mut spec: Vec<u32>, soa_kind: u32) -> Vec<u32> {
    debug_assert_eq!(spec.len(), MMV6_SOA_IDX);
    spec.push(soa_kind);
    spec
}
```

and `mmv6_choice_s` passes `t.soa.map_or(0, |s| s.c)`. In addition, clamp the BSOA SITU choice:

```rust
let mut wv = c % 100;
if t.soa.is_some_and(|s| s.c == SOA_BLOCK) && situ && t.fmt == 9 {
    wv = wv.max(2);   // sector fill: one SITU wave covers only 4 rows per half
}
```

`key_t` appends `-bsoa` when `t.soa.c == SOA_BLOCK`; bump `CANDIDATES_VERSION` 27 → 28 so a cached `-soa` choice cannot be reused with the new pipeline tag. The clamp changes the recorded grid for WAVES=1 choices, so the key bump is mandatory.

### 3.4 Dedup guard

`mmv6_dedup_gate_up` (body included per PAIR_N) would need a per-pair BSOA reader; it is opt-in and measured only at parity, so it is **not** extended:

```rust
ensure!(!t.soa.is_some_and(|s| s.c == SOA_BLOCK),
    "mmv6_dedup_gate_up: BSOA is unsupported (unset CHERRY_MOE_DEDUP_GU)");
```

The boot assertion is the primary gate; this guard is the fail-closed second line.

---

## 4. Engine / replay / env wiring

### 4.1 Env and ledger

| item | value |
|---|---|
| env | `CHERRY_GU_BSOA` strict `0`/`1`, **default 0** until GPU-gated and owner-approved |
| replay bit | `const ARM_GU_BSOA: u32 = 1 << 27;` (verified free on `e80ab51`; comments in `engine.rs` already say bit 27 stays free) |
| arm condition | `if gate_up_bsoa_on() { a |= ARM_GU_BSOA; }` in `arms_for`, for **all** K (decode, verify, prefill), because the decode `mmv6` pipeline changes `SOA=2` and the prefill dispatch changes `RAW=0`; a CB recorded under either layout must never replay under the other |
| replay cache | no key format change; bit 27 already rides the recorded key |
| tune | `-bsoa` key tag + `CANDIDATES_VERSION = 28` |
| README/LOG | add `CHERRY_GU_BSOA` to the env table; write an L-xxx entry with the prefill stats below and the decode gate status |

### 4.2 `gemm_moe`

- `let soa = t.soa; let bsoa = soa.is_some_and(|s| s.c == SOA_BLOCK);`
- `raw = if bsoa { 0 } else { soa.is_some() || ... }`
- guard as in §2.1.
- `mmq_raw` for non-BSOA paths is unchanged.
- Do not change the A256/TN128 predicates in this patch; BSOA forbids both at boot.

### 4.3 `mmv_moe` / `mmv_moe_situ`

Both already pass `t.soa` into the push and select `mmv6` only. No host grid change. They must pass `t.soa_flag()` (now 1 or 2) through `tune::mmv6_*`; no other change.

### 4.4 `spec == 2`

No new code path. Boot asserts keep the dedup gate_up off; `mmv_moe_situ` remains the gate_up dispatcher and now runs the BSOA `mmv6` branch. The zero-mismatch spec-check gate in §6 is the proof.

---

## 5. Non-vacuous selftest

Add `bsoa_check(model, g, arena, tabs)` and wire it into `selftest::run` both for `--filter bsoa` and unconditionally in the full sweep.

### 5.1 Fixture

- pick the first fmt 9 `ffn_gate_up_exps` (e.g. `blk.9.ffn_gate_up_exps.weight`), `NEXP = 4`, `k = 2304`, `rows = 2304`, `canon_eb = 2,032,128`.
- upload three buffers:
  1. canonical GGUF bytes (`wc`, `soa=None`);
  2. row-major SoA via existing `soa_repack` (`ws`, `SOA=1`);
  3. BSOA via `soa_repack_b` (`wb`, `SOA=2`).
- assert `eb_soa == canon_eb` for both repacks.
- assert the BSOA repack is a permutation: every canonical byte occurs once (sort a 98-byte record’s byte multiset / count nonzero offsets).
- deterministic XQ stream and ids/scale as in `soa_check`.

### 5.2 Decode parity

For both `SITU=0` and `SITU=1`, `TLDS=0/1`, `WAVES=1/2/4/8` (bounded by `max_wg`), run:

- canonical bytes with `soa=None` (`mmv6` canonical branch), and
- BSOA bytes with `soa=Some(Soa{ kind=2, .. })` (`SOA=2`).

Compare every output f32 bit-for-bit. Require 0 differing bits and a nonzero finite count (`TOP_K * m / 2` without SITU, `/4` with SITU). Also run row-major SoA vs canonical as the existing `soa_check` does, so all three layouts agree.

**Negative controls (non-vacuity):**
- canonical bytes fed to the `SOA=2` reader must produce **at least one** different output bit;
- BSOA bytes fed to the `SOA=0` canonical reader must produce at least one different bit;
- if either control is accidentally identical, fail the test with an explicit message. (This mirrors the prototype’s layout-sensitivity control, where a wrong layout changed the hash.)

### 5.3 Prefill parity

Build one item list with three experts and counts `{96, 64, 32}` (span > 64 and both full/partial item sizes), plus a second list with `{128, 100}` to cross the 64-token item boundary; `gu_tiles = ff/64 = 18`; `NPAIR = sum(counts)`. XQ is the same `x_quant` block stream.

Dispatch the **same** `gemm_mmq_gu_q8` pipeline twice:

| arm | weights | spec |
|---|---|---|
| reference | canonical GGUF bytes | `[9,1,16,4,32,1,1,1,0,1,0]` (shipped RAW=1) |
| candidate | BSOA bytes | `[9,1,16,4,32,1,1,0,0,1,2]` |

Compare the full `b.act` Q8_1 byte stream (`NPAIR * (ff/32) * 40`) exactly; require 0 byte diffs and a nonzero byte count. Anchor the reference against `gemm_mmq` v4+LUT + `situ_q8` (the existing `gu_fuse_q8` chain) so the test cannot pass by both arms being wrong.

For extra coverage, repeat the prefill arm with the `mmv6` BSOA decode over the same buffer (already §5.2) so one repacked buffer is proven readable by both consumers.

### 5.4 Expected log lines

```
bsoa  fmt  9 blk.9.ffn_gate_up_exps.weight mmv6 situ0 w8 t0: 0 bit-different, <nz> finite nonzero ok
bsoa  fmt  9 blk.9.ffn_gate_up_exps.weight mmv6 situ1 w8 t1: 0 bit-different, <nz> finite nonzero ok
bsoa  prefill RAW1 vs BSOA pf2 items=2+2 counts 96/64/32/128/100: 0 byte diffs ok
bsoa  negative controls: canonical->BSOA differs, BSOA->canonical differs ok
bsoa: PASS
```

---

## 6. Verification gates and exact commands

All commands assume:

```bash
cd /home/vene/Projects/Bespoke
BIN=$PWD/target/release/cherry-inkling2-vulkan
MODEL=/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf
REF=/mnt/dura/models/inkling2/ref
QSA=/mnt/dura/models/inkling2/qsa-indexer/inkling2-qsa-indexer-v3t.bin
DRAFT=/mnt/dura/models/inkling2/dspark-Inkling-2-Mini-Q8_0.gguf
BASE="CHERRY_MMQ=1 CHERRY_GU_FUSE_Q8=1 CHERRY_SITU_Q8=1"
```

### 6.1 Build, compile, validate

```bash
cargo build --release --bin cherry-inkling2-vulkan
cd bespoke-infer/cores/cherry-inkling2-vulkan
mkdir -p /tmp/bsoa_spv
for f in engine/shaders/*.comp; do
  b=$(basename "$f" .comp)
  glslc -O --target-env=vulkan1.3 -Iengine/shaders -o "/tmp/bsoa_spv/$b.spv" "$f" || exit 1
  spirv-val --target-env vulkan1.3 --scalar-block-layout "/tmp/bsoa_spv/$b.spv" || exit 1
done
# production BSOA spec vector, static validation
spirv-opt --set-spec-const-default-value="0:9 1:1 2:16 3:4 4:32 5:1 6:1 7:0 8:0 9:1 10:2" \
  /tmp/bsoa_spv/gemm_mmq_gu_q8.spv -o /tmp/bsoa_spv/gemm_mmq_gu_q8.bsoa.spv
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/bsoa_spv/gemm_mmq_gu_q8.bsoa.spv
cargo test --release -p bespoke-cherry-inkling2
```

Host unit tests to add in `engine/src/model.rs` / `gpu.rs`:
- `soa_plan_b(9, [2304,2304,128]) == (a=41472,b=1368576,c=2,total=2032128)`;
- repack permutation preserves the canonical byte multiset for one expert;
- `soa_plan_b` rejects `rows`/`k` shapes whose aligned total ≠ canonical;
- `Push::soa` still writes the same three words in the same order for kind 1 and 2;
- `CHERRY_GU_BSOA` default is 0 and `2` panics.

### 6.2 Cold-cache shaderstats (RN=4, TN=64)

```bash
cd /tmp/guprobe
DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  ./vkbench4 --spv prod_bsoa.spv --reps 1 --grid 18,0,1 --cap 64 --ntok 2048 \
    --layout 2 --raw 0 --soa 2 --rn 4 --zerow
```

Already reproduced for the merged production shader:

```
VGPRs 128   Spilled VGPRs 0   Spilled SGPRs 0   Scratch size 0
LDS size 16384   Code size 10452   Instructions 1889   Pre-Sched VGPRs 106
Subgroups per SIMD 8
```

Acceptance: **VGPR ≤ 128, Spilled VGPR/SGPR = 0, ScratchSize = 0, LDS = 16,384 B** (4 WGs/CU). If any later edit pushes VGPR > 128 or LDS > 16,384, reject the edit; do not “fix” it by reducing WGs.

In-engine stats (all specializations actually dispatched):

```bash
DISPLAY="" WAYLAND_DISPLAY="" MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter bsoa 2>&1 | tee /tmp/bsoa_stats.log
# must show gemm_mmq_gu_q8 (spec 9,1,16,4,32,1,1,0,0,1,2) and mmv6 (SOA=2, RPW=8)
# with VGPR <= 128, Spilled *=0, Scratch=0; gu_q8 LDS 16384
```

### 6.3 On-card selftest

```bash
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter bsoa
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter soa
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter gu_fuse_q8
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest --filter mmv6
DISPLAY="" WAYLAND_DISPLAY="" $BASE CHERRY_GU_BSOA=1 $BIN --model $MODEL selftest
```

Acceptance: all filters 0 FAIL; `bsoa` reports 0 bit-different, 0 byte diffs, both negative controls differ, and `bsoa: PASS`.

### 6.4 Prefill bit-identity and KL

Paired fresh-process ABBA, `AUX_NO_REPLAY=1` in every arm:

```bash
for run in 1 2 3 4; do
  for arm in 0 1 1 0; do
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL forward --chunk 1024 --last-only \
        $REF/short.tokens /tmp/bsoa_${arm}_${run}.f32
  done
done

# candidate vs baseline: must be byte-identical
cmp /tmp/bsoa_0_1.f32 /tmp/bsoa_1_1.f32

# both against the golden reference (quality band unchanged)
python3 bespoke-infer/cores/cherry-inkling2-vulkan/engine/tools/cmp_logits.py \
  $REF/short.ref.f32 /tmp/bsoa_0_1.f32 200058 $REF/short.tokens
python3 bespoke-infer/cores/cherry-inkling2-vulkan/engine/tools/cmp_logits.py \
  $REF/short.ref.f32 /tmp/bsoa_1_1.f32 200058 $REF/short.tokens
```

Acceptance: `cmp` silent; both KL lines equal to the pre-existing BSOA=0 golden band (shipped `KL ≈ 2.91e-4`, top-1 = 100 %, 0 non-finite); paired ABBA `gemm_gate_up` improves by the expected ~120 ms/4096 tok (RN=4 path), whole prefill wall improves, no other tag regresses > 1 ms.

Deep prefill (32k) uses the same `forward --chunk 1024 --last-only` with `deep.tokens`; the reference is `deep.ref.f32`.

### 6.5 Decode / verify zero-regression gate

```bash
for run in 1 2 3 4; do
  for arm in 0 1 1 0; do
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL bench-depth --depths 0 --seqs 1 --steps 20
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL bench-depth --depths 0 --seqs 4 --steps 12
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL bench-depth --depths 0 --seqs 8 --steps 12
  done
done
```

Plus host-pool decode (the realistic 14.2 ms/step shape):

```bash
for arm in 0 1; do
  for rows in 1 4 8; do
    DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 AUX_PROF=1 $BASE CHERRY_GU_BSOA=$arm \
      $BIN --model $MODEL --qsa $QSA bench-ram 0 --steps 24 --warm 4 --rows $rows \
        --out /tmp/bsoa_ram_${arm}_${rows}.f32
    cmp /tmp/bsoa_ram_0_${rows}.f32 /tmp/bsoa_ram_1_${rows}.f32
  done
done
```

Acceptance:
- `cmp` silent for all rows (bit-identical logits);
- no decode tag grows: `moe_gate_up_situ` / `moe_gate_up` ms/step **≤ baseline** within the paired run’s 0.05 ms noise, and whole `ms/step` **≤ baseline + 0.02 ms** (0.14 % of 14.2 ms); if the BSOA arm is consistently slower at n=1, **do not ship** (there is no zero-VRAM dual-layout fallback; keeping RAW=1 is the correct rollback);
- report the exact delta for n=1, n=4, n=8, and at least one deep depth (32768).

The expected mechanism: identical sector traffic, one extra qs dword load per 32-weight group; if this shows any real regression, the next lever is loading the two halves through one 8-B `U64v` only after changing the BSOA layout to interleave halves (which would cost prefill coalescing) — do not attempt it in the first landing.

### 6.6 Spec-check

```bash
for arm in 0 1; do
  DISPLAY="" WAYLAND_DISPLAY="" AUX_NO_REPLAY=1 $BASE CHERRY_GU_BSOA=$arm \
    $BIN --model $MODEL spec-check $REF/short.tokens --prompt 300 --steps 128 \
      --widths 0,1,3,7 --draft $DRAFT
done
```

Acceptance: both arms print `spec-check PASS`; **0/128 mismatching positions** per width; BSOA arm’s `max |dlogit|` no worse than baseline.

### 6.7 Full gates summary

| gate | pass condition |
|---|---|
| `glslc -O` + `spirv-val` all `.comp` | green |
| `spirv-opt` BSOA spec + val | green |
| `cargo build --release` / `cargo test --release -p bespoke-cherry-inkling2` | 0 warnings / all tests |
| cold shaderstats gu_q8 BSOA | VGPR 128, 0 spills, Scratch 0, LDS 16,384 |
| shaderstats mmv6 BSOA | VGPR unchanged/≤128, 0 spills, LDS unchanged |
| `selftest --filter bsoa` | 0 FAIL, both negative controls differ |
| `selftest` full | 0 FAIL |
| prefill `cmp` / KL | byte-identical to RAW=1; KL in golden band |
| decode `bench-depth`/`bench-ram` | bit-identical logits; no tag / step regression (≤0.02 ms) |
| `spec-check --widths 0,1,3,7` | 0/128 mismatches both arms |
| ABBA | prefill win reproduces; decode neutral |

---

## 7. Risks / rejected alternatives

1. **Dual layout** (+248 MiB decode copy): rejected by the zero-VRAM requirement and by the layout conflict; also cold-DRAM decode would still stream the same bytes twice.
2. **Lane-per-row decode redesign** (32 rows/wave): sector-perfect but 8× fewer waves for n=1 and changes n=1 grid from 288 to 36 wave-classes; rejected because the existing 8-lane mapping is already sector-perfect at `RPW=8`.
3. **BSOA in `gemm_mmq`/`gemm_mmq_v5`/`gemm2`**: rejected; the fused `gemm_mmq_gu_q8` path is the only prefill reader, enforced by boot asserts + runtime guard.
4. **BSOA in `mmv6_moe_dedup` gate_up**: rejected; opt-in at parity, per-pair reader would inflate registers/instruction count.
5. **`SOA=3` row-major dword prototype**: research-only isolation arm; must not land.
6. **Boot cost**: BSOA repack is a byte permutation over 3.38 GiB of fmt 9 experts; it reuses the existing one-expert 2 MiB host scratch and adds no VRAM. Measure `loaded in` vs BSOA=0; if it grows > 1 s, record it in the ledger but it does not block (one-time boot).
7. **Rollback**: `CHERRY_GU_BSOA=0` is the only switch; with the default 0 the boot path is byte-for-byte the current row-major SoA. Do not flip the default until §6.5 passes.

---

## 8. Implementation order (files)

1. `engine/src/model.rs` — `Soa.c` kind, `soa_layout_block`, `soa_plan_b`, `soa_repack_b`, `gate_up_bsoa_on`, upload selection + boot error, `soa_flag`; unit tests.
2. `engine/src/gpu.rs` — `mmv6_spec_soa(u32)`, push-layout test update; no push fields.
3. `engine/src/tune.rs` — layout kind, `-bsoa` key, `CANDIDATES_VERSION = 28`.
4. `engine/src/engine.rs` — `ARM_GU_BSOA` bit 27, `arms_for`, boot asserts, `gemm_moe` guard, fused dispatch `raw/SOA`, dedup guard.
5. `engine/shaders/gemm_mmq_gu_q8.comp` — §2 functions + loop; `SOA == 2` arm.
6. `engine/shaders/mmv6.comp` — `group_dot_bsoa` + `SOA == 2` branch in `main`.
7. `engine/src/selftest.rs` — `bsoa_check`, filter wiring, negative controls.
8. `README.md` env table + `engine/LOG.md` entry (prefill stats, decode gate pending).
9. `bespoke-infer/kernel-kb/` record with the exact shaderstats/hash/bench outputs (ground rule 0).

No changes to `mmv6_moe_dedup_body.glsl`, `gemm_mmq.comp`, `gemm_mmq_v5.comp`, `gemm2.comp`, or any down-projection path.

---

## 9. Reproduction evidence collected while writing this spec

Commands and results were run in `/tmp/guprobe` on the RX 6900 XT (RADV NAVI21), not in the repo:

- production-derived `gemm_mmq_gu_q8.comp` + BSOA pf2: `glslc -O --target-env=vulkan1.3`, `spirv-val --scalar-block-layout` green;
- `MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats`: VGPR 128, SGPR 108, 0 spills, Scratch 0, LDS 16,384, code 10,452, 1,889 instructions;
- shipped RAW=1 vs BSOA pf2, 2048 tok / RN=4 / cap 64: both `YHASH=cd80cfcfe4a4be00`, `ynz=5610284/18874432`, `y0=2172748032`, `y1=8454271`;
- one-run best times in that harness: shipped 5.0550 ms, BSOA 4.2186 ms (the research report’s best-of-5 matrix is 4.898 → 3.990 ms).

The on-card decode gate (§6.5) has **not** been run yet; it is the only remaining proof obligation before the default can leave 0.
