# Spec — `CHERRY_ATTN_PF_F16=2`: packed-f16 QK accumulate (`v_pk_fmac_f16`) in `attn_pf`

Status: **implementation-ready, opt-in, GPU-gated.** Base: `cherry-inkling2-vulkan` main @ `b1bc495`.
Repo is read-only for this spec; every hunk below is against HEAD.

Files touched:

| file | change |
|---|---|
| `engine/shaders/attn_pf.comp` | `FP16 == 2` QK arm: 1/64 pre-scaled `f16vec4` FMA chain + f32 promote |
| `engine/src/engine.rs` | env parse 0/1/2, `spec == 2` clamp, `ARM_ATTN_PF_PKFMA = 1 << 23`, replay key |
| `engine/src/gpu.rs` | `shaderFloat16` hard-error gate accepts `CHERRY_ATTN_PF_F16=2` |
| `engine/src/selftest.rs` | non-vacuous PK-FMA arm-vs-arm + CPU + overflow gate; `pf_case` refactor |

Unchanged: push layout (160 B), dispatch grid, tick block, `part` format, `attn_merge`, PV math,
KVarN axis staging, and the FP16 = 0/1 shader paths.

---

## 0. Target

Research verdict (`scratch/research_attn_pf_fp16_pkfma.md`): `attn_pf` is **83–90 % FP32-VALU-bound**
(272.16 ms / 96 visits @ 4096 tok; QK 107.7 ms, PV 105.2 ms, bias 13.1 ms, non-FMA residual 46.2 ms).
An f16 accumulator emits `v_pk_fmac_f16` at 2 MAC/instr and halves QK issue:

| per KB block (16 keys, this thread) | FP16 = 1 | FP16 = 2 |
|---|---:|---:|
| QK instructions | 512 `v_fma_mix_f32` | **256 packed** (224 `v_pk_fmac_f16` + 32 `v_pk_mul_f16`) + 21 promote/cvt |
| PV instructions | 512 f32 FMA | 512 f32 FMA (unchanged) |
| QK issue | 512 | 277 → **1.85×** |

Projection: QK 107.7 → 58.2 ms ⇒ `attn_pf` **≈ 223 ms (−49 ms)**, whole 4096-token prefill
1.96 s → ≈ 1.91 s. PV stays f32: an f16 accumulator across 896–2048 keys is numerically unusable,
and `v_dot2_f32_f16` (f32 acc, 2 MAC) is not emittable from GLSL on this toolchain.

Non-goals: no PV change, no `part` format change, no new spec id, no push-word change, no int8 path.

---

## 1. Measured evidence (this pass, cold cache)

Toolchain: Mesa 26.0.8 RADV/ACO, glslc 2026.1, RX 6900 XT `RADV NAVI21` (`gfx1030`), 160-B push,
`MESA_SHADER_CACHE_DISABLE=1`. The probe patched HEAD's `attn_pf.comp` with exactly the §3 code
(`/tmp/pfprobe/attn_pf_pk.comp`); `RADV_DEBUG=shaders` emits **two** copies of the binary
(two `s_endpgm`), so per-shader counts are half the grep count.

### 1.1 `RADV_DEBUG=shaderstats` (both shipped staging formats)

| spec word `[KQ,VQ,KVB,VVB,FP16,SRC32]`, `--sg 32` | Instr | VGPR | Spilled VGPR | Spilled SGPR | Scratch | LDS | Code |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[16,16,7,7,1,0]` KVarN6, F16 = 1 (HEAD) | 3972 | 128 | 0 | 0 | 0 | 16384 | 25776 |
| `[16,16,7,7,2,0]` KVarN6, **F16 = 2** | **3760** | **128** | **0** | **0** | **0** | 16384 | 23404 |
| `[1,1,1,1,1,0]` SWA f16, F16 = 1 (HEAD) | 3143 | 128 | 0 | 0 | 0 | 13312 | 20268 |
| `[1,1,1,1,2,0]` SWA f16, **F16 = 2** | **2935** | **128** | **0** | **0** | **0** | 13312 | 17928 |

`Subgroups per SIMD: 8` on all four; 128 VGPR × 256 threads = 32768, exactly 2 WGs/CU — occupancy is
unchanged from F16 = 1 (which is already 128 in this recipe). **Do not accept a 129-VGPR build.**

### 1.2 ACO ISA counts (per shader, i.e. half the duplicated dump)

| arm | `v_pk_fmac_f16` | `v_pk_mul_f16` | `v_fma_mix_f32` | `v_cvt_f32_f16` | `v_fmac_f32` |
|---|---:|---:|---:|---:|---:|
| KVarN6 F16 = 2 | **224** | **32** | 608 | 21 | 85 |
| KVarN6 F16 = 1 | 0 | 0 | 1072 | 21 | 85 |
| SWA f16 F16 = 2 | **224** | **32** | 576 | 0 | 76 |
| SWA f16 F16 = 1 | 0 | 0 | 1040 | 0 | 76 |

`v_dot2_f32_f16` = 0 in every arm, as established. The 608/576 `v_fma_mix_f32` are the untouched PV
accumulators. The 21 promote/cvt per 16 keys is the whole per-key horizontal reduction.

### 1.3 F16 = 1 is byte-identical to HEAD

Compiling the patched shader with `FP16 = 1` and diffing the full ACO ISA against HEAD's `.spv`:
**only the `source_blake3` line differs** (new source text, same instructions). The `FP16 == 2`
branch is compile-time dead for 0/1, so the validated arms cannot move.

---

## 2. Numeric design

### 2.1 Thread/key mapping (unchanged)

A query owns 4 lanes; lane `sl` owns dims `[32·sl, 32·sl+32)`. `Ks16[key][sl*9 + e]` is the `e`-th
`f16vec4` of that lane, `e = 0..7`; `q16[e]` is the matching Q slice. The kernel's 8-term chain per
component is what bounds the f16 error (not a 32-term chain).

### 2.2 Exact chain

One `f16vec4` accumulator per key, 8 fused f16 FMAs, then promote + f32 horizontal sum:

```glsl
f16vec4 d4 = f16vec4(0.0);
[[unroll]] for (uint e = 0u; e < 8u; ++e) d4 = fma(q16[e], Ks16[key][sl * 9u + e], d4);
d = (float(d4.x) + float(d4.y) + float(d4.z) + float(d4.w)) * PKFMA_RSCALE;
```

ACO lowers each `f16vec4` FMA to 2 `v_pk_fmac_f16` (2 half values/instruction); the first term of the
zero-initialised chain becomes 2 `v_pk_mul_f16`. 16 keys ⇒ 224 fmac + 32 mul per block. Components
are independent f16 accumulators; the `x+y+z+w` sum and the `×64` happen in f32.

### 2.3 Pre-scale: 2⁻⁶ on Q (the l023b rule)

`PKFMA_QSCALE = 0.015625` (2⁻⁶), `PKFMA_RSCALE = 64.0`. Q is scaled **in f32 before the f16
conversion**, then the dot is scaled back after the promote. Because scaling by a power of two
commutes with rounding, `f16(q·2⁻⁶) == f16(q)·2⁻⁶` exactly (normal range), so Q's f16 rounding is the
same as F16 = 1; **the pre-scale adds no q rounding**. `×64` on an f32 result is exact.

The precedent is `kernel-kb/records/2026-11-28_l023b-unified-prefill-leap_attempt01.md`: the packed
f16 accumulator overflowed on decoded weights there, and "a uniform 1/64 weight scale keeps every
packed product inside f16 range while ×64 in the f32 flush restores the exact GEMM scale."

### 2.4 Overflow bound

Per component (8 terms, Q already pre-scaled):

```
|acc_comp| <= 8 · (qmax / 64) · kmax = qmax · kmax / 8
```

No overflow iff

```
qmax · kmax < 8 · 65504 = 524,032          (per-component hard bound)
```

The four components are separate f16 accumulators; their sum is f32, so the full 32-term lane dot may
be up to 4× that (2.1e6) with no f16 overflow. Without the pre-scale the same chain overflows when
`qmax·kmax > 65504/8 = 8188`; the 2⁻⁶ buys **64× headroom**.

Acceptance for real data: `qmax·kmax <= 262,016` (2× margin). For a 128-dim attention with
`scale = 1/sqrt(128)`, an unscaled logit of ±30 already implies a dot of ≈340; realistic
`qmax·kmax` is O(10³–10⁴), 50–500× under the hard bound (25–250× under the 2× gate). **Empirical guard:** the KL/`forward` gate
requires `non-finite rows == 0` on short, deep, and vision dumps; an outlier that overflowed would
turn `d` into inf and the softmax into NaN, which those counters catch. The selftest's
large-magnitude case (§5.3) is also non-vacuous: at `kfix = 4096` the no-pre-scale chain overflows
(per-component worst 8·3·16384 = 393k > 65504) while the shipped chain holds ≤ 6.1k.

### 2.5 Underflow / subnormals

Q values with `|q| < 64 · 5.96e-8 = 3.8e-6` flush to zero after the pre-scale. The lost contribution
to one component is `< 8 · 3.8e-6 · kmax`; for `kmax = 100` that is 3e-3 on the unscaled dot
(≈2.7e-4 on the logit) — far under the f16 accumulation band. RDNA2 f16 VALU keeps denormals
(no FTZ bit for f16); even a flush costs only terms that are already below the noise. No subnormal
path is needed.

### 2.6 Error budget

Only the 8-term f16 accumulation is new. Per component ε ≈ 4.9e-4·√8·|partial|; measured on
fixture-like data (`q∈[-3,3]`, `K∈[-4,4]`, 32 dims/lane): total per-key dot error mean 0.037,
p99 0.078, max 0.123 on |d|≈36; with the fixture's `scale = 0.1` that is a **0.4–12e-3 logit**
perturbation. Full 351-key softmax simulation: max `|Δm| = 7.7e-3`, max `|Δl| = 3.6e-2` at `l≈1.6`,
max acc relL2 = 7.2e-3. This is the same order as the existing F16 = 1 staging band
(`l rel 1.0–1.6e-3`, `accrel 2.1e-3`) and 13× under the q6 pool noise; the §5 gates are set 2–7×
above the measured simulator errors and 20–50× below the failure modes (missing `×64`, dropped
component, overflow).

PV/softmax/`part` are untouched; the only cross-arm difference is `sc[key]`.

---

## 3. Shader change — `engine/shaders/attn_pf.comp`

### 3.1 Anchors

- `#define KB 16u` line 26; `constant_id = 4` (`FP16`) line 28.
- `f16vec4 q16[8]` + init lines 112–113.
- score loop line 246; FP16 dot line 252.

### 3.2 Exact hunks

Add after `#define KB 16u`:

```glsl
// FP16 = 2 (packed-f16 QK accumulate): each 8-term f16vec4 chain holds dot/64. 2^-6 is the
// l023b uniform pre-scale that keeps every packed partial inside the f16 range; the f32 promote
// multiplies it back exactly (power of two -> no rounding).
#define PKFMA_QSCALE 0.015625
#define PKFMA_RSCALE 64.0
```

Update the constant comment:

```glsl
layout(constant_id = 4) const uint FP16 = 0u;   // L-020a5: f16 K/V staging (0 = f32, 1 = f32-acc dots, 2 = packed-f16 QK)
```

Q conversion (lines 112–113):

```glsl
        f16vec4 q16[8];
        if (FP16 == 2u) for (uint e = 0u; e < 8u; ++e) q16[e] = f16vec4(qv[e] * PKFMA_QSCALE);
        else if (FP16 != 0u) for (uint e = 0u; e < 8u; ++e) q16[e] = f16vec4(qv[e]);
```

Score (line 250–253), replacing the `d = 0.0;` + dispatch block:

```glsl
                    float d = 0.0;
                    if (FP16 == 2u) {
                        // packed-f16 QK: one f16vec4 accumulator per key -> 8 fused f16 FMAs
                        // (16 v_pk_fmac_f16) over the lane's 32 dims; promote once to f32 and
                        // undo the 2^-6 pre-scale. PV / staging stay f32 and unchanged.
                        f16vec4 d4 = f16vec4(0.0);
                        [[unroll]] for (uint e = 0u; e < 8u; ++e) d4 = fma(q16[e], Ks16[key][sl * 9u + e], d4);
                        d = (float(d4.x) + float(d4.y) + float(d4.z) + float(d4.w)) * PKFMA_RSCALE;
                    } else if (FP16 != 0u) {
                        for (uint e = 0u; e < 8u; ++e) d += dot4_f32_f16_(q16[e], Ks16[key][sl * 9u + e]);
                    } else {
                        for (uint e = 0u; e < 8u; ++e) d += dot(qv[e], Ks[key][sl * 9u + e]);
                    }
```

Do **not** touch `Ks16/Vs16` staging, the PV loop (line 276), the bias, the shuffles, or the
`sc[key]`/`m_blk` code. The `[[unroll]]` is ISA-identical to the un-annotated probe (verified) and
protects against a future compiler keeping the 8-trip loop rolled (which would make
`Ks16[key][...]` dynamically indexed and could spill).

### 3.3 Shader-level acceptance

- KVarN6 `[16,16,7,7,2,0]`: VGPR 128, 0 spilled VGPR/SGPR, 0 scratch, LDS 16384, 224 `v_pk_fmac_f16`
  + 32 `v_pk_mul_f16` per shader.
- SWA f16 `[1,1,1,1,2,0]`: VGPR 128, 0 spills, LDS 13312, same packed counts.
- `FP16 = 0/1` ISA unchanged modulo the source hash.

KVarN 12–18 share one score path (the packed chain reads `Ks16` only); they differ in the staging
code, not in the QK arithmetic, so kvarn6 (16, the heaviest axis recipe) is the representative gate.
SWA f16 and KVarN6 are the two staging formats production uses (README: `full=kvarn*`, `swa=f16`).

---

## 4. Engine wiring

### 4.1 Env parse — `engine/src/engine.rs:805-809`

```rust
/// L-020a5: packed-f16 attn_pf K/V staging; independent of `gemm2_f16` for A/B isolation.
/// `CHERRY_ATTN_PF_F16=1` keeps the validated f16-staging / f32-accumulator dots, `=2` adds the
/// packed-f16 QK accumulate (`v_pk_fmac_f16`). Unset stays 0 (FP32), exactly as HEAD.
fn parse_attn_pf_f16(raw: Option<&str>) -> u32 {
    match raw {
        Some("2") => 2,
        Some("1") => 1,
        _ => 0,
    }
}
pub fn attn_pf_f16() -> u32 {
    if !f16_supported() { return 0; }
    parse_attn_pf_f16(std::env::var("CHERRY_ATTN_PF_F16").ok().as_deref())
}
/// The specialization word actually dispatched. `spec == 2` verify must reproduce the measured
/// 0/128 greedy parity on FP16 = 1, so the PK-FMA arm is clamped there (0/1 pass through).
pub fn attn_pf_f16_eff_word(arm: u32, spec: u8) -> u32 {
    if spec == 2 { arm.min(1) } else { arm }
}
pub fn attn_pf_f16_eff(spec: u8) -> u32 {
    attn_pf_f16_eff_word(attn_pf_f16(), spec)
}
```

Default policy: the deployed bundle keeps `CHERRY_ATTN_PF_F16=1` (README best-known config and
`bespoke-infer/configs/shell-cherry-inkling2.toml` line 40); this change does **not** flip any
default. `=2` is opt-in until the GPU gates pass. Note that HEAD's *binary* default (variable unset)
is 0/FP32 — that is unchanged here; "keep default 1" means the pinned deployment config, not
`attn_pf_f16()`'s fallback.

### 4.2 Dispatch spec + wave32 — `engine/src/engine.rs:4569-4577` (inside `visit`)

```rust
            let pf16 = attn_pf_f16_eff(k.spec);
            let pspec = [sp[0], sp[1], sp[2], sp[3], pf16, src32 as u32];
            let pp = if pf16 != 0 && g.supports_w32() && std::env::var("CHERRY_ATTN_PF_W64").is_err() {
                g.pipe_w32("attn_pf", &pspec)?
            } else {
                g.pipe("attn_pf", &pspec)?
            };
```

`k.spec` is the visit's spec (0/1/2), so verify rows (`spec = 2`, multi-row → `pf_visit` true) send
FP16 = 1 even under `CHERRY_ATTN_PF_F16=2`. Prefill keeps wave32 exactly as today.

**Spec constant decision: reuse `constant_id = 4` with value 2, not a new id.**
`Gpu::pipe`/`pipe_w32` key the cache on the full spec vector (`(name, spec.to_vec())`, separate
`pipes`/`pipes32` maps), so `[…,2,0]` and `[…,1,0]` never collide; pspec stays 6 words and the
existing `FP16 != 0` staging conditions (Ks16/Vs16, q16) are unchanged. A new id would require a 7th
word, a second staging predicate (`FP16 != 0 || PK != 0`), and a new no-op branch — no benefit.
Spec id 6 remains free.

### 4.3 Replay bit 23 — `engine/src/engine.rs:860-866`, `arms_for`

```rust
/// Prefill PK-FMA arm: `CHERRY_ATTN_PF_F16=2` changes the shader's FP16 specialization word and
/// therefore the recorded pipeline. Bit 23 was freed by the reverted LOWREG attempt; bit 22 and
/// bit 26 stay free.
const ARM_ATTN_PF_PKFMA: u32 = 1 << 23;
const ARM_PF_QKVR_OPT: u32 = 1 << 25;
```

In `arms_for`, next to the other `pf_arm` bits (after line 5617's `pf_arm` and the `ARM_PF_NO_KVQ`
block):

```rust
        // L-020a5 PK-FMA: the recorded attn_pf pipeline spec changes (2 vs 1), so a CB recorded under
        // one arm must never replay under the other. `pf_arm` already pins this to prefill / spec != 2;
        // verify keeps FP16 = 1 and a bit-clear key.
        if pf_arm && attn_pf_f16() == 2 { a |= ARM_ATTN_PF_PKFMA; }
```

`pf_arm = k.pf() && k.spec != 2`; this bit must NOT be in `TIER2_ARMS` (that set is applied from the
rounded `kt` batch; this one is a dispatch-set property like `ARM_PF_NO_KVQ`). The `K` doc comment
at `engine.rs:2395-2400` currently says "bit 23 is free again (reverted LOWREG)" — update it to
"bit 23 = attn_pf PK-FMA, bit 22/26 free".

Replay semantics: env=2 changes the key for every prefill CB (bit set) and leaves verify/decode keys
untouched (bit 0, because `pf_arm` is false for `spec = 2` and `pf_visit` false for decode). Flipping
the env mid-process therefore re-records instead of replaying the wrong pipeline.

### 4.4 `shaderFloat16` boot gate — `engine/src/gpu.rs:222-230`

```rust
            let wanted = std::env::var("CHERRY_GEMM2_F16").is_ok_and(|x| x == "1")
                || std::env::var("CHERRY_ATTN_PF_F16").is_ok_and(|x| x == "1" || x == "2");
```

`set_f16_support(false)` already forces `attn_pf_f16()` to 0 on a device without the feature; this
keeps an explicit `=2` a hard boot error instead of a silent downgrade.

---

## 5. Selftest — non-vacuous PK-FMA gate (`engine/src/selftest.rs`)

Current `pf_case` (line 5829) is vacuous for the bias path: `rr`, `sink` and `relb` are all zeros
(and `relb` is allocated 256 B but read as 16 f32 rows × 64 B = 1024 B). It also runs whatever
`attn_pf_f16()` returns and compares to a 1e-3/2e-3 FP32 band, which F16 = 2 must not be judged by.
Refactor as below.

### 5.1 Refactor `pf_case` into setup + reference + compare

```rust
struct PfBufs {
    part: Vec<f32>,   // chunk-0 part slots, [3 rows][8 kvh][392]
    q: Vec<f32>,      // [3 rows][3072]
    krows: Vec<f32>,  // [3 rows][1024], kfix-scaled
    vrows: Vec<f32>,  // [3 rows][1024]
    rr: Vec<f32>,     // [3 rows][384], non-zero
    snk: Vec<f32>,    // [3 rows][24], non-zero
    relb: Vec<f32>,   // [16 dist][16], non-zero f32 (64 B/row, matches the shader)
}

/// One attn_pf dispatch over the pf fixture. `arm` = FP16 specialization word (0/1/2); `kfix`
/// scales the f32 K batch rows (read only on SRC32) to exercise the f16-accumulator headroom.
fn pf_run(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &Slice, tail_s: &Slice, bkv_s: &Slice,
          src32: bool, arm: u32, kfix: f32) -> Result<PfBufs> {
    use crate::engine::NMAX;
    let n = 3usize;
    let mut seed = 999 + f.kf as u64 * 13;
    let krows: Vec<f32> = (0..n * 1024)
        .map(|i| f.src[(f.base + i / 1024) * 2048 + i % 1024] * kfix).collect();
    let vrows: Vec<f32> = (0..n * 1024)
        .map(|i| f.src[(f.base + i / 1024) * 2048 + 1024 + i % 1024]).collect();
    let ks = arena.alloc(g, n * 1024 * 4)?; ks.write(0, &krows);
    let vs = arena.alloc(g, n * 1024 * 4)?; vs.write(0, &vrows);
    let q: Vec<f32> = (0..n * 3072).map(|_| lcg(&mut seed) * 3.0).collect();
    let qs = arena.alloc(g, q.len() * 4)?; qs.write(0, &q);
    // non-vacuous bias fixture (HEAD had zeros): r, relb, sink all non-zero. relb is f32
    // [extent][16]; the old 16x16 u16 allocation was over-read by the shader.
    let rr: Vec<f32> = (0..n * 384).map(|_| lcg(&mut seed) * 0.5).collect();
    let rr_s = arena.alloc(g, n * 384 * 4)?; rr_s.write(0, &rr);
    let snk: Vec<f32> = (0..n * 24).map(|_| lcg(&mut seed) * 2.0).collect();
    let sink = arena.alloc(g, n * 24 * 4)?; sink.write(0, &snk);
    let relb: Vec<f32> = (0..16 * 16).map(|_| lcg(&mut seed) * 0.5).collect();
    let relb_s = arena.alloc(g, relb.len() * 4)?; relb_s.write(0, &relb);
    // ... part / tick / pt / seal exactly as HEAD ...
    let p = g.pipe("attn_pf", &[f.kf, f.vf, f.kbf, f.vbf, arm, src32 as u32])?;
    let push = Push::new()
        .p(qs.addr).p(rr_s.addr).p(bkv_s.addr).p(pool_s.addr).p(part.addr).p(tick.addr)
        .p(sink.addr).p(relb_s.addr).p(tail_s.addr)
        .p(f.page_bytes as u64).p(f.slot_off as u64).p(seal_s.addr)
        .u(NMAX as u32).u(0).u(f.slot as u32).u(40).u(1056).u(0).u(16).u(0)
        .u(f.tail_cap).u(0).u((2 * f.tail_cap as usize * 2048) as u32)
        .f(0.1)
        .p(ks.addr).p(vs.addr);
    assert_eq!(push.0.len(), 160, "attn_pf push layout");
    rec.dispatch(g, &p, &push, (1, 8, 1));
    rec.end(g)?;
    let fl = g.fence()?;
    gpu::submit(g, g.cq, rec.cb, fl)?;
    gpu::wait(g, fl, 0)?;
    let part_out = part.read::<f32>(0, n * 8 * 392);
    unsafe { g.device.destroy_fence(fl, None) };
    Ok(PfBufs { part: part_out, q, krows, vrows, rr, snk, relb })
}
```

Only the `relb` slice name changes (`relb_s`); the push words, grid and tick are HEAD's.

The PK gate needs `shaderFloat16`. `Gpu::open` clears the support flag on a device without it and
`attn_pf_f16()` returns 0, but `pf_run(..., 2, ...)` would then fail pipeline creation. On the only
target (gfx1030) the feature exists; if the suite must also run on a non-f16 device, gate the two
`pf_pkfma*` calls on a public `f16_support()` getter re-exported from `engine`.

`q` is generated immediately after `seed` (before `rr/snk/relb`), so its values stay identical to
HEAD's fixture.

CPU mirror (was inline in `pf_case`):

```rust
/// f32 reference in the kernel's part layout; includes the inline relative bias exactly as
/// attn_pf.comp does it: bias = <rq[16], relb[dist][16]> - sink, dist = min(pos-key, extent), and
/// bias = -sink when dist == extent. Returns (part, max_abs_bias) to prove the fixture is live.
fn pf_ref(f: &Fix, b: &PfBufs, src32: bool) -> (Vec<f32>, f32) {
    let n = 3usize; let scale = 0.1f32;
    let mut out = vec![0f32; n * 8 * 392];
    let mut max_bias = 0f32;
    for r in 0..n {
        let pos = f.base + r; let np = pos + 1;
        for gidx in 0..8usize { for hj in 0..3usize {
            let h = gidx * 3 + hj;
            let qv = &b.q[r * 3072 + h * 128..r * 3072 + h * 128 + 128];
            let rq = &b.rr[r * 384 + h * 16..r * 384 + h * 16 + 16];
            let sn = b.snk[r * 24 + h];
            let bias = |key: usize| -> f32 {
                let dist = (pos - key).min(16);
                let mut a = 0.0f32;
                if dist < 16 { for i in 0..16 { a += rq[i] * b.relb[dist * 16 + i]; } }
                a - sn
            };
            // Non-vacuity probe: the r·relb dot must be non-zero for at least one distance.
            for d in 0..16usize {
                let mut a = 0.0f32;
                for i in 0..16 { a += rq[i] * b.relb[d * 16 + i]; }
                max_bias = max_bias.max(a.abs());
            }
            let krow = |key: usize| -> &[f32] {
                if src32 && key >= f.base { &b.krows[(key - f.base) * 1024 + gidx * 128..][..128] }
                else { &f.kref[key][gidx * 128..gidx * 128 + 128] }
            };
            let vrow = |key: usize| -> &[f32] {
                if src32 && key >= f.base { &b.vrows[(key - f.base) * 1024 + gidx * 128..][..128] }
                else { &f.vref[key][gidx * 128..gidx * 128 + 128] }
            };
            let mut m = f32::MIN;
            for key in 0..np {
                let kr = krow(key); let mut d = 0.0f32;
                for e in 0..128 { d += qv[e] * kr[e]; }
                let bias_val = bias(key);
                m = m.max(d * scale + bias_val);
            }
            let mut l = 0.0f32; let mut acc = [0f32; 128];
            for key in 0..np {
                let kr = krow(key); let vr = vrow(key); let mut d = 0.0f32;
                for e in 0..128 { d += qv[e] * kr[e]; }
                let ex = (d * scale + bias(key) - m).exp();
                l += ex;
                for o in 0..128 { acc[o] += ex * vr[o]; }
            }
            let b0 = (r * 8 * 392 + gidx * 392) as usize;
            out[b0 + hj] = m; out[b0 + 3 + hj] = l;
            out[b0 + 8 + hj * 128..b0 + 8 + hj * 128 + 128].copy_from_slice(&acc);
        }}
    }
    (out, max_bias)
}
```

Metrics:

```rust
/// Full diff between a GPU part buffer and a reference part buffer. m/l use HEAD's normalisation
/// (|d| / (|want| + 1e-2)); acc uses the per-head magnitude (|d| / (max|want_acc| + 1e-3)), so a
/// large accumulator cannot hide an error. `rel_l2` is global over every acc element.
#[derive(Default)]
struct PfDiff {
    nonfinite: usize,
    dm_abs: f32,
    dm_rel: f32,
    dl_abs: f32,
    dl_rel: f32,
    dacc_rel: f32,
    rel_l2: f64,
}

fn pf_metrics(got: &[f32], want: &[f32]) -> PfDiff {
    let mut d = PfDiff { nonfinite: got.iter().filter(|v| !v.is_finite()).count(), ..Default::default() };
    let (mut num, mut den) = (0f64, 0f64);
    for r in 0..3usize {
        for gi in 0..8usize {
            let o = r * 8 * 392 + gi * 392;
            for hj in 0..3usize {
                let (gm, wm) = (got[o + hj], want[o + hj]);
                let (gl, wl) = (got[o + 3 + hj], want[o + 3 + hj]);
                d.dm_abs = d.dm_abs.max((gm - wm).abs());
                d.dl_abs = d.dl_abs.max((gl - wl).abs());
                // m is a logit (O(1..20)): the absolute bound is the tight one; +1.0 keeps the
                // relative form from blowing up on a near-zero head.
                d.dm_rel = d.dm_rel.max((gm - wm).abs() / (wm.abs() + 1.0));
                d.dl_rel = d.dl_rel.max((gl - wl).abs() / (wl.abs() + 1e-2));
                let ao = o + 8 + hj * 128;
                let mut mag = 0f32;
                for e in 0..128 {
                    let a = want[ao + e];
                    mag = mag.max(a.abs());
                    let diff = (got[ao + e] - a) as f64;
                    num += diff * diff;
                    den += (a as f64) * (a as f64);
                }
                for e in 0..128 {
                    d.dacc_rel = d.dacc_rel.max((got[ao + e] - want[ao + e]).abs() / (mag + 1e-3));
                }
            }
        }
    }
    d.rel_l2 = (num / den.max(f64::MIN_POSITIVE)).sqrt();
    d
}
```

`pf_case` keeps HEAD's exact per-slot 1e-3/1e-3/2e-3 checks on the CPU reference; only the fixture
setup and the reference construction move:

```rust
fn pf_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &Slice, tail_s: &Slice, bkv_s: &Slice,
           src32: bool) -> Result<usize> {
    // HEAD's CPU-parity band stays on the validated arm even when CHERRY_ATTN_PF_F16=2 is set.
    let arm = crate::engine::attn_pf_f16_eff(0).min(1);
    let b = pf_run(g, arena, f, pool_s, tail_s, bkv_s, src32, arm, 1.0)?;
    let (want, max_bias) = pf_ref(f, &b, src32);
    let got = &b.part;
    let mut bad = 0usize;
    if max_bias < 0.05 { bad += 1; eprintln!("  attn_pf fixture: bias degenerate (max {max_bias:.3e})"); }
    for r in 0..3usize {
        for gidx in 0..8usize {
            for hj in 0..3usize {
                let o = (r * 8 * 392 + gidx * 392) as usize;
                let mut mag = 0f32;
                for e in 0..128 { mag = mag.max(want[o + 8 + hj * 128 + e].abs()); }
                let mut maxerr = 0f32;
                for e in 0..128 {
                    let (g, w) = (got[o + 8 + hj * 128 + e], want[o + 8 + hj * 128 + e]);
                    maxerr = maxerr.max((g - w).abs() / (mag + 1e-3));
                }
                if (got[o + hj] - want[o + hj]).abs() / (want[o + hj].abs() + 1e-2) > 1e-3
                    || (got[o + 3 + hj] - want[o + 3 + hj]).abs() / (want[o + 3 + hj].abs() + 1e-2) > 1e-3
                    || maxerr > 2e-3
                {
                    bad += 1;
                    eprintln!("  attn_pf r{r} g{gidx} h{hj}: m {} vs {} | l {} vs {} | accrel {maxerr:.2e}",
                              got[o + hj], want[o + hj], got[o + 3 + hj], want[o + 3 + hj]);
                }
            }
        }
    }
    Ok(bad)
}
```

Call sites (lines ~6805 and ~6934):

```rust
            let bad = pf_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, s32)?;
            // ... same eprintln ...
        }
        // PK-FMA arm gate: the one test that always dispatches both arms, independent of the env.
        if (kf, vf) == (1, 1) {
            let bad = pf_pkfma_case(g, arena, &f, &pool_s, &tail_s, &bkv_s)?;
            fails += (bad > 0) as usize;
            eprintln!("{:5} fmt {kf}/{vf} prefill pkfma mismatches {} {}", "attn_pf", bad, if bad == 0 { "ok" } else { "FAIL" });
        }
```

and in the KVarN loop (`for nf in [12, 14, 15, 16, 18]`), after the `pf_case` line:

```rust
        if nf == 16 {
            let bad = pf_pkfma_case(g, arena, &f, &pool_s, &tail_s, &bkv_s)?;
            fails += (bad > 0) as usize;
            eprintln!("{:5} kvarn fmt {nf} prefill pkfma mismatches {} {}", "attn_pf", bad, if bad == 0 { "ok" } else { "FAIL" });
        }
```

### 5.2 `pf_pkfma_case` — exact gate

```rust
/// F16 = 2 vs F16 = 1 vs CPU f32, always both arms regardless of the env. Non-vacuous: the bias
/// fixture is non-zero, the arm delta is asserted, and the large-magnitude case below would
/// overflow an un-pre-scaled f16 accumulator.
fn pf_pkfma_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &Slice, tail_s: &Slice,
                 bkv_s: &Slice) -> Result<usize> {
    let a1 = pf_run(g, arena, f, pool_s, tail_s, bkv_s, false, 1, 1.0)?;
    let a2 = pf_run(g, arena, f, pool_s, tail_s, bkv_s, false, 2, 1.0)?;
    let (want, max_bias) = pf_ref(f, &a2, false);
    let mut bad = 0;
    if max_bias < 0.05 { bad += 1; eprintln!("  pkfma: bias fixture degenerate ({max_bias})"); }

    // 1) F16 = 2 vs F16 = 1: same fixture, only the QK accumulation changed.
    let d = pf_metrics(&a2.part, &a1.part);
    if d.nonfinite != 0 || d.dm_abs > 2e-2 || d.dm_rel > 2e-2 || d.dl_abs > 8e-2
        || d.dl_rel > 8e-2 || d.dacc_rel > 2e-2 || d.rel_l2 > 2e-2
    {
        bad += 1;
        eprintln!("  pkfma arm2 vs arm1: nf {} dm {:.3e}/{:.3e} dl {:.3e}/{:.3e} dacc {:.3e} relL2 {:.3e}",
                  d.nonfinite, d.dm_abs, d.dm_rel, d.dl_abs, d.dl_rel, d.dacc_rel, d.rel_l2);
    }

    // 2) F16 = 2 vs the CPU f32 mirror.
    let d = pf_metrics(&a2.part, &want);
    if d.nonfinite != 0 || d.dm_abs > 2e-2 || d.dm_rel > 2e-2 || d.dl_abs > 8e-2
        || d.dl_rel > 8e-2 || d.dacc_rel > 2e-2 || d.rel_l2 > 2e-2
    {
        bad += 1;
        eprintln!("  pkfma arm2 vs cpu: nf {} dm {:.3e}/{:.3e} dl {:.3e}/{:.3e} dacc {:.3e} relL2 {:.3e}",
                  d.nonfinite, d.dm_abs, d.dm_rel, d.dl_abs, d.dl_rel, d.dacc_rel, d.rel_l2);
    }
    Ok(bad)
}
```

Threshold justification (measured simulator, §2.6): `dm_abs` 7.7e-3, `dl_abs` 3.6e-2, `dacc_rel`
7.2e-3, `rel_l2` 7.2e-3. A missing `PKFMA_RSCALE` gives `dm_abs ≈ |m|/64`; dropping `.w` from the
reduce gives `dm_abs ≈ 0.25·|m|`; an un-pre-scaled accumulator gives `nonfinite > 0` — all 1–2 orders
over the gate.

### 5.3 Overflow headroom case

```rust
/// The 2^-6 pre-scale must keep a genuinely large-magnitude dot finite. With kfix = 4096 the
/// in-batch K rows reach ±16384 and |q| <= 3: per-component worst 8*3*16384/64 = 6144 (10.6x under
/// 65504), while the same chain without the pre-scale sums to 393k and overflows. The three scaled
/// keys dominate every q·K in this fixture, so m always exercises the headroom.
fn pf_pkfma_overflow_case(g: &Gpu, arena: &mut Arena, f: &Fix, pool_s: &Slice, tail_s: &Slice,
                          bkv_s: &Slice) -> Result<usize> {
    let b = pf_run(g, arena, f, pool_s, tail_s, bkv_s, true /* SRC32 f32 rows */, 2, 4096.0)?;
    let (want, _) = pf_ref(f, &b, true);
    let d = pf_metrics(&b.part, &want);
    let mut bad = 0;
    if d.nonfinite != 0 { bad += 1; eprintln!("  pkfma overflow: {} non-finite outputs", d.nonfinite); }
    if d.dm_abs > 2e-2 || d.dm_rel > 2e-2 || d.dl_abs > 8e-2 || d.dl_rel > 8e-2
        || d.dacc_rel > 2e-2 || d.rel_l2 > 2e-2
    {
        bad += 1;
        eprintln!("  pkfma overflow vs cpu: dm {:.3e}/{:.3e} dl {:.3e}/{:.3e} dacc {:.3e} relL2 {:.3e}",
                  d.dm_abs, d.dm_rel, d.dl_abs, d.dl_rel, d.dacc_rel, d.rel_l2);
    }
    Ok(bad)
}
```

Call it once per selftest run (e.g. after the `(1,1)` PK case, on the same fixture):

```rust
            let bad = pf_pkfma_overflow_case(g, arena, &f, &pool_s, &tail_s, &bkv_s)?;
            fails += (bad > 0) as usize;
            eprintln!("{:5} fmt {kf}/{vf} prefill pkfma-overflow mismatches {} {}", "attn_pf", bad, if bad == 0 { "ok" } else { "FAIL" });
```

### 5.4 Mutation controls (must fail, then restore)

These prove the gate is not vacuous; run them once on a throwaway build, then revert:

1. `#define PKFMA_RSCALE 63.0` → `dm ≈ |m|/64` ⇒ both arm-vs-arm and CPU gates FAIL.
2. Drop `.w`: `d = (float(d4.x) + float(d4.y) + float(d4.z)) * PKFMA_RSCALE` → dm ≈ 0.25·|m| ⇒ FAIL.
3. `q16[e] = f16vec4(qv[e])` for `FP16 == 2` (no pre-scale, keep `×64`) → dm ≈ 63·|m| ⇒ FAIL.
4. Remove both the pre-scale **and** `PKFMA_RSCALE` → the normal fixture passes (control), but
   `pf_pkfma_overflow_case` reports non-finite (the headroom guard is live).
5. CPU control: zero `rr`/`relb`/`snk` → `max_bias < 0.05` must trip the fixture check (the old
   test would silently pass).

### 5.5 Unit tests (pure, no GPU)

Add next to the other `#[cfg(test)]` modules in `engine.rs`:

```rust
#[cfg(test)]
mod pf_f16_arm_tests {
    use super::{attn_pf_f16_eff_word, parse_attn_pf_f16};

    #[test]
    fn parses_only_0_1_2() {
        assert_eq!(parse_attn_pf_f16(None), 0);
        assert_eq!(parse_attn_pf_f16(Some("0")), 0);
        assert_eq!(parse_attn_pf_f16(Some("1")), 1);
        assert_eq!(parse_attn_pf_f16(Some("2")), 2);
        for junk in ["3", "-1", "true", "2 ", "02", ""] {
            assert_eq!(parse_attn_pf_f16(Some(junk)), 0, "{junk:?}");
        }
    }

    #[test]
    fn spec2_verify_never_takes_pkfma() {
        for arm in 0..=2u32 {
            assert_eq!(attn_pf_f16_eff_word(arm, 2), arm.min(1), "arm {arm}");
            assert_eq!(attn_pf_f16_eff_word(arm, 0), arm);
            assert_eq!(attn_pf_f16_eff_word(arm, 1), arm);
        }
    }
}
```

---

## 6. Verification plan

Run on the RX 6900 XT with the service stopped (VRAM free). `BIN` = release binary.

### 6.1 Static shader gate

```bash
S=bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders
glslc -O --target-env=vulkan1.3 -I$S $S/attn_pf.comp -o /tmp/attn_pf.spv
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/attn_pf.spv
# all 110 shaders (build.rs does the same):
for f in $S/*.comp; do glslc -O --target-env=vulkan1.3 -I$S "$f" -o /tmp/$(basename "$f").spv || exit 1; \
  spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/$(basename "$f").spv || exit 1; done
```

ACO pipeline gate (the research probe: `probe.c`, `--push 160`, spec words are `constant_id` order):

```bash
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  /tmp/pfprobe/probe --shader /tmp/attn_pf.spv --push 160 --spec 16,16,7,7,2,0 --sg 32
# require: VGPRs 128, Spilled VGPRs 0, Spilled SGPRs 0, Scratch 0, LDS size 16384, Instructions 3760
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  /tmp/pfprobe/probe --shader /tmp/attn_pf.spv --push 160 --spec 1,1,1,1,2,0 --sg 32
# require: VGPRs 128, spills 0, LDS size 13312, Instructions 2935

MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders \
  /tmp/pfprobe/probe --shader /tmp/attn_pf.spv --push 160 --spec 16,16,7,7,2,0 --sg 32 2> /tmp/pk.isa
grep -c v_pk_fmac_f16 /tmp/pk.isa   # 448 (two dumped copies -> 224/shader)
grep -c v_pk_mul_f16  /tmp/pk.isa   # 64  (32/shader)
grep -c v_fma_mix_f32 /tmp/pk.isa   # 1216 (608/shader, PV)
grep -c v_dot2_f32_f16 /tmp/pk.isa  # 0
grep -c s_endpgm /tmp/pk.isa        # 2 (the dump duplicates the binary; halve all counts)
```

F16 = 1 regression: build the same `.spv`, run with `--spec 16,16,7,7,1,0`, and diff the full
`RADV_DEBUG=shaders` text against HEAD's shader with only the `source_blake3` line ignored — it must
be byte-identical. Repeat `--spec 1,1,1,1,1,0`.

```bash
git show b1bc495:bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp > /tmp/attn_pf_head.comp
glslc -O --target-env=vulkan1.3 -I$S /tmp/attn_pf_head.comp -o /tmp/attn_pf_head.spv
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders /tmp/pfprobe/probe --shader /tmp/attn_pf_head.spv \
  --push 160 --spec 16,16,7,7,1,0 --sg 32 2> /tmp/head1.isa >/dev/null
diff <(grep -v '^source_blake3:' /tmp/head1.isa) <(grep -v '^source_blake3:' /tmp/new1.isa)
# expected: empty (only the source hash differs)
```

If the probe is not preserved: rebuild `/tmp/pfprobe/probe` from its 150-line `probe.c` (Vulkan
instance → one storage buffer → one pipeline with `VkSpecializationInfo` + required subgroup size →
one dispatch). Do not substitute a full `forward` run for this gate: the engine creates dozens of
pipelines per boot and the per-shader counts are unreadable.

### 6.2 Build + unit tests

```bash
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml
cargo test  --release -p bespoke-cherry-inkling2
```

Both new parser/clamp tests must pass; the existing 35 tests must stay green (the `pf_case` refactor
and the fixture fix are covered by the same suite).

### 6.3 Selftest (both arms, both formats, non-vacuous)

Known baseline: the F16 = 1 staging already sits at `l rel 1.0–1.6e-3` / `accrel 2.1e-3` against the
1e-3/1e-3/2e-3 CPU band, so `--filter kv` with `CHERRY_ATTN_PF_F16=1` reports the **10 known
`attn_pf prefill` format groups** as FAIL (record `2026-11-28_gemm2-attn-pf_fp16-lds-staging`).
That is the F16 = 1 contract, not a regression; do not loosen the band and do not count those as new
failures.

```bash
BIN=.../release/cherry-inkling2-vulkan
# (a) strict CPU band on the FP32 arm: must be 0 FAIL, and it still runs the new PK gate
CHERRY_ATTN_PF_F16=0 $BIN --model <gguf> --device 03:00.0 selftest --filter kv
# (b) production arm: the PK gate is the assertion; the known F16 = 1 prefill FAILs stay as HEAD
CHERRY_ATTN_PF_F16=1 $BIN --model <gguf> --device 03:00.0 selftest --filter kv
# (c) PK arm enabled: pf_case stays clamped to arm 1, PK gate unchanged
CHERRY_ATTN_PF_F16=2 $BIN --model <gguf> --device 03:00.0 selftest --filter kv
```

Accept:

- (a) zero FAIL anywhere, including all `attn_pf ... prefill ... mismatches 0 ok`;
- (b)/(c) the `attn_pf prefill` fail set matches HEAD with FP16 = 1 (the known 10 format groups);
  concretely, `pkfma` and `pkfma-overflow` lines are `mismatches 0 ok`, no FAIL appears in any
  non-`attn_pf` kernel, and no new `attn_pf` format group fails beyond that known set;
- the fixture-bias line (`bias degenerate`) is absent; no non-finite outputs;
- (b) and (c) show the same `pf_case` mismatch lines (the clamp selects the same pipeline in both).

Run the §5.4 mutation controls and record each failing line; restore the shader and rebuild.

### 6.4 KL gate (arm-vs-arm on real logits)

Use the same token file and chunking for both arms; `cmp_logits.py` prints mean/p99/max KL, non-finite
rows and top-1 agreement. Dump with `--stride 64` on deep contexts to bound disk.

```bash
TOK=.../short.tokens              # 181 positions
DEEP=.../deep32768.tokens
COMMON="--model <gguf> --device 03:00.0 --qsa <bin> --ram-kv"
CHERRY_ATTN_PF_F16=1 $BIN $COMMON forward $TOK  --out /tmp/pk1.short.f32 --chunk 1024
CHERRY_ATTN_PF_F16=2 $BIN $COMMON forward $TOK  --out /tmp/pk2.short.f32 --chunk 1024
python3 engine/tools/cmp_logits.py /tmp/pk1.short.f32 /tmp/pk2.short.f32 200058 $TOK

CHERRY_ATTN_PF_F16=1 $BIN $COMMON forward $DEEP --out /tmp/pk1.deep.f32 --chunk 1024 --stride 64
CHERRY_ATTN_PF_F16=2 $BIN $COMMON forward $DEEP --out /tmp/pk2.deep.f32 --chunk 1024 --stride 64
python3 engine/tools/cmp_logits.py /tmp/pk1.deep.f32 /tmp/pk2.deep.f32 200058 $DEEP
```

Accept (arm-vs-arm, both corpora): `non-finite rows 0`, KL mean ≤ 2e-4, p99 ≤ 1e-3, top1 ≥ 99.5 %.
Then score each arm against the existing f32/bf16 reference with the plan's FP16 gate: mean KL
≤ 5e-4 against the reference (the F16 = 1 number must not move by more than 2e-4), `p99` delta
≤ 1e-3, top1 ≥ 98 %, nonfinite 0. Also run the vision corpus (`--filter vision` selftest and one
image forward) because `attn_pf` serves image prefill; a non-finite row there rejects the arm.

If KL mean lands above 2e-4, do not loosen the gate: inspect `kl_max` positions, and only then
decide whether the 8-term chain (rather than e.g. a 4-term split with a mid-chain promote) is the
right arm.

### 6.5 Paired ABBA (speed)

4k and 32k, 3 alternating pairs, first pair discarded (clock ramp / re-record):

```bash
BIN=.../release/cherry-inkling2-vulkan
TOK4K=.../tokens4096              # a >=4096-token prefix file
COMMON="--model <gguf> --device 03:00.0 --qsa <bin> --ram-kv"
# `forward` prints "positions in X s" AFTER model load; that line is the prefill timing.
# /usr/bin/time would include the multi-second weight load and drown a 50 ms delta.
for i in 1 2 3; do
  for arm in 1 2 2 1; do
    CHERRY_ATTN_PF_F16=$arm $BIN $COMMON forward $TOK4K --out /tmp/abba.$arm.f32 \
      --chunk 1024 --last-only 2>&1 | grep "positions in" | sed "s/^/arm=$arm /"
  done
done
# per-kernel attribution on one quiet pair (AUX_PROF disables some unrelated arms; only the
# attn_pf row is read, and it is not gated by !prof):
AUX_PROF=1 CHERRY_ATTN_PF_F16=1 $BIN $COMMON forward $TOK4K --out /tmp/p1.f32 --chunk 1024 --last-only
AUX_PROF=1 CHERRY_ATTN_PF_F16=2 $BIN $COMMON forward $TOK4K --out /tmp/p2.f32 --chunk 1024 --last-only
```

Accept:

- `attn_pf` profile delta ≤ **−40 ms** at 4096 tok (projection −49 ms);
- whole-run 4096 prefill (`positions in`) median ≤ **−35 ms** (projection −50 ms; 1.96 → 1.91 s);
- 32768 pair: `|delta| ≤ 5 ms` (within run-to-run noise, no regression);
- per-kernel table shows the win entirely in `attn_pf`, no other kernel moved (the arm disables
  nothing else);
- `AUX_NO_REPLAY=1` control pair confirms the delta is not a CB-replay artifact (re-record cost
  equal for both arms).

Reject at < 25 ms saved at 4k: the static instruction drop is 5.3 % and the QK issue model must
translate into wall time; a smaller delta means the kernel is not issue-bound in that region, and
the arm should not land.

### 6.6 Spec-check (greedy parity)

```bash
for arm in 1 2; do
  CHERRY_ATTN_PF_F16=$arm $BIN $COMMON spec-check $TOK \
    --prompt 300 --steps 128 --widths 0,1,2,3,4,7 --draft <dflash2.gguf> | tee /tmp/spec.$arm.log
done
```

Accept: every width reports **0 mismatches** in both runs. This is guaranteed by the §4.1 clamp:
`spec == 2` verify dispatches FP16 = 1, the exact arm on which 0/128 parity was measured; only plain
prefill uses FP16 = 2. Cross-env: compare the committed streams from the two logs (or a token file
with `--out` if supported); a first-token difference is allowed only with a matching near-tie in the
KL dump, and must be called out explicitly in the record. Also confirm the arm is live on prefill:
`CHERRY_CB_TRACE=1` shows `arms` with bit 23 (0x800000) set for prefill keys under env 2 and clear
under env 1; a unit-test/probe of `attn_pf_f16_eff(2) == 1` covers the verify side.

Negative control (one-off, throwaway): replace `pf16` with `attn_pf_f16()` (drop the clamp), rebuild,
and rerun spec-check under env 2. If it still reports 0 mismatches, the verify path in this build
does not exercise `attn_pf` in a way that can flip tokens — record that as a finding; the clamp is
still required by the parity contract.

### 6.7 Record

After a pass, add `kernel-kb/records/2026-12-0X_attn-pf-pkfma_attempt01.md` with the schema
(platform gfx1030, action, compiled/correct/tolerance, latency, verifier, verdict) and a
`deadends.md` row only if rejected. Update `README.md`'s best-known config only after the owner
sign-off; the default env stays 1 until then.

---

## 7. Risk register / rollback

| risk | detection | mitigation |
|---|---|---|
| ACO stops emitting packed fmac after a toolchain bump | shaderstats ISA grep < 224 | reject; arm is opt-in |
| VGPR 128 → 129 (occupancy 2 → 1 WG/CU) | shaderstats VGPR > 128 | reject; do not add the clamp/reduce changes |
| f16 overflow on an outlier K | `non-finite rows > 0` in KL; overflow selftest | raise S (2⁻⁷) or promote every 4 slices; never ship with NaN |
| pre-scale not compensated | CPU/arm selftest `dm_abs ≈ 62·|m|` | §5.4 control 3 |
| replay identity miss | CB replay under the wrong arm; `CHERRY_CB_TRACE` key | `ARM_ATTN_PF_PKFMA` bit 23 + unit test |
| verify arm not clamped | spec-check mismatches | `attn_pf_f16_eff` + unit test |
| shader path for FP16 = 0/1 moved | ISA diff vs HEAD | §6.1 identity gate |

Rollback is environmental, not code: `CHERRY_ATTN_PF_F16=1` restores the validated arm with the
same binary; `=0` restores FP32; unset is 0 (HEAD). No code path is deleted.

**When not to apply:** non-wave32 devices (the f16 tile is wave32-gated; `Gpu::supports_w32` falls
back to wave64, where the packed arm is not measured), `spec == 2` verify (clamped), PV (never f16),
and any bundle without the §6.1–6.6 gates.

---

## 8. Apply checklist

1. `attn_pf.comp`: add `PKFMA_QSCALE/PKFMA_RSCALE`, the `q16` pre-scale branch, the `FP16 == 2` score
   arm; leave PV/staging untouched.
2. `engine.rs`: `parse_attn_pf_f16`, `attn_pf_f16`, `attn_pf_f16_eff_word`, `attn_pf_f16_eff`;
   `visit` uses `pf16` for both pspec and the wave32 predicate; `ARM_ATTN_PF_PKFMA = 1 << 23` in
   `arms_for` under `pf_arm && attn_pf_f16() == 2`; update the `K.arms` bit comment.
3. `gpu.rs`: accept `=2` in the `wanted` hard-error gate.
4. `selftest.rs`: refactor `pf_case` into `pf_run`/`pf_ref`; non-zero `rr/sink/relb` with the 16×16
   f32 table; `pf_pkfma_case` + `pf_pkfma_overflow_case`; call them at `(1,1)` and kvarn `nf == 16`;
   clamp `pf_case` to `attn_pf_f16_eff(0).min(1)`.
5. Unit tests for the parser and the `spec == 2` clamp.
6. Run §5.4 controls, then §6.1–6.6; file the record; keep the default at
   `CHERRY_ATTN_PF_F16=1` until the owner says otherwise.
