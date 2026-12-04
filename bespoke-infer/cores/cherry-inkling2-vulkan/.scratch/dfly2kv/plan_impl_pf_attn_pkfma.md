# Implementation Plan — `CHERRY_ATTN_PF_F16=2`: packed-f16 QK (`v_pk_fmac_f16`) in `attn_pf`

Base: `cherry-inkling2-vulkan` HEAD `b1bc495`. Worktree already carries concurrent REGX/LOWREG edits; **anchor by symbol, not line number**. Opt-in only; default stays `CHERRY_ATTN_PF_F16=1` in `shell-cherry-inkling2.toml:40`, unset env = 0.

## P0 fixes folded in (from rt1/rt2)

1. **Replay bit 23** gated on `pf_visit(k)`, not `k.pf()`: `if pf_visit(k) && k.spec != 2 && attn_pf_f16() == 2 { a |= ARM_ATTN_PF_PKFMA; }`, outside `TIER2_ARMS`, exactly like `ARM_PF_NO_KVQ`.
2. **`spec == 2` clamp**: `attn_pf_f16_eff_word(arm, 2) = arm.min(1)`; verify never takes PK-FMA. Spec-check under env=2 is an **empirical** gate (0 mismatches), not guaranteed by the clamp.
3. **Selftest uses wave32** (`g.pipe_w32` when `supports_w32()`) for PK cases, matching production.
4. **fmt 14/14 CPU mirror**: compare arm2 vs arm1 directly on KVarN `nf == 16` (thresholds `nonfinite==0`, `dm_abs≤2e-2`, `dl_abs≤8e-2`, `rel_l2≤2e-2`); keep CPU mirror only on fmt 1/2/7 (`pf_case` clamped to arm 1); add `kfix=4096` overflow case.
5. **Deadends line 58** reconciliation: this is a new operator (`v_pk_fmac_f16` f16 accumulator + f32 promote + uniform 2⁻⁶), not a retry of the failed `v_dot2_f32_f16` search (which stays 0 in ISA).
6. **Default unchanged**: toml line 40 stays `"1"`; unset stays 0; README best-known config untouched until owner sign-off.
7. Freeze env parse with `LazyLock` (drop mid-process-flip claim); trim consistently with `gpu.rs`.

## Files touched

| file | change |
|---|---|
| `engine/shaders/attn_pf.comp` | `FP16==2` QK arm: pre-scaled f16vec4 FMA chain + f32 promote |
| `engine/src/engine.rs` | parse 0/1/2, eff clamp, `ARM_ATTN_PF_PKFMA = 1 << 23`, replay key on `pf_visit`, LazyLock, visit wiring |
| `engine/src/gpu.rs` | `shaderFloat16` hard-error gate accepts trimmed `"1"`/`"2"` for attn_pf |
| `engine/src/selftest.rs` | `pf_run`/`pf_ref` refactor, non-zero bias fixture, `pf_pkfma_case`, `pf_pkfma_overflow_case`, wave32 pipe |

## Shader (`engine/shaders/attn_pf.comp`)

After `#define KB 16u`:
```glsl
#define PKFMA_QSCALE 0.015625
#define PKFMA_RSCALE 64.0
```
Constant comment: `FP16 = 0u; // 0=f32, 1=f32-acc dots, 2=packed-f16 QK`.

Q conversion:
```glsl
f16vec4 q16[8];
if (FP16 == 2u) for (uint e = 0u; e < 8u; ++e) q16[e] = f16vec4(qv[e] * PKFMA_QSCALE);
else if (FP16 != 0u) for (uint e = 0u; e < 8u; ++e) q16[e] = f16vec4(qv[e]);
```
Score:
```glsl
float d = 0.0;
if (FP16 == 2u) {
    f16vec4 d4 = f16vec4(0.0);
    [[unroll]] for (uint e = 0u; e < 8u; ++e) d4 = fma(q16[e], Ks16[key][sl * 9u + e], d4);
    d = (float(d4.x) + float(d4.y) + float(d4.z) + float(d4.w)) * PKFMA_RSCALE;
} else if (FP16 != 0u) {
    for (uint e = 0u; e < 8u; ++e) d += dot4_f32_f16_(q16[e], Ks16[key][sl * 9u + e]);
} else {
    for (uint e = 0u; e < 8u; ++e) d += dot(qv[e], Ks[key][sl * 9u + e]);
}
```
Do not touch staging/PV/bias/shuffles/`sc[key]`. (rt1 M2: causal guard inputs may be clamped to zero for out-of-range keys without breaking subgroup uniformity; document that staging zeroes `kpos >= khi`.)

## Engine wiring (`engine/src/engine.rs`)

Replace `attn_pf_f16()`:
```rust
fn parse_attn_pf_f16(raw: Option<&str>) -> u32 {
    match raw.map(str::trim) {
        Some("2") => 2,
        Some("1") => 1,
        _ => 0,
    }
}
static ATTN_PF_F16_PARSED: std::sync::LazyLock<u32> =
    std::sync::LazyLock::new(|| parse_attn_pf_f16(std::env::var("CHERRY_ATTN_PF_F16").ok().as_deref()));
pub fn attn_pf_f16() -> u32 {
    if !f16_supported() { return 0; }
    *ATTN_PF_F16_PARSED
}
pub fn attn_pf_f16_eff_word(arm: u32, spec: u8) -> u32 {
    if spec == 2 { arm.min(1) } else { arm }
}
pub fn attn_pf_f16_eff(spec: u8) -> u32 { attn_pf_f16_eff_word(attn_pf_f16(), spec) }
```
Unit tests: trim `"2 "` now parses to 2; `"02"` stays 0. Update junk list accordingly.

`visit` (~symbol `let pf = pf_visit(k)`):
```rust
let pf16 = attn_pf_f16_eff(k.spec);
let pspec = [sp[0], sp[1], sp[2], sp[3], pf16, src32 as u32];
let pp = if pf16 != 0 && g.supports_w32() && std::env::var("CHERRY_ATTN_PF_W64").is_err() {
    g.pipe_w32("attn_pf", &pspec)?
} else {
    g.pipe("attn_pf", &pspec)?
};
```

Replay bit (add const near `ARM_PF_QKVR_OPT`):
```rust
const ARM_ATTN_PF_PKFMA: u32 = 1 << 23;
```
Update `K.arms` doc: bit 23 = attn_pf PK-FMA; bit 22 and 26 free. Update `ARM_PF_QKVR_OPT` comment (remove "bit 23 free").

In `arms_for`, after the `ARM_PF_NO_KVQ` block:
```rust
// L-020a5 PK-FMA: changes attn_pf spec word on every pf_visit dispatch, including
// pf_fam("attn") batches where k.pf() is false. Gate like ARM_PF_NO_KVQ.
if pf_visit(k) && k.spec != 2 && attn_pf_f16() == 2 { a |= ARM_ATTN_PF_PKFMA; }
```
Do **not** add to `TIER2_ARMS`.

`gpu.rs` gate:
```rust
let wanted = std::env::var("CHERRY_GEMM2_F16").is_ok_and(|x| x.trim() == "1")
    || std::env::var("CHERRY_ATTN_PF_F16").is_ok_and(|x| matches!(x.trim(), "1" | "2"));
```

## Selftest (`engine/src/selftest.rs`)

Refactor `pf_case` into `pf_run` (setup + dispatch) + `pf_ref` (CPU mirror), per spec §5.1, with:
- `relb: Vec<f32>` sized `16*16` (1024 B), non-zero `rr/snk/relb`.
- `pf_run` uses wave32 when available:
  ```rust
  let p = if g.supports_w32() && std::env::var("CHERRY_ATTN_PF_W64").is_err() {
      g.pipe_w32("attn_pf", &[...])?
  } else {
      g.pipe("attn_pf", &[...])?
  };
  ```
- Gate PK calls on `f16_support()` (re-exported from `engine`); skip with a logged "f16 unsupported" if false.
- `pf_case` clamps to arm 1: `let arm = crate::engine::attn_pf_f16_eff(0).min(1);` (always 1), CPU band 1e-3/1e-3/2e-3.
- `pf_pkfma_case` (fmt 1/1 and KVarN `nf==16`):
  1. arm2 vs arm1 directly (no CPU) with thresholds `nonfinite==0`, `dm_abs≤2e-2`, `dl_abs≤8e-2`, `rel_l2≤2e-2`.
  2. arm2 vs CPU mirror with same 2e-2 band.
  3. bias degeneracy guard `max_bias >= 0.05`.
- `pf_pkfma_overflow_case`: `src32=true`, `arm=2`, `kfix=4096.0`, compare to CPU; must be finite.

Call sites unchanged: `(kf,vf)==(1,1)` and `nf==16`.

**fmt 14/14 precondition (P0):** before trusting PK gates, run HEAD (`CHERRY_ATTN_PF_F16=0`) and confirm all `pf_case` groups pass with the new bias-bearing mirror. If `fmt 14/14` fails, fix `pf_ref` (KVarN sealed-tile reconstruction / bias indexing) first. The known 10 F16=1 `attn_pf prefill` groups remain expected failures; do not count them as new.

## Verification commands

Shader (cold cache, all 110 shaders):
```bash
S=bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders
glslc -O --target-env=vulkan1.3 -I$S $S/attn_pf.comp -o /tmp/attn_pf.spv
spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/attn_pf.spv
for f in $S/*.comp; do glslc -O --target-env=vulkan1.3 -I$S "$f" -o /tmp/$(basename "$f").spv || exit 1; \
  spirv-val --target-env vulkan1.3 --scalar-block-layout /tmp/$(basename "$f").spv || exit 1; done
```

ACO pipeline gate (wave32, cold cache):
```bash
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  /tmp/pfprobe/probe --shader /tmp/attn_pf.spv --push 160 --spec 16,16,7,7,2,0 --sg 32
# require: VGPRs 128, Spilled VGPRs 0, Spilled SGPRs 0, Scratch 0, LDS size 16384, Instructions 3760
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats \
  /tmp/pfprobe/probe --shader /tmp/attn_pf.spv --push 160 --spec 1,1,1,1,2,0 --sg 32
# require: VGPRs 128, spills 0, LDS size 13312, Instructions 2935
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaders \
  /tmp/pfprobe/probe --shader /tmp/attn_pf.spv --push 160 --spec 16,16,7,7,2,0 --sg 32 2>/tmp/pk.isa
grep -c v_pk_fmac_f16 /tmp/pk.isa   # 448 (224/shader)
grep -c v_pk_mul_f16  /tmp/pk.isa   # 64  (32/shader)
grep -c v_dot2_f32_f16 /tmp/pk.isa  # 0
grep -c s_endpgm /tmp/pk.isa        # 2
```
F16=1 identity: diff `RADV_DEBUG=shaders` for `--spec ...,1,0` against HEAD (only `source_blake3` differs).

Build + unit tests:
```bash
cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml
cargo test --release -p bespoke-cherry-inkling2
```

Selftest (GPU, service stopped):
```bash
BIN=.../release/cherry-inkling2-vulkan
CHERRY_ATTN_PF_F16=0 $BIN --model <gguf> --device 03:00.0 selftest --filter kv
CHERRY_ATTN_PF_F16=1 $BIN --model <gguf> --device 03:00.0 selftest --filter kv
CHERRY_ATTN_PF_F16=2 $BIN --model <gguf> --device 03:00.0 selftest --filter kv
```
Accept: (a) zero FAIL anywhere; (b)/(c) `pkfma` and `pkfma-overflow` lines `mismatches 0 ok`, no non-`attn_pf` FAIL, no new `attn_pf` groups beyond the known 10, no `bias degenerate`, no non-finite.

Spec-check (greedy parity, GPU-gated):
```bash
for arm in 1 2; do
  CHERRY_ATTN_PF_F16=$arm $BIN --model <gguf> --device 03:00.0 --qsa <bin> --ram-kv \
    spec-check <tok> --prompt 300 --steps 128 --widths 0,1,2,3,4,7 --draft <dflash2.gguf>
done
```
Accept: 0 mismatches for **both** arms. If env=2 fails, reject the arm. Negative control: drop the clamp (`pf16 = attn_pf_f16()`) and confirm spec-check still reports 0 or record the finding.

KL gate (arm-vs-arm): short + deep32768, `non-finite rows 0`, KL mean ≤2e-4, p99 ≤1e-3, top1 ≥99.5%. Vision corpus too.

Speed (paired ABBA, 4k/32k): `attn_pf` delta ≤−40 ms at 4k, whole prefill ≤−35 ms; reject at <25 ms.

## Deadends reconciliation (line 58)

Amend `kernel-kb/deadends.md` line 58 (or append a 2026-12-02 row) noting:
- Line 58's rejection is of the **`v_dot2_f32_f16`** search (f16 round-trip lowering to `v_cvt_pkrtz_f16_f32` + scalar `v_fma_f32`), which remains 0 in the retained ISA.
- This attempt is a **different operator**: `v_pk_fmac_f16` f16 accumulator with f32 horizontal promote and a uniform 2⁻⁶ pre-scale (l023b), emitting 224 fmac + 32 mul per shader.
- The f16 staging error band (`l rel 1.0–1.6e-3`, `accrel 2.1e-3`) still breaks the `attn_pf` CPU-mirror contract for F16=1; hence `pf_case` stays clamped to arm 1.

Add kernel-kb record `2026-12-0X_attn-pf-pkfma_attempt01.md` only after the gates pass; add a deadends row only if rejected.

## Rollback

Environmental only: `CHERRY_ATTN_PF_F16=1` (validated) or `=0`/unset (FP32). No code deleted. Default in toml stays `"1"` until owner sign-off.<|end|><|start|> assistant<|channel|>final<|message|>Done.<|end|><|start|><|start|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name="command">
wc -l /home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan_impl_pf_attn_pkfma.md