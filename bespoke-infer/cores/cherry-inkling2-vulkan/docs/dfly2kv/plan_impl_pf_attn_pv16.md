# Plan: `attn_pf` Packed-FP16 PV (`CHERRY_ATTN_PF_F16=5`) — 241.8 → 191.2 ms

Scope: cherry-inkling2-vulkan, `main @ a7630a8`. Defers int8 QK to a separate optional follow-up; banks the clean PV win only.

## 1. Intent
- `FP16 == 5`: QK keeps the **shipped** `v_pk_fmac_f16` path (PKFMA_QSCALE 1.0 / PKFMA_RSCALE 1.0, unchanged) **plus** a block-local f16 PV accumulator promoted to f32 `acc[8]` once per 16-key block (online-softmax rescale exact).
- No int8, no new LDS beyond existing `Ks16`/`Vs16`, no push change, `pspec` stays 6 words.
- Env strict-parse accepts `0/1/2/5`; default unchanged (0) until GPU-gated.
- Replay bit 28 (`ARM_ATTN_PF_PV16 = 1 << 28`) keyed on `pf_visit(k) && k.spec != 2`.
- `spec == 2` clamps 5 → 1 (`eff_word(5,2) == 1`).
- gpu.rs `shaderFloat16` gate accepts `1/2/5`.
- Non-vacuous wave32 selftest: arm 5 vs arm 1 and arm 5 vs arm 2, fmt 1/1 and KVarN 16, thresholds dm ≤ 2e-2·scale, dl ≤ 8e-2·scale, rel_l2 ≤ 2e-2, nonfinite == 0.

## 2. Files to touch
1. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/attn_pf.comp`
2. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/engine.rs`
3. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/gpu.rs`
4. `bespoke-infer/cores/cherry-inkling2-vulkan/engine/src/selftest.rs`

## 3. Shader edits (`attn_pf.comp`)

### 3.1 q16 staging (line 117)
```
if (FP16 == 2u || FP16 == 5u) for (uint e = 0u; e < 8u; ++e) q16[e] = f16vec4(qv[e] * PKFMA_QSCALE);
else if (FP16 != 0u) for (uint e = 0u; e < 8u; ++e) q16[e] = f16vec4(qv[e]);
```

### 3.2 score dot (line 259)
```
if (FP16 == 2u || FP16 == 5u) {
    f16vec4 d4 = f16vec4(0.0);
    [[unroll]] for (uint e = 0u; e < 8u; ++e) d4 = fma(q16[e], Ks16[key][sl * 9u + e], d4);
    d = (float(d4.x) + float(d4.y) + float(d4.z) + float(d4.w)) * PKFMA_RSCALE;
} else if (FP16 != 0u) { ... }
else { ... }
```
Ks16/Vs16 already sized `FP16 != 0u ? KB : 1u`, so FP16=5 stages both (V stays f16; no OOB). Staging loop unchanged (writes Ks16/Vs16 when `FP16 != 0u`).

### 3.3 PV accumulation (replace lines 284-288 block)
Inside `if (any_valid)` after `m = m_blk;`, replace the phase-2 loop:
```
if (FP16 == 5u) {
    f16vec4 pa[8];
    for (uint e = 0u; e < 8u; ++e) pa[e] = f16vec4(0.0);
    [[unroll]] for (uint key = 0u; key < KB; ++key) {
        uint kpos = kb + key;
        if (live && kpos >= lo && kpos <= pos) {
            float pp = exp2((sc[key] - m) * LOG2E);
            l += pp;
            f16vec4 pf = f16vec4(pp);
            for (uint e = 0u; e < 8u; ++e) pa[e] = fma(pf, Vs16[key][sl * 9u + e], pa[e]);
        }
    }
    for (uint e = 0u; e < 8u; ++e) acc[e] += vec4(pa[e]);
} else if (FP16 != 0u) {
    [[unroll]] for (uint key = 0u; key < KB; ++key) {
        uint kpos = kb + key;
        if (live && kpos >= lo && kpos <= pos) {
            float pp = exp2((sc[key] - m) * LOG2E);
            l += pp;
            for (uint e = 0u; e < 8u; ++e) acc[e] = fma(vec4(pp), vec4(Vs16[key][sl * 9u + e]), acc[e]);
        }
    }
} else {
    [[unroll]] for (uint key = 0u; key < KB; ++key) {
        uint kpos = kb + key;
        if (live && kpos >= lo && kpos <= pos) {
            float pp = exp2((sc[key] - m) * LOG2E);
            l += pp;
            for (uint e = 0u; e < 8u; ++e) acc[e] = fma(vec4(pp), Vs[key][sl * 9u + e], acc[e]);
        }
    }
}
```
Barriers stay as-is (staging barrier already uniform; no new subgroup ops).

## 4. Engine edits (`engine.rs`)

### 4.1 parse (line 951)
```
fn parse_attn_pf_f16(raw: Option<&str>) -> u32 {
    match raw.map(str::trim) {
        Some("5") => 5,
        Some("2") => 2,
        Some("1") => 1,
        _ => 0,
    }
}
```

### 4.2 eff_word (line 966) — already clamps via min(1); verify 5->1
```
pub fn attn_pf_f16_eff_word(arm: u32, spec: u8) -> u32 {
    if spec == 2 { arm.min(1) } else { arm }   // 5 -> 1 when spec==2
}
```
No change needed; add unit test `attn_pf_f16_eff_word(5, 2) == 1`.

### 4.3 replay bit (after ARM_ATTN_PF_PKFMA, ~line 1029)
```
const ARM_ATTN_PF_PV16: u32 = 1 << 28;
```

### 4.4 arms_for (after PK-FMA block, ~line 5851)
```
if pf_visit(k) && k.spec != 2 && attn_pf_f16() == 5 {
    a |= ARM_ATTN_PF_PV16;
}
```

### 4.5 dispatch (line 4806) — unchanged: `let pf16 = attn_pf_f16_eff(k.spec);` already passes 5 through.

### 4.6 unit tests (line 8787 module)
Add:
```
assert_eq!(parse_attn_pf_f16(Some("5")), 5);
assert_eq!(attn_pf_f16_eff_word(5, 2), 1);
assert_eq!(attn_pf_f16_eff_word(5, 0), 5);
```

## 5. gpu.rs edit (line 226)
```
let wanted = std::env::var("CHERRY_GEMM2_F16").is_ok_and(|x| x.trim() == "1")
    || std::env::var("CHERRY_ATTN_PF_F16").is_ok_and(|x| matches!(x.trim(), "1" | "2" | "5"));
```

## 6. Selftest edits (`selftest.rs`)

### 6.1 Add `pf_pv16_case` (after `pf_pkfma_case`)
Mirrors pf_pkfma_case but runs arm=5 vs arm=1 and arm=5 vs arm=2, unconditionally when `f16_supported()` (no env gate). Uses `pf_run(..., 5, ...)`, `pf_run(..., 1, ...)`, `pf_run(..., 2, ...)`. For each comparison (5 vs 1, 5 vs 2): nonfinite==0, and for every r/g/hj:
- dm = |part5.m - part_other.m| ≤ 2e-2·scale
- dl = |part5.l - part_other.l| ≤ 8e-2·scale
- rel_l2 of acc ≤ 2e-2
scale = if kfix (none here) ... else 1.0. Also bias-degenerate guard (max_bias ≥ 0.05) for the CPU-ish check optional; keep for parity. Print `pv16 fmt {kf}/{vf} mismatches {bad}`.

### 6.2 Call sites
- fmt (1,1) block: after pkfma calls, add
  `fails += pf_pv16_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "pv16")?;`
  (and the src32/overflow? spec says fmt 1/1 and KVarN 16; keep minimal: one call per site)
- KVarN 16 block: after pkfma call, add
  `fails += pf_pv16_case(g, arena, &f, &pool_s, &tail_s, &bkv_s, false, None, "pv16")?;`

## 7. Verification commands

Build shader + val:
```
cd bespoke-infer/cores/cherry-inkling2-vulkan
glslc -O --target-env=vulkan1.3 -I engine/shaders engine/shaders/attn_pf.comp -o /tmp/attn_pf_pv16.spv
spirv-val --target-env vulkan1.3 /tmp/attn_pf_pv16.spv
```

Build:
```
cargo build --release
```

Shaderstats (cold cache, wave32, spec 7,7,7,7,5,0 and 16,16,7,7,5,0):
```
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats <probe> --shader /tmp/attn_pf_pv16.spv --push 160 --spec 7,7,7,7,5,0 --sg 32
MESA_SHADER_CACHE_DISABLE=1 RADV_DEBUG=shaderstats <probe> --shader /tmp/attn_pf_pv16.spv --push 160 --spec 16,16,7,7,5,0 --sg 32
```
Expected: 128 VGPR, 0 spills, LDS 11264 / 14336.

Selftest:
```
MESA_SHADER_CACHE_DISABLE=1 ./target/release/cherry-inkling2-vulkan selftest --filter attn_pf
```
Expected 0 FAIL; pv16 lines print `ok`.

ABBA (fresh process per arm, AUX_NO_REPLAY=1), 3 rounds A/B/B/A at 4096 & 8192:
```
AUX_NO_REPLAY=1 CHERRY_ATTN_PF_F16=0  ./target/release/cherry-inkling2-vulkan ...   # baseline arm
AUX_NO_REPLAY=1 CHERRY_ATTN_PF_F16=5  ./target/release/cherry-inkling2-vulkan ...   # candidate
```
Accept: attn_pf tag improves ≥ 2 ms at 4k, no other tag regresses > 1 ms.

KL (cmp_logits.py) vs pre-change binary, 4k and 32k: accept ≤ 1.15× baseline (expected ~1.0). Spec-check `--widths 0,1,2,3,4,7` short + 32k: 0 mismatches, spec=2 logits bit-identical.

## 8. Risks
- f16 `pa` holds ≤16 terms of pp·V (pp≤1, |V|≲6 → ≤96); no overflow, but subnormal pp for keys far below block max vanish (measured 6.94e-4, tested by selftest band).
- Wave32 only; wave64 twin unchanged.
- Verify path (spec==2) clamps 5→1, so verify stays on shipped arm-1 staging.