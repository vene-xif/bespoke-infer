# Pass 3 Red-Team: CHERRY_ATTN_PF_F16=5 (PV-f16) — attn_pf.comp / engine.rs / gpu.rs / selftest.rs

Scope verified against plan_impl_pf_attn_pv16.md. Shader compiles (`glslc`+`spirv-val` exit 0), engine unit tests pass (2/2), kv selftest pv16 sites pass (fmt 1/1 and KVarN 16, mismatches 0).

## Verified

1. attn_pf.comp: QK path untouched — `FP16 == 2u || FP16 == 5u` routes q16 staging (PKFMA_QSCALE) and score dot (v_pk_fmac_f16) identically to arm 2; `FP16 != 0u` PV branches preserved for arms 1/2; arm 5 adds block-local `f16vec4 pa[8]` accumulation promoted via `acc[e] += vec4(pa[e])` after online-softmax rescale (`corr` applied to acc/l, m=m_blk). Staging writes Ks16/Vs16 under `FP16 != 0u` (sized KB for 5 → no OOB); f32 Ks/Vs (sized 1) only written under `FP16 == 0u`. Barriers unchanged, no new subgroup ops.
2. engine.rs: strict parse accepts 0/1/2/5 (unknown→0), `attn_pf_f16_eff_word(5,2)==1`, `==5` otherwise; `ARM_ATTN_PF_PV16 = 1<<28` set in `arms_for` under `pf_visit && spec != 2 && attn_pf_f16()==5`; dispatch uses `attn_pf_f16_eff(k.spec)` (passes 5 through). Unit tests pass.
3. gpu.rs: `shaderFloat16` gate accepts `1|2|5`.
4. selftest.rs: `pf_pv16_case` runs arm5 vs arm1 and arm5 vs arm2, gated only on `f16_supported()` (no env gate), at fmt (1,1) and KVarN 16 sites; thresholds dm≤2e-2·scale, dl≤8e-2·scale, rel_l2≤2e-2; passed (0 mismatches).

## Findings

- MAJOR: `pf_pv16_case` oracle is non-discriminating for the new path. It compares arm5 to arm1/arm2 but never to the CPU f32 reference (`cpu` is computed only for the max_bias degenerate guard). If the `FP16 == 5u` PV branch were deleted, arm5 falls through to the arm-1 f16-staging PV path and would be bit-identical to arm1, passing with dm=0. The test therefore cannot detect removal of the core change. Recommend adding an arm5-vs-CPU comparison or asserting a nonzero arm5/arm1 difference bound.
- MINOR: `pf_case` (legacy gate) breaks (4/3/1 mismatches) under `CHERRY_ATTN_PF_F16=5` because it pins `attn_pf_f16_eff(0).min(1)` → arm1 instead of arm0; expected, not a regression. Default-env (0) verification remains the plan's intended invocation.
- MINOR: `cpu = pf_ref(f, &five, src32)` is computed but only `.max_bias` used; dead-ish computation. No functional impact.
- MINOR: bit 28 verified free among ARM_ constants; replay tuple stores full u32 arms. OK.

No BLOCKERs. Shader/SPIR-V valid, unit tests pass, pv16 selftest passes on both required sites.

## Verdict: GO

Proceed with GPU ABBA / KL / spec-check gate. Strengthen pv16 oracle (arm5-vs-CPU or nonzero-difference assertion) before final sign-off.
