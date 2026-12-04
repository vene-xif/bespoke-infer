# ACO packed-F16 probe (offline, 2026-11-28)

## Verdict

- `v_pk_fma_f16` **is reachable from plain GLSL** on gfx1030/RADV: use `fma()` on `f16vec2`, keep the accumulator in `f16vec2`, convert to `float` only once per `TK=16` tile.
- `v_dot2_f32_f16` **is not reachable from current GLSL/glslc/RADV**: the only producer is Valve's SPIR-V extension `OpFDot2MixAcc32VALVE` (2026). Mesa ACO has the backend case, but the installed toolchain rejects the opcode and RADV does not advertise the Vulkan extension. Do not spend the 15 minutes on this path.
- Use the `v_pk_fma_f16` route for the follow-up. It is worth a quick patch + ISA check.

## Exact GLSL to use in `gemm2.comp`

```glsl
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require

// Wt/Xt already staged as f16vec4 in LDS.
f16vec2 acc16 = f16vec2(0.0hf);
for (int t = 0; t < 16; ++t) {
   f16vec2 w2 = <staged Wt>.xy;   // or .zw for the second output lane
   f16vec2 x2 = <staged Xt>.xy;
   acc16 = fma(w2, x2, acc16);   // NOT w2*x2 + acc16
}
float acc = float(acc16.x) + float(acc16.y);
```

If the loop is unrolled, split `acc16` into 2–4 independent `f16vec2` accumulators and sum the halves at the end; ACO then has an ILP window instead of one 16-deep FMA dependency chain. Accumulating 16 products in half precision is safe for the usual quantized ranges (f16 max 65504); confirm with the quality/correctness oracle, since rounding differs from f32.

## Why this works (source evidence, Mesa `main`)

- Probe `glslc -O --target-env=vulkan1.3` (`/tmp/probe_fma.comp`): `fma(f16vec2, f16vec2, f16vec2)` produced `OpExtInst %v2half %1 Fma %35 %44 %85` plus one final `OpFConvert` per lane. `w*x+acc` with `float()` conversions (`probe_mul.comp`) produced `OpFConvert` x4 + `OpFMul` x2 + `OpFAdd` x2 — exactly the `v_cvt_f32_f16` + scalar FMA ACO output seen in L-020a5.
- `src/compiler/spirv/vtn_glsl450.c:172`: `GLSLstd450Fma` -> `nir_op_ffma_weak`; `src/compiler/nir/nir_opt_algebraic.py:421-423` rewrites `ffma_weak` -> `ffma` when the backend advertises `float_mul_add16 = has_ffma`.
- `src/amd/common/nir/ac_nir.c:47-50`: `float_mul_add16 = has_ffma` for gfx >= GFX8 (except GFX8's `prefers_split`); `src/amd/vulkan/radv_shader.c:64` adds `prefers_split` only when `key.split_fma` is set (off by default).
- `src/amd/vulkan/radv_shader.c:84-109,177`: `nir_lower_alu_width(vectorize_vec2_16bit)` returns width 2 for 16-bit ALU, so the packed `f16vec2` FMA survives to ACO.
- `src/amd/compiler/instruction_selection/aco_select_nir_alu.cpp:1896-1919`: `nir_op_ffma` with `def.bit_size == 16`, `num_components == 2`, `regClass() == v1` emits `bld.vop3p(aco_opcode::v_pk_fma_f16, ...)`. `src/amd/compiler/aco_opcodes.py:1222`: `v_pk_fma_f16` uses the gfx9 encoding inherited by gfx1030.

## `v_dot2_f32_f16` details (informational)

- `aco_opcodes.py:1242` defines `v_dot2_f32_f16` with gfx10 encoding `0x13`; `aco_select_nir_alu.cpp:2053-2069` emits it only for NIR `nir_op_f16dot2_fadd` (inputs `f16x2,f16x2`, accumulator `f32`).
- NIR opcode definition (`nir_opcodes.py:2051`) matches. The only SPIR-V producer in Mesa is `SpvOpFDot2MixAcc32VALVE` (`vtn_alu.c:1064-1072`): opcode **6916**, capability **6912** (`DotProductFloat16AccFloat32VALVE`), extension `SPV_VALVE_mixed_float_dot_product`, exposed in Vulkan by `VK_VALVE_shader_mixed_float_dot_product` / feature `shaderMixedFloatDotProductFloat16AccFloat32`.
- Installed toolchain is too old: `glslangValidator` 16.1 and SPIRV-Tools 2026.1 both fail with `Invalid opcode: 6916`; installed `GL_EXT_spirv_intrinsics` accepts only `id`/`set` qualifiers (no `extensions`/`capabilities`). Mesa `main` RADV sources show no advertising of the VALVE extension. Ordinary `dot(f16vec2, f16vec2)` yields a 16-bit result (`OpDot` result type must match operand components), not `f16dot2_fadd`.
- Revisit only after toolchain/RADV support lands; then a single `dot2acc(w2, x2, acc)` would replace the two packed FMAs and keep the accumulator in f32.

## Follow-up acceptance

Patch `gemm2.comp`, compile, inspect ACO ISA: expect `v_pk_fma_f16 > 0`, `v_cvt_f32_f16` per inner-step gone, correctness eval unchanged, then measure prefill/decode. No GPU work was done in this probe.
