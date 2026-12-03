# Pass 3 Red-Team: CHERRY_ATTN_PF_F16=6 (INT8 QK + PV-f16)

Scope: uncommitted changes in attn_pf.comp, engine.rs, gpu.rs, selftest.rs vs plan_impl_pf_attn_i8qk_pv16.md. Red-team only; no code changes.

## 1. Shader (attn_pf.comp)

- LDS sizing matches plan: `Ki8[FP16==6 ? KB : 1][FP16==6 ? 36 : 1]`, `KSi8[...][4]`. Indices `Ki8[key][sl*9+e]` (max 34) and `KSi8[key][sl]` (0..3) in bounds. Extension `GL_EXT_integer_dot_product` present. `glslc` + `spirv-val` clean.
- Zero-scale guard present at both quant sites: `sc = mx > 0.0 ? mx/127.0 : 0.0`, stores gated by `sc > 0.0`/`kpos < khi`. Score `float(di)*(q8s*KSi8)` cannot produce NaN from a zero scale.
- Subgroup shuffle is uniform within each staging iteration (kv constant across workgroup for KB=16); shuffle runs before store gating (invalid keys contribute 0, cannot inject NaN).
- `dotPacked4x8EXT` int args => signed i8 interpretation; packing uses `& 255` two's-complement. CPU mirror m matches within ~1e-6, confirming signed agreement.
- PV path extended to `FP16 == 5u || FP16 == 6u`; QK pk-fmac condition stays `2u || 5u`. Arm 0/1/2/5 staging branches unchanged and ordered after the int8 branch.
- Total LDS for arm 6 ~19 KB (Ks/Vs 1x1, Ks16/Vs16 16x36, Ki8 16x36, KSi8 16x4, Tb, AKS/BKS/CVS) < 32 KB. Occupancy not measured (no shaderstats binary in env) — plan's 2 WG/CU gate unverified here.

## 2. Engine (engine.rs)

- `parse_attn_pf_f16`: `"6"` (and trimmed `" 6 "`) accepted; invalid tokens still map to 0. Unit tests pass.
- `attn_pf_f16_eff_word(6, 2) == 1` via `arm.min(1)`; `(6,0)==6`, `(6,1)==6`. Tests pass.
- Replay bits: `ARM_ATTN_PF_PV16` (bit 28) set when `pf_visit && spec != 2 && (arm==5 || arm==6)`; `ARM_ATTN_PF_I8QK` (bit 29) set when `pf_visit && spec != 2 && arm==6`. Matches plan. Comment updated (bit 27 free).

## 3. GPU (gpu.rs)

- `shaderFloat16` gate accepts `"6"`; error message updated. Matches plan.

## 4. Selftest (selftest.rs)

- `pf_ref` extended with `quant: bool`; `pf_i8_block_dot` mirror uses `f32::round` (half-away) matching GLSL `round()`. Verified by cpu-i8 dm ~1e-6.
- `pf_i8qk_case` added, guarded only by `f16_supported()` (no env gate), called in `(1,1)` and `nf==16` blocks. Zero-scale cases (`kfix=0.0`, `4096.0`) pass (finite partials).
- **MAJOR (false-failure):** strict case fails 85-94 mismatches. Breakdown:
  - vs arm5: dm up to 6.69e-2 (>2e-2), dl up to 1.16e-1 (>8e-2), rel_l2 up to 2.78e-2 (>2e-2). This is inherent int8-vs-f16 QK error, not a bug; bands are too tight for the quantization delta.
  - vs cpu-i8: m/l match tightly (dm ~1e-6, dl within 8e-2), but acc rel_l2 up to ~1.0e-3 (>2e-4). This is f16 PV roundoff, not quantization error — the mirror accumulates in f32 while the shader accumulates PV in f16.
- **MAJOR:** cpu-i8 acc band 2e-4 is unreachable while the mirror uses f32 acc; either model f16 PV in the mirror or loosen to ~2e-2 (matching pf_pv16).
- **MINOR:** cpu-i8 dm band uses `1e-2*max(|m|,1)` floor vs plan's `1e-2|m|`.
- **MINOR:** KVarN boundary fixtures (kb=112, 240) not exercised in `pf_i8qk_case`.
- **MINOR:** no `--filter attn_pf` branch exists (plan mentions it); consistent with `pf_pv16_case` precedent, so not a regression.

## Verdict

NO-GO for running the GPU gate as-is: gate 5 requires 0 FAIL but the strict `pf_i8qk_case` fails on band tightness (not implementation correctness). Recommended before GO: (a) model f16 PV accumulation in `pf_ref` or loosen cpu-i8 acc band to ~2e-2; (b) widen arm5-vs-arm6 bands to reflect int8 quantization error (or make relative to m). Implementation itself (shader, engine, gpu) is correct and compiles cleanly.<|end|><|start|>-final<|message|>Report written. Done.<|end|><|start|><|start|>assistant<|channel|>final<|message|>NO-GO. Report at scratch/rt3_pf_attn_i8qk_pv16.md. Key: implementation (shader/engine/gpu) correct and compiles; selftest strict case fails 85-94 mismatches due to overly tight bands (int8-vs-f16 QK error and f16 PV roundoff vs f32 mirror), not a bug. Zero-scale cases pass; cpu-i8 m/l match tightly. Fix bands before GPU gate. (Also: occupancy unverified—no shaderstats binary in env.)[^1^]<|end|><|start|>tool_call_begin|xml<|message|><rfl:parameter name="name">
report_issue