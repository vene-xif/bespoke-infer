# Read-Only Blueprint (Zero GPU): Per-Tile `max_abs` Prescaled `v_pk_fmac_f16` in `gemm2.comp`

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/`.
- Read `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp` **read-only**.
- Write ONLY one new ready-to-execute blueprint:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-gemm2-prescaled-vpkfma.md`

## Context
In `L-020a5b` (`fa6f50c`), MoE `gemm2.comp` with `f16vec2` `v_pk_fmac_f16` inner-tile accumulation cut 32k prefill by **−17.8% (`58.5s → 48.1s`)** and 131k prefill by **−13.9% (`338.5s → 291.3s`)**, but overflowed FP16 (`> 65,504`) to NaN because `Xt` activations (and/or `Wt` weights) had large magnitudes.

## Design Requirements
1. Design a minimal, low-overhead **per-K-tile (or per-token-in-tile) `max_abs` prescaling** when staging `Xt16` (and check `Wt16` max magnitude for `IQ3_XXS`!) into `shared f16vec4`:
   - E.g. compute `x_scale = max(max_abs(Xt_tile), 1e-6) / 64.0` (or per-token `x_sc[TN]` in LDS, 128–256 B) during the cooperative X-load before the existing `barrier()` — **zero extra barriers!**
   - Store `float16_t(x / x_sc)` into `Xt16` so every element is guaranteed bounded (`|x'| <= 64`, product `|w' * x'|` guaranteed far below `65,504` over `TK=16` steps!).
   - On the once-per-`TK` flush to FP32 `acc[i][j]`, rescale by `x_sc[tok]` (`acc[i][j] += (float(acc16.x) + float(acc16.y)) * x_sc[tok]`).
2. Check if `Wt` (from `IQ3_XXS` / `Q6_K` / `Q8_0`) can ever overflow FP16 itself, and if a single `w_sc` (or per-row `w_sc[TM]`) is needed too.
3. Verify exact LDS / register / ALU overhead (should be <1% vs the 14–18% `v_pk_fmac_f16` gain!) and list the exact `selftest` + `short`/`deep32768` KL (`nonfinite == 0`) + 32k/131k prefill A/B gates.

Return a concise 5-line summary of the design.
