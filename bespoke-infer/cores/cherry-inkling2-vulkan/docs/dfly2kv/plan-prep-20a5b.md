# Parallel Prep: Exact Blueprint for L-020a5b (`v_pk_fma_f16` in `gemm2.comp`)

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-worker` is running `L-020b`).
- Read `bespoke-infer/cores/cherry-inkling2-vulkan/engine/shaders/gemm2.comp` and `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/note-aco-vdot2-f32-f16.md` **read-only**.
- Write ONLY one new scratch plan:
  `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-stage20a5b-gemm2-vpkfma.md`

## Plan Requirements
1. **Scope**: `gemm2.comp` ONLY (leave `attn_pf.comp` FP16 default OFF so all `attn_pf` selftests stay 100% green).
2. **Exact inner-loop change in `gemm2.comp` (`FP16 == 1u`)**:
   - Inspect current `FP16 == 1u` LDS layout (`Wt16`/`Xt16`) in `gemm2.comp` (added in `eb6e5ea`).
   - Replace the scalar `float(w.x)*float(x.x)` inner loop with `f16vec2 acc16[RM][RN]` initialized to `f16vec2(0.0)` each `TK` step, accumulating `acc16[i][j] = fma(w2[i], x2[j], acc16[i][j])` across the `TK/2` pairs, then flushing `acc[i][j] += float(acc16[i][j].x) + float(acc16[i][j].y)` once per `TK` tile (note VGPR check: `f16vec2[RM][RN]` uses the same 32-bit VGPR count as `float[RM][RN]` — verify if splitting into two sub-tiles or keeping `RM×RN` fits VGPR budget without spilling!).
   - Also note: check whether any `gemm2` call site has un-normalized large inputs (e.g., `down_proj` or `lm_head` or `vit`) where `f16` product could approach `65504`, and ensure `short` + `deep32768` KL + `selftest` + vision `6/6` explicitly verify zero NaN/Inf and negligible KL!
3. **Gates**:
   - `RADV_DEBUG=shaders` ISA check: confirm `v_pk_fma_f16 > 0` in `gemm2`!
   - `selftest` (0 FAIL) + vision `6/6` ok.
   - `short` + `deep32768 --chunk 512 --stride 8` KL vs `CHERRY_GEMM2_F16=0` (verify `nonfinite == 0`, Δmean KL ≤ 5e-4, top-1 preserved).
   - 32k & 131k prefill wall-time A/B (`CHERRY_GEMM2_F16=0` vs `1`).
   - If ISA + KL + ≥10% prefill speedup + selftest + vision 6/6 all PASS → flip `CHERRY_GEMM2_F16` default **ON** in `engine.rs`!
