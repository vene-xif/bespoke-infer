# Parallel Prep: L-020b Sweep Orchestrator + L-020a5 Packed-FP16 Implementation Spec (Zero GPU)

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cherry-inkling2-vulkan`, run `cargo`, run `git commit`/`git add`, or edit any files in `engine/` or `src/` (`omp-worker` is actively finishing `L-020a3`).
- You MAY read `engine/shaders/gemm2.comp`, `engine/shaders/attn_pf.comp`, `engine/src/gpu.rs`, `engine/build.rs`, and `tools/*` read-only, and you MAY run `glslc --version` or compile a tiny scratch `.comp` in `/tmp` with `glslc` to verify Vulkan 1.3 + `GL_EXT_shader_explicit_arithmetic_types_float16` support.
- Only write:
  1. `bespoke-infer/cores/cherry-inkling2-vulkan/tools/l020b_sweep.py` (new)
  2. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-stage20a5-rdna2-fp16.md` (new)

## Task 1: Resumable `L-020b` AutoQuant Sweep Driver (`tools/l020b_sweep.py`)
Write a clean, resumable Python orchestrator wrapping `tools/kv_autoquant.py` and `tools/kv_knapsack.py` with `--dry-run`, `--phase uniform|sens|solve|finalists|all`, `--record <jsonl>`, `--tokens-short`, `--tokens-deep`, `--ref-short`, `--ref-deep`, `--seal-lag` (optional):
1. **Resumability**: reads existing `--record` JSONL and skips any `(name, tokens)` already completed.
2. **Phase `uniform`**: runs uniform baselines (`kvarn8`, `q8_0`, `kvarn6`, `q6_0`, `kvarn5`, `q5_0`, `kvarn4`, `q4_0` with `swa=q8_0`, PLUS `swa=bf16` uniform anchors) on `--tokens-short` and `bench` 32k/131k speed.
3. **Phase `sens`**: runs 1-slot-side sensitivity sweep (`sens2.s<0..7><k|v>.<fmt>` + `sens2.swa<k|v>.<fmt>`) for all candidate formats (`kvarn8`, `q8_0`, `kvarn6`, `q6_0`, `kvarn5`, `q5_0`, `kvarn4`, `q4_0`; SWA only `q8_0`, `bf16` — note `bf16` is zero-KL baseline).
4. **Phase `solve`**: invokes `kv_knapsack.py` (tail-aware objective, `swa=bf16` vs `swa=q8_0`, block-only vs KVarN-enabled Pareto union, 3D Pareto frontier) and prints the top candidate recipes + `--neighbors` greedy refinement specs.
5. **Phase `finalists`**: runs top shortlisted recipes on `--tokens-short`, `--tokens-deep --stride 8`, and `bench` (32k/131k), then prints the `--summary` multi-domain table + guardrail status.
6. Verify with `python3 -m py_compile` and `python3 bespoke-infer/cores/cherry-inkling2-vulkan/tools/l020b_sweep.py --dry-run --phase all`.

## Task 2: Exact `L-020a5` Packed-FP16 Implementation Spec (`plan-stage20a5-rdna2-fp16.md`)
Read (read-only) `engine/build.rs`, `engine/src/gpu.rs`, `engine/shaders/gemm2.comp`, and `engine/shaders/attn_pf.comp`, and verify `glslc` flags on this machine (`glslc --version` + compiling a 10-line `f16vec2` test shader to `/tmp/test_f16.spv`, then removing `/tmp/test_f16.*`).
Write a concrete, ready-to-execute plan at `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-stage20a5-rdna2-fp16.md` covering:
1. Exact `build.rs` `glslc` flags needed for `GL_EXT_shader_explicit_arithmetic_types_float16` (and whether `storageBuffer16BitAccess` / `shaderFloat16` is already enabled or needs adding in `gpu.rs` Vulkan 1.2 features).
2. Exact `gemm2.comp` `FP16=0|1` specialization constant design:
   - `shared f16vec2 Wt16[TK/2][TM]` / `Xt16[TK/2][TN]` (or `f16vec4` / bank-conflict-free layout matching `gemm2`'s exact `TX`/`TY`/`RM`/`RN` indexing!) — halving LDS storage & read bandwidth, keeping `float acc[RM][RN]` in FP32.
   - Exact GLSL inner loop that ACO compiles to `v_dot2_f32_f16` or `v_pk_fma_f16` (note: check `RADV_DEBUG=shaders` verification command in the plan!).
   - Env toggle `CHERRY_GEMM2_F16=0|1` (default 0 until KL + speed gates pass).
3. Exact `attn_pf.comp` `FP16=0|1` design (how `Q`/`K`/`V` tiles are staged in `f16vec2` while keeping softmax `m`/`l` and `O` accumulators in FP32, and preserving KVarN / block-32 compatibility).
4. Exact verification & A/B benchmark gates (`selftest`, `RADV_DEBUG=shaders` ISA check, `short` + `deep32768 --stride 8` KL vs `FP16=0`, `forward --chunk 512` 32k & 131k prefill wall time A/B, and `vit` vision encode `6/6` check).

Return a concise summary of both deliverables and the `--dry-run` / `glslc` check results.
