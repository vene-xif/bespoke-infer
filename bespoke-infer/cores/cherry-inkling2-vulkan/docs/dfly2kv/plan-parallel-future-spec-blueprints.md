# Parallel Future Blueprints (Read-Only): Adaptive Draft Length W + DFlash 2 Architecture Plan

## Strict Isolation Rules
- **DO NOT touch the GPU**, run `cargo`, run `git`, or edit ANY files inside `/home/vene/Projects/Bespoke-inkling/` (`omp-worker` is actively executing `L-020a4`).
- Read repo files (`engine/src/dspark.rs`, `src/serve.rs`, `src/main.rs`) **read-only**.
- Write ONLY these two new parked scratch blueprints:
  1. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-future-adaptive-draft-w.md`
  2. `/home/vene/.gemini/antigravity-cli/brain/62ea1b39-9a60-45f1-93f4-e6fa902315a4/scratch/plan-future-dflash2.md`

## Deliverable 1: `plan-future-adaptive-draft-w.md` (Parked — Lossless MoE Adaptive Draft Stopping)
Read `engine/src/dspark.rs` and `src/serve.rs` around `spec_round` / `spec_draft_round`.
Design the exact, minimal, 100% lossless implementation of MoE cost-aware adaptive draft length `W` (EVICT `2605.00342` / Cascade `2506.20675` / AdaSD `2512.11280`):
- How to compute per-draft-step confidence (`max_prob` or entropy of the drafter's softmax/top-k logits) with zero extra GPU readback (or tiny top-k readback already done in `dspark.rs`).
- Exact stopping rule comparing expected accepted tokens against our profiled RX 6900 XT MoE verify cost curve (`n=1` ~14 ms, `n=2` ~19 ms, `n=3` ~24 ms, `n=4` ~28 ms).
- Env toggle `CHERRY_SPEC_ADAPT=<threshold>` (default off until A/B-proven on `spec-mt` + `spec-check` with 0 mismatches).

## Deliverable 2: `plan-future-dflash2.md` (Parked — `incoai/Inkling-2-Mini-DFlash2` Integration Blueprint)
Read `engine/src/dspark.rs` and `engine/src/engine.rs` around `tap_slots` / visit capture (`[5, 23, 41, 48]`) and `spec_attach`.
Outline the exact 3-stage blueprint for integrating `incoai/Inkling-2-Mini-DFlash2` (5-layer Qwen3 non-causal block-diffusion drafter, `block_size=8`, `sliding_window=2048` = 40 MiB fixed KV, `944 MiB` BF16 / `~500 MiB` Q8_0, 2-tap dynamic conv `conv_kernel_size=2, conv_group_size=16`, rank-256 `top_k=16` candidate path selector, `final_logit_softcapping=30.0`, reusing target `embed_tokens` + `lm_head` + existing visit-capture hooks):
1. Stage 1: `safetensors` → Q8_0/Q6_K GGUF converter.
2. Stage 2: 5-layer non-causal SWA + target-feature KV injection + 2-tap dynamic conv shader.
3. Stage 3: Rank-256 `top_k=16` path selector + `n=8` verify loop (plus optional `block_size=6` knob for chat on RX 6900 XT).

Return a concise summary of both blueprints.
