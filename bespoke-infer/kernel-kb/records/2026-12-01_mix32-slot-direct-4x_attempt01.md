---
task: ROI #19 follow-up on cherry / gfx1030 - mix_b_32's 72-slice partial walk 4x unrolled with direct non-coherent F32 loads; mix_a_32 / mix_a_conv_32 emit 60 partial slots with one subgroupAdd per active slot and direct zero stores
platform: gfx1030
stage: refine
state: unknown
action: replace the scalar 72-slice ldf walk with four in-flight F32 buffer-reference loads per iteration while preserving ascending-k adds; delete float a[60], red[4][60] LDS and barrier() from both wave32 phase-1 shaders and write each slot straight from subgroupElect()
compiled: yes
correct: unknown
tolerance: bitwise (0 bit diffs) on y / conv_state / chist / all n*72*60 partials / dst in selftest --filter mix_a_conv_32 and row-count invariance in selftest --filter mix32 (GPU fixtures not run in this static-only task)
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 --scalar-block-layout on mix_a_32.comp / mix_a_conv_32.comp / mix_b_32.comp; cargo build --release --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/Cargo.toml; cargo test --manifest-path bespoke-infer/cores/cherry-inkling2-vulkan/engine/Cargo.toml --lib
verdict: inconclusive
---

**Evidence.** `mix_b_32.comp` now reads `F32(p.part + (o + k) * 4ul).v[0]` for four consecutive slices (plus the `t + 32` half for `t < 28`) and accumulates `s0 += a0; s0 += a1; s0 += a2; s0 += a3;` in ascending `k`; a scalar tail covers any non-multiple-of-4 slice count. `mix_a_32.comp` / `mix_a_conv_32.comp` loop over the same 45 Gram/query candidate slots as before (fewer are NS/NQ-active), call `subgroupAdd(v[s] * v[s2])` (or `v[s] * qv[qi]`) once per active slot, and store from `subgroupElect()`; inactive slots get a direct `0.0` store with no subgroup operation. The 60-slot `[row][72][60]` layout and push sizes (84 / 176 / 180 B) are unchanged. Static gates green: 3/3 shader compiles + spirv-val, release build 0 warnings, 31/31 lib tests.

**Why it works.** `pipe_w32` forces `requiredSubgroupSize = 32`, so a 32-thread workgroup has exactly one subgroup: the elected lane's value already is the old `red[0][slot]` sum. Removing 60 LDS words, one barrier and the 60-element private array cuts the phase-1 critical path without changing any operand order. The `ldf` helper was already a non-coherent `F32` reference; spelling the pointer arithmetic directly makes the access explicit and exposes four independent addresses to the scheduler. The 72-slice walk still adds in ascending `k`, which is the row-count-invariance contract between n=1 decode and n=2..8 verify.

**When to apply.** `CHERRY_MIX32=1` (still strict opt-in, default 0) on gfx1030 wave32 decode/verify with D = 2304. Both active-set and slot values are unchanged, so the existing `mix_a_conv_32` / `mix32` selftest filters remain the correctness gate.

**When not to apply.** Wave64 pipelines or any device that cannot force 32-lane subgroups: with more than one subgroup per workgroup the direct elected-lane store would race instead of folding. No default flip or GPU binary was run here; keep the opt-in until the owner's paired A/B, selftest filters and spec-check pass on card.
