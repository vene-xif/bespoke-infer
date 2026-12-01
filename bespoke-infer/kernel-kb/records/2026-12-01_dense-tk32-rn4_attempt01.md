---
task: Prefill dense GEMM on cherry/gfx1030 - CHERRY_DENSE_TK32 (gemm_mmq_v5 constant_id 4 = 32) and CHERRY_DENSE_RN4 (constant_id 3 = 4, host grid y = n.div_ceil(rn*16)), fmt 2/3/5 and composable with fmt 4
platform: gfx1030
stage: refine
state: unknown
action: force TK=32 when K and the split-K slice are divisible by 32, set RN=4/TN=64 for dense v5, and mirror the tile width in both the engine grid and selftest fixtures
compiled: yes
correct: unknown
tolerance: selftest bit-exact (to_bits) for each dense v5 tile vs the TK64/RN8 control; rel L2 <= 1e-2 and 0 nonfinite vs gemm2
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq_v5.comp + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release -p cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2; owner pending RADV_DEBUG=shaderstats + selftest TK/RN matrix + quiet-card ABBA
verdict: inconclusive
---

**Evidence:** Static-only implementation on clean HEAD 8c859fa. TK=32 keeps NK=1/K4=8 and visits the same two 32-value blocks in the same order; RN=4 keeps the same per-token dot order and removes `dots_jg(b,1)`. Declared-array LDS projections: TK32/RN8 <=16,384 B, TK64/RN4 <=21,333 B, TK32/RN4 <=16,384 B (4/3/4 WGs/CU); no shader buffer change. Critical paired edit: engine.rs grid.y and selftest grid.y both follow `rn*16`, otherwise half the tokens are dropped. No GPU binary was run here.
**Static gates (2026-12-01):** `glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq_v5.comp` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` PASS; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` 34/34 PASS. The selftest now dispatches the 2x2 TK/RN matrix and gates `diffs == 0`; card verification is owner-pending.

**Why it worked or failed:** The levers only change per-workgroup tiling; the per-32-value flush points and the accumulation order are unchanged, so bit-exactness is expected but not yet proven on card. TK32 is not prefill-only (AUX_PF_FAM=dense n=2..8 also uses gemm_inner), so every sweep must set AUX_NO_REPLAY=1; replay bits 12/13 fence the key.

**When to apply:** gfx1030 dense prefill with fmt 2/3/5 (and fmt 4 only with CHERRY_MMQ_Q5K=1) at K/split-K divisible by 32, CHERRY_DENSE_TK32=1 and/or CHERRY_DENSE_RN4=1; A256 and MoE dispatch stay untouched.

**When not to apply:** when K or the split slice is not divisible by 32 (toggle is a no-op with a one-time warning), MoE/A256 paths, decode, or any bundle without a passing selftest/shaderstats/ABBA gate. Do not create CHERRY_DENSE_A256 or touch mmq_a256().
