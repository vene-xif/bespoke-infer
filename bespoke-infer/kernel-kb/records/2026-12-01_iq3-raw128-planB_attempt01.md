---
task: Prefill MoE IQ3_XXS gate_up GEMM on cherry/gfx1030 - 128-K (4-grid-group) raw superblock staging, RAWCS=2 at gemm_mmq.comp constant_id 11, strict opt-in CHERRY_IQ3_RAW128
platform: gfx1030
stage: refine
state: unknown
action: replace the shipped 98-B/256-K raw record with a 52-B/128-K aligned-dword record (SG[32]+SM4[16] packed sign tables, no RMIS), committed every 96 K and prefetched every 128 K, host appends spec word 11 only at the gate_up call
compiled: yes
correct: unknown
tolerance: selftest bit-exact (to_bits) vs the shipped IQ3 RAW=1 v4 twin for both sb parities, both 128-K halves, ib4=0..3 and both h halves; canonical vs SoA bit-exact
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq.comp + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release -p cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2; owner pending RADV_DEBUG=shaderstats + selftest + quiet-card ABBA
verdict: inconclusive
---

**Evidence:** Static-only implementation on clean HEAD 8c859fa. Declared LDS arithmetic: RW 12,800 -> 6,656 B, SM 1,024 -> 192 B (SG[32]+SM4[16]), RMIS 512 -> 0 B; projected shaderstats 21,184 B (21,248 B at a 256-B granule) vs 28,672 B shipped, 3 WGs/CU at 168 VGPR. RPS 13 -> 7 private words/thread. No GPU binary was run in this task.
**Static gates (2026-12-01):** `glslc -O --target-env=vulkan1.3 -Ishaders shaders/gemm_mmq.comp` + `spirv-val --target-env vulkan1.3 --scalar-block-layout` PASS; `cargo build --release -p cherry-inkling2-vulkan` 0 warnings; `cargo test --release -p bespoke-cherry-inkling2` 34/34 PASS. No GPU binary was run; LDS/VGPR/wall remain owner-pending.

**Why it worked or failed:** Plan B (128-K) dominates the rejected 64-K Plan A on commits (2 vs 4 per 256-K), 4-tile vs 1-tile prefetch, VMEM loads (<=28 vs 52 prescribed b32h loads) and barriers/step (1.50 vs 2.00) at only +1,728 B LDS; allocation is bit-identical because the same 8 grid bytes / 4 aux bytes per 32-value group are staged in canonical byte order. Correctness gates are still owner-pending, so no speed claim is made.

**When to apply:** gfx1030 MoE IQ3_XXS gate_up prefill with K a multiple of 256, RN=4, RAW=1, XQ=1, canonical or SoA weights, CHERRY_IQ3_RAW128=1; replay bit 11 isolates the arm.

**When not to apply:** decode, spec=2 verify, fmt != 9, RN != 4, RAW=0 (A256), and any bundle that has not passed the static + selftest + shaderstats + quiet-card ABBA ladder. Never append spec word 11 with value 1 (unimplemented Plan A).
