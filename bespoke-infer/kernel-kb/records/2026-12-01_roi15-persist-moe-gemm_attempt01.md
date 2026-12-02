---
task: ROI #15 PERSIST_MOE_GEMM — expert-stationary persistent MoE GEMM on cherry (gfx1030); prefill gate_up (gemm_mmq_gu_q8, IQ3_XXS fmt 9 + IQ2_XXS/XS/S fmt 6/7/8, canonical + SoA) and down (gemm_mmq_v5, NVFP4 fmt 11 + IQ4_NL fmt 10), TN=64 chunks, K=2304/1152
platform: gfx1030
stage: draft
state: unknown
action: Fork both shipped MoE prefill GEMM tiles into expert-stationary (row_tile, expert) workgroups that decode Wi/Ws once per K tile and reuse them across consecutive TN=64 token chunks; add moe_route_persist peitem/pecnt stats; strict CHERRY_MOE_PERSIST=0/1 replay bit 11.
compiled: yes (98/98 shaders glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val; cargo build --release)
correct: yes (after the g_wbase fix; bitwise exact vs the non-persist twin, KL 0.000000)
tolerance: 0 byte/bit diffs vs the non-persist twin (gate_up Q8_1 bytes; down f32 bits); KL 0.000000
latency_ms: +422 ms regression (2.38 s vs 1.99 s baseline; gu_persist 878.63 vs 652 ms, down_persist 509.38 vs 313 ms)
speedup_vs_baseline: 0.84x (regression)
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val (98/98); cargo build --release; cargo test --release -p bespoke-cherry-inkling2 (34/34); GPU: selftest --filter moe_persist 0 FAIL, paired 4096-token forward bit-diff + KL, AUX_PROF per-stage medians, RADV_DEBUG=shaderstats
verdict: rejected (reverted cleanly; CHERRY_MOE_PERSIST and bit 11 are absent from the shipped tree)
---

**Evidence (static only, 2026-12-01):** Both blueprints read before editing
(`plan_impl_roi15_persist.md`, `plan_impl_roi15_addendum.md`). The shipped gate_up path is
`gemm_mmq_gu_q8.comp` (fused SiTU + Q8_1, spec `[fmt,1,16,4,32,1,WSKIP,RAW=1,KO,XQ=1,SOA]`), not the
blueprint's v4 `gemm_mmq.comp`; the shipped down path is `gemm_mmq_v5.comp` (NVFP4 + IQ4_NL), so both are
forked. Static gates passed: 98/98 shaders compile + spirv-val, `cargo build --release`, and 34/34 unit
tests. No GPU command was run; correctness, shaderstats and timing remain unmeasured.

**Resource budget (design, not shaderstats):** No new LDS arrays: `Wi/Ws/Xi/Xs`, `RW/RMIS`, the IQ codebook
tables and both accumulators live in the same arrays as the shipped tiles. gate_up LDS stays at 29,696 B
(RN=4, RAW=1, BUF=2); down LDS stays at the shipped v5 footprint. Two static accumulators `g_acc0/g_acc1`
(`[8][4]` each) are required because two TN=64 chunks are in flight per K tile; the dot functions keep static
accumulator indices (v3.1 lesson: dynamic `g_acc[i][j]` spills). 2 barriers per 32-K step + 2 per 1-in-8
superblock commit (2.25/tile). Host buffers grow by 2 KiB (`peitem`/`pecnt`, 4 x 512 B).

**Why it should work:** Every output accumulates the same k0 sequence with the same weights/scales and a zero
between chunks; only the source of the decoded weight tile changes (one decode per K tile instead of one per
token chunk). At n=2048/top-8 of 128 there are ~2 chunks/expert, saving ~248 MiB per gate_up visit and
~182 MiB per down visit at the pinned formats (upper bound, balanced routing).

**When to apply:** Prefill-only, `CHERRY_MOE_PERSIST=1`, spec != 2; bit 11 keeps a toggled binary from replaying
a CB recorded under the other arm. Chunk tails with >2 chunks per expert benefit more; experts with 1 neither
gain nor lose weight traffic.

**When not to apply:** Decode / spec=2 verify, non-MoE layers, A256 TN128 tiles, or any card where shaderstats
shows >128 VGPR, spills or <2 WG/CU: drop the arm, do not drop the barriers or the accumulator split. Never
enable by default before the GPU selftest + full forward parity + p99/median timing gates pass.

**Re-test 2026-12-02 (supersedes the static-only Evidence above):** after fixing the persistent kernel's
`g_wbase` bookkeeping, the GPU run was bitwise exact against the non-persist twin (KL 0.000000), but
regressed end-to-end by **+422 ms** (2.38 s vs 1.99 s baseline): `gu_persist` 878.63 ms vs 652 ms,
`down_persist` 509.38 ms vs 313 ms. `RADV_DEBUG=shaderstats` showed **240-248 VGPRs**, i.e. one
workgroup per CU, caused by the two static accumulators (`g_acc0/g_acc1`) held live for the two
in-flight TN=64 chunks. The alternative single-accumulator form loses the register pressure but
still faces a 3-9 % expert load-imbalance straggler floor (routing gives ~2 chunks/expert at
n=2048/top-8 of 128, with a long tail), so the weight-traffic saving cannot pay for the lost
occupancy. The arm was reverted cleanly; no toggle, replay bit, shader or selftest remains.

**Why it failed:** this is occupancy-bound, not traffic-bound. Halving weight decode traffic does not
compensate for dropping from two resident workgroups per CU to one; the slowest expert's chunk chain
also sets the dispatch tail even with one accumulator.

**When not to apply:** do not retry expert-stationary persistence with dual accumulators on gfx1030.
Reopen only with measured <=128 VGPR, >=2 WG/CU and explicit straggler control; see
`../deadends.md` (2026-12-01, ROI #15 persistent MoE GEMM).
