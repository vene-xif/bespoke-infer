---
task: gfx1030 ungrouped MoE gate_up mat-vec, k=2304, 2*1152 gate/up rows per expert, 8 routed pairs; fuse SiTU epilogue into mmv6
platform: gfx1030
stage: refine
state: unknown
action: split each wave64 subgroup's low/high 32 lanes between the paired gate row r and up row ff+r, exchange the f32 dot with subgroupShuffleXor(acc, 32), apply the shared situ_act math and write b.act directly
compiled: yes
correct: unknown
tolerance: fused vs unfused mmv6+situ must match bit-for-bit (f32 to_bits); GPU selftest not run in this worker
latency_ms: unknown
speedup_vs_baseline: unknown
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val on situ.comp and mmv6.comp (SITU=0/1); cargo test --lib; cargo build --release; static row-coverage enumeration (ff=1152, RPW 8/16/32, waves 1/2/4/8); GPU case `selftest --filter situ_fuse` PENDING coordinator
verdict: inconclusive
---

**Evidence.** Shader compile + SPIR-V validation pass for both specialization values. `cargo test --lib` 7/7, release
build clean. Static enumeration shows the fused mapping covers every gate row r and up row ff+r exactly once for
all RPW/wave combinations used by the model, with the XOR-32 partner always on the same row index and the opposite
half. Push constants grow 104 -> 112 B (beta/lb appended after tabs; under the 128 B Vulkan minimum); LDS is
unchanged; grid is unchanged. One extra `subgroupShuffleXor` per thread replaces one whole dispatch and the gu
buffer round trip. No GPU binary was run in this worker (:8088 is live).

**Why it should work.** The earlier dead-end (2026-11-23, gfx803) fused SiTU into the *down* mat-vec's x staging,
where ~72 down workgroups per pair each recomputed tanh/exp over the whole 1152 row. Here each (pair, element)
gets exactly one transcendental evaluation, at the same point in the dataflow as the situ stage: the two halves
of a wave compute gate and up dots for the same r, swap one f32 value, then apply the identical `situ_act`
function extracted to `situ.glsl`. Weight bytes, per-row reduction order, grid and activations are unchanged.

**When to apply.** Ungrouped mmv6 MoE gate_up on wave64 hardware, when the tuner actually picks mmv6; default on
with `CHERRY_NO_SITU_FUSE=1` opt-out for A/B in one binary. gemm_moe (prefill) and mmv7_moe (grouped decode) stay on
the separate situ stage.

**When not to apply.** Non-wave64 subgroups (`subgroupShuffleXor(acc, 32)` needs a >=64 lane subgroup); the engine
and selftest gate on `Gpu::wave64`. Do not use this to fuse into the down projection - see the dead-end above.

GPU correctness and speed remain PENDING: the coordinator owns the live service and must run
`--filter situ_fuse` plus decode/prefill A/B before adopting/rejecting.
