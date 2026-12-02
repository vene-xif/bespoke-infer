---
task: cherry-inkling2 dense Q8_0 prefill GEMM (gemm_mmq_v5) on gfx1030, K=2304 q/k/v/gate and K=3072 o, RN=8/TN=128, RM=4/TM=64, TK=64, KS>=1; Wave D: keep X in registers by transposing canonical Q8_1 xq blocks into 144-B XQ2 records.
platform: gfx1030
stage: draft
state: unknown (LDS/X-traffic hypothesis; no GPU profile or shaderstats in this pass)
action: Add `xq2_transpose.comp` producer + REGX specialization (constant_id 12) with a 120-B push and boot-fixed XQ2 arena; wire strict opt-in `CHERRY_DENSE_Q8_REGX` behind replay bit 24, spec==2/decode excluded; extend `selftest --filter gemm_mmq` with bit-exact twin, poison, layout oracle, tail buckets and zero-guard.
compiled: yes (99/99 .comp files glslc -O --target-env=vulkan1.3 -Iengine/shaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cargo build --release --bin cherry-inkling2-vulkan, 0 warnings)
correct: unknown (CPU-side ABI/layout oracles + unit tests pass; on-device selftest/spec-check are the owner's gate)
tolerance: 0 bit diffs (to_bits) between REGX=1 and REGX=0 v5 twins on the same xq bytes; 0 byte diffs for the canonical xq before/after the producer; 0 word diffs in the independent XQ2 layout oracle; 0 nonfinite
latency_ms: unknown (no GPU benchmark run; plan projection -20 ms over a ~293 ms five-wall baseline)
speedup_vs_baseline: unknown
verifier: glslc + spirv-val on 99 shaders; spirv-dis OpSDot count 2304 in both REGX=0 and REGX=1 specialization dumps; cargo build --release --bin cherry-inkling2-vulkan; cargo test --release -p bespoke-cherry-inkling2 (36 passed); GPU gates pending: `selftest --filter gemm_mmq` (K=2304 + K=3072, poison, layout over 32/80/128, tail), `spec-check --widths 0,1,3,7`, RADV_DEBUG=shaderstats, paired AUX_NO_REPLAY=1 ABBA at chunk 2048/512
verdict: inconclusive (shipped default 0 = HEAD; opt-in only; no GPU result claimed)
---

**Evidence (static, 2026-12-02; Pass 3 fixes applied):** all 99 shaders compile and validate; the
release build is warning-free and 36/36 unit tests pass, including the `gpu::push_layout` ABI test
and the new `regx_route_tests::prefill_o_k3072_reaches_gemm_inner` proof. The v5 SPIR-V contains
exactly 2,304 `OpSDot` both with the default specialization and with `REGX=1` forced in a GPU-less
`spirv-opt --set-spec-const-default-value` dump, so the register-X path does not scalarize or drop
any dot. `Xi`/`Xs` are declared `REGX_ON ? 1 : ...` and `stage_x_q` returns before writing them,
and every dot-side X read (initial load included) goes through `XIP`/`xrec`, so the LDS reduction
is structural. The producer is a 28-B push, grid `(ceil(ceil(n/4)/32), K/32, 1)`: 256 threads
write 32 records, one active wave per 128-B XD plane. The boot-fixed arena is
`3*(NMAX/4)*(D/32)*144 + (NMAX/4)*(3072/32)*144 + 64 = 23,003,200 B` (plan §4.1), zero-filled once
by `vkCmdFillBuffer` on the first transpose.

**Implementation corrections (rt3 Pass 3):** the initial implementation overallocated the arena 4x
(92,012,608 B) by counting 2048 tokens instead of 512 four-token groups per plane; rt3 M1 restored
the plan's 23,003,200 B. The producer's per-token canonical stride was `40` instead of `p.blocks*40`
(rt3 B1), reading four different blocks instead of four tokens; and `LOAD_XV`'s initial X load read
the degenerate `Xi[1][1][1]` while only the advance path used `xrec` (rt3 B2). Both are fixed: every
dot-side X read goes through `XIP`. The plan's producer grid `(ceil(n/4), K/32, 8)` with 256 threads
and one active lane would launch ~295k workgroups for a 2048-token pass; 32 token groups per
workgroup keeps the record layout and coalescing while making the launch count ~9.2k. Hoisted-path
barrier ordering is documented and debug-asserted (rt3 M3), the layout oracle now covers n=32/80/128
(rt3 M4), and a unit test proves prefill `o` K=3072 reaches `gemm_inner` through mmv_l.

**Why it should work:** the weight staging, the eight `dotPacked4x8EXT` steps per 32-K block and
the accumulation order are untouched; only X's source changes, from two LDS planes to eight
`uvec4` registers preloaded from the XQ2 record. The producer writes the same canonical q words and
dx that `stage_x_q` used, just transposed per 4-token group, so the integer dot operands should be
bit-identical. Removing 18 KiB of LDS per workgroup should take the recipe from 2 WGs/CU to the
3 WGs/CU occupancy target (144 VGPR after align16), if the extra 32-36 VGPR fit under the 160 cap.

**When to apply:** only after the owner's GPU gate: REGX LDS <= 9,248 B, VGPR <= 160, 0 spills /
0 scratch, >=6 subgroups, control unchanged (128 VGPR / 27,648 B LDS / 0/0/0), selftest
`gemm_mmq` 0 FAIL including poison + layout + K=3072, `spec-check --widths 0,1,3,7` 0 mismatches
with spec==2 bit-identical to the pre-change binary, and a fresh-process ABBA median win >=10 ms
with no k/v regression at both chunk sizes. Then consider flipping the default.

**When not to apply:** spec==2, decode, wave64, MoE, TK32/RN4 opt-outs, or any build where the
global XQ2 loads expose L1/L2 latency and cancel the occupancy gain. The 160-B push / debug
probes, the deferred DUAL accumulator (bit 26, prior ROI #15: 240-248 VGPR), and full-model GPU
benchmarks are out of scope here. No traffic-model row is filed: VGPR, LDS, ms and KL are GPU
measurements, not static conclusions.
