---
task: Inkling-2 router for n=1..8; single-dispatch F32 GEMV over 128x2304 + exact top-8 sigmoid/bias + unique-expert dedup worklist (items/items_dn/list, rdone reset)
platform: gfx1030 (cherry, RX 6900 XT, RADV NAVI21)
stage: draft
state: sync-bound (inferred from n-scaling: the extra cost grows ~linearly with rows; no profiler trace taken)
action: built engine/shaders/router_fused_dedup.comp from router_fused.comp + router.comp + router_dedup.comp, added the missing row >= m_exp / y / z guards and a valid-workgroup relay target, and replaced the closing WG's O(128) per-expert rank scan with subgroupMax + ballot exact top-8
compiled: yes
correct: yes
tolerance: bit-identical float bits for logits and routing weights, exact uint ids, exact dedup tables (memcmp / CPU coverage checks); no numeric tolerance needed
latency_ms: cold rotating 288 MB weight pool, medians of 256 dispatches after 32 warm-ups: mmv+router n=1/4/8 = 0.0280/0.0429/0.0616 ms; fused = 0.0329/0.0562/0.0813 ms
speedup_vs_baseline: 0.852x / 0.764x / 0.758x (negative); fastest-decile cross-check 0.79x / 0.68x / 0.64x
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; cc -O2 /tmp/router_fd_test.c -lvulkan -lm; /tmp/router_fd_test diff; /tmp/router_fd_test bench
verdict: rejected for deployment (correct one-dispatch shader, but slower than the two-dispatch mmv+router chain; no .rs file or existing shader changed)
---

## Evidence

- `glslc -O --target-env=vulkan1.3` + `spirv-val` clean; push constants 120 B (11 u64 + 5 u32 + 3 f32), under the 128 B floor.
- 36 differential cases (n=1/2/4/8 x maxr=2/4/8 x 3 seeds, including forced ties and NaN/Inf logits): logits 0/17,280 bit-different (max |d| = 0), routed ids 0/36 rows-different, weights 0/1,080 bit-different; dedup table coverage/headers/sentinels and `rdone == 0` verified in every case. Four over-sized-grid cases (grid=(132,2,2)) also bit-identical — the audit finding's guard and `last_wg = min(gl_NumWorkGroups.x, m_exp) - 1` hold.
- Cold timing, 256 rotating copies of the 1,179,648 B F32 weight tensor (288 MB, > 128 MB Infinity Cache), alternating arm order and separate weight copies per arm, GPU timestamp queries, 32 warm-up + 256 measured per n:

| n | mmv+router median | fused median | speedup | mmv p10 | fused p10 |
|---:|---:|---:|---:|---:|---:|
| 1 | 28.04 us | 32.92 us | 0.852x | 18.76 | 23.72 |
| 4 | 42.92 us | 56.20 us | 0.764x | 22.72 | 33.52 |
| 8 | 61.60 us | 81.28 us | 0.758x | 35.52 | 55.60 |

Two fresh runs agreed within ~1 us on every median (logs `/tmp/router_fd_bench_clean1.log`, `/tmp/router_fd_bench_clean2.log`). An earlier run overlapped another worker's full-model bench (GPU busy 99 %) and is not used.

## Why it worked or failed

The relay removes the grid sync: every row WG publishes rlog, invokes a Device-scope AcquireRelease increment, and losers exit. Only the final incrementer computes routing and the dedup worklist, so all n rows' top-8 scans and the whole table builder are serialized in one 64-lane workgroup. The baseline's router.comp runs n workgroups in parallel. Fusing saves one dispatch/barrier (a few us) but pays n serial selection rounds plus the worklist; the deficit grows with n. Swapping the original rank scatter for `subgroupMax` + two `subgroupBallot`s cut the per-row selection cost (one ballot per 128-expert half instead of 128 LDS reads per lane) and recovered most of the loss, but cannot remove the serialization. A sentinel bug found during this work (`w0/w1` initialized to 64, which is a valid half-1 expert id) made every pick expert 64; 128 is required.

## When to apply

Use this shader only when a single dispatch is mandatory (e.g. a device-scope barrier-free submission budget) and n is small. Keep mmv+router for production latency on gfx1030.

## When not to apply

Do not claim speed from dispatch-count reduction here. To make one-dispatch routing competitive, the top-8 selection must be parallel across workgroups without polling; the count-then-exit relay alone does not provide that.
