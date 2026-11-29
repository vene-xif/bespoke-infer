---
task: cherry MoE mat-vec dedup diagnosis; FMT=9 IQ3_XXS SITU=1 K=2304 M=1152 xdiv=8 WAVES=8 and FMT=11 NVFP4 SITU=0 K=1152 M=2304 xdiv=1 WAVES=1; 32/64 routed pairs with 20/38 unique experts; cold 128-expert x 2 rotating layers
platform: gfx1030
stage: refine
state: unknown
action: added a cold rotating-layer benchmark to the throwaway harness and an UNR specialization constant (id 8) to mmv6_moe_dedup.comp; dedup stays bit-exact to mmv6 at both UNR settings
compiled: yes
correct: yes
tolerance: bit-exact (memcmp of output float bits; 0 different in every case)
latency_ms: FMT9 pairs32 mmv6 0.7879 / dedup UNR1 0.7879 / UNR0 1.0956; FMT9 pairs64 1.5563 / 1.5557 / 2.1772; FMT11 pairs32 0.3936 / 0.3935 / 0.3862; FMT11 pairs64 0.7134 / 0.7160 / 0.6164 (medians of 24 dispatches after 8 warm-ups, interleaved GPU timestamps)
speedup_vs_baseline: 1.00x mmv6 vs dedup UNR1 at 32 and 64 pairs, both formats; rolled dedup UNR0 is 0.61-0.72x of UNR1 on FMT9
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 --scalar-block-layout on mmv6.comp and mmv6_moe_dedup.comp; cc -O2 /tmp/deduptest.c -lvulkan -lm; /tmp/deduptest diff; REF_UNR=0 DEDUP_UNR=0 /tmp/deduptest diff; /tmp/deduptest cold
verdict: inconclusive
---

## Evidence

The original `/tmp/deduptest.c` `bench()` called `bench_one(..., ne=2, ...)`, i.e. a 3.88 MiB (FMT=9) / 2.86 MiB
(FMT=11) weight buffer, and hardcoded `WAVES=4`, `UNR=0` for the reference. Both kernels replayed the same few
kilobytes of expert weights inside the 128 MB Infinity Cache, so the 0.5141 / 0.5141 ms 1.00x was a hot-cache
measurement, not a dedup result; the pipelines were distinct SPIR-V modules, not the same pipeline.

Cold harness: 128 experts per layer, 2 layers (496.2 MiB / 364.6 MiB total; each layer 260 / 191 MiB, larger than
the cache), a different layer's weights for every dispatch, deterministic routes with 20 unique experts out of 32
pairs and 38 out of 64. Production shapes and specializations were used (mmv6 MOE=1, SORTED=0, UNR=1).

| FMT | pairs | unique | items | mmv6 U1 (ms) | dedup U1 (ms) | dedup U0 (ms) |
| --- | --- | --- | --- | --- | --- | --- |
| 9 (SITU=1, WAVES=8) | 32 | 20 | 20 | 0.7879 | 0.7879 | 1.0956 |
| 9 | 64 | 38 | 38 | 1.5563 | 1.5557 | 2.1772 |
| 9, MAXR=8 | 32 | 20 | 20 | 1.3064 | 1.3065 | 2.1316 |
| 9, MAXR=8 | 64 | 38 | 38 | 2.5777 | 2.5774 | 4.2381 |
| 11 (SITU=0, WAVES=1) | 32 | 20 | 20 | 0.3936 | 0.3935 | 0.3862 |
| 11 | 64 | 38 | 38 | 0.7134 | 0.7160 | 0.6164 |

Correctness: `/tmp/deduptest diff` and `REF_UNR=0 DEDUP_UNR=0 /tmp/deduptest diff` both end in
`ALL BIT-IDENTICAL: 0 failing cases` (all formats, MAXR 2/4/8, SITU 0/1, acc 0/1/2). `spirv-val` passes on both
modules. `UNR` is id 8 with default 1 on dedup; existing pipelines supplying only ids 0..7 keep that default.

## Why it worked or failed

The original 1.00x came from hot weights and off-production specializations, not from equal pipelines. On cold
weights UNR=1 is still required: rolling the dedup superblock loop costs 0.61-0.72x of mmv6 on FMT=9. But UNR=1
only restores parity; it does not make dedup faster, because `group_dot_shared` evaluates all `MAXR` pair slots
for every item even when `pair_count` is smaller. At MAXR=4, 20 unique experts means 80 pair-slot dot products vs
mmv6's 32 real pairs (5x at MAXR=8). The saved weight traffic is spent on those inactive slots, so total time
tracks the pair count in both kernels.

## When to apply

Use UNR=1 as the dedup default when comparing against production mmv6 (same default as mmv6). Use cold, rotating
weight buffers for any MoE dedup timing claim; a two-expert buffer is ~3 MiB and always cached.

## When not to apply

Do not claim a dedup speedup from these numbers. Before further dedup tuning, make per-pair work proportional to
`pair_count` (or pack several real pairs into the MAXR slots); only then re-run the cold benchmark. No engine
step-level gate was run here: no `.rs` file and no live service were touched.
