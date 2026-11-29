---
task: cherry MoE mat-vec dedup; specialize mmv6_moe_dedup.comp on workgroup-uniform pair_count (1..8) for FMT=9 IQ3_XXS SITU=1 and FMT=11 NVFP4 SITU=0; 32/64 routed pairs, 20/38 unique experts, cold 128-expert x 2 rotating layers
platform: gfx1030
stage: refine
state: unknown (interleaved GPU timestamps only; no ncu counter capture this run)
action: replaced the MAXR-wide pair loops with eight compile-time-instantiated dot bodies (PAIR_N=1..8) dispatched once per workgroup by pair_count; inactive pair slots now execute zero dots and zero pair reductions
compiled: yes
correct: yes
tolerance: bit-exact (memcmp of output float bits; 0 different in every case at UNR=0 and UNR=1)
latency_ms: cold medians (current run): FMT9 pairs32 mmv6 0.4858 / dedup U1 0.4858 / U0 0.4934; FMT9 pairs64 0.9454 / 0.9454 / 0.9745; FMT11 pairs32 0.2703 / 0.2704 / 0.1404; FMT11 pairs64 0.5354 / 0.5352 / 0.2677 (MAXR=4; MAXR=8 within 1%)
speedup_vs_baseline: mmv6 vs dedup U1 1.00x in all eight cold cells; dedup U0 1.92-2.00x on FMT11, 0.97-0.98x on FMT9
verifier: glslc -O --target-env=vulkan1.3 -Ishaders + spirv-val --target-env vulkan1.3 --scalar-block-layout; RADV_DEBUG=shaderstats /tmp/deduptest audit (0 spills, 64/120 VGPRs); /tmp/deduptest diff; REF_UNR=0 DEDUP_UNR=0 /tmp/deduptest diff; /tmp/deduptest cold
verdict: inconclusive
---

## Evidence

`mmv6_moe_dedup_body.glsl` holds the original per-format dequant/dot body, included eight times with
`PAIR_N` as a preprocessor constant. `mmv6_moe_dedup.comp` dispatches once per workgroup with an
if-chain on the workgroup-uniform `pair_count`; the `MAXR >= N` guards let RADV specialization drop
unreachable instances (FMT=11 MAXR=4 code size 20,380 -> 10,296 B). Private arrays are sized 8 so
every instance stays in bounds even when the pipeline's MAXR is smaller.

Both `/tmp/deduptest diff` runs end in `ALL BIT-IDENTICAL: 0 failing cases` (all formats, MAXR
2/4/8, SITU 0/1, acc 0/1/2, UNR 0/1). `spirv-val` passes; shaderstats reports 0 spilled VGPRs and
0 scratch bytes (64 VGPRs NVFP4, 120 VGPRs IQ3), unchanged from the pre-specialization shader.

Cold microbench, 24 interleaved medians after 8 warm-ups (ticks in brackets in `dedup_cold_spec2.log`):

| FMT | pairs | mmv6 U1 (ms) | dedup U1 (ms) | dedup U0 (ms) |
| --- | --- | --- | --- | --- |
| 9, MAXR=4 | 32 | 0.4858 | 0.4858 (1.00x) | 0.4934 (0.98x) |
| 9, MAXR=4 | 64 | 0.9454 | 0.9454 (1.00x) | 0.9745 (0.97x) |
| 11, MAXR=4 | 32 | 0.2703 | 0.2704 (1.00x) | 0.1404 (1.93x) |
| 11, MAXR=4 | 64 | 0.5354 | 0.5352 (1.00x) | 0.2677 (2.00x) |

The U1 row is identical to mmv6 to within 4 GPU ticks in every cell. The U0 win appears only after
inactive dots are removed; before this change U0 was 0.61-1.16x of mmv6 on FMT11. Absolute mmv6
times differ from attempt 01 (0.7879 -> 0.4858 ms at FMT9 pairs32) although the reference SPIR-V
was not rebuilt, so cross-run absolute comparisons are not trustworthy; use within-run ratios.

## Why it worked or failed

A runtime pair loop bound or a uniform `if (pi < pair_count) continue;` inside the dot loop makes
RADV change FMA contraction: both variants produced 1-4 ULP differences in nearly every output even
though active pairs execute the same GLSL expression. Compile-time `PAIR_N` keeps the straight-line
unrolled dot sequence, so bit-identity survives and inactive slots execute zero dots.

Removing inactive dots made the rolled (UNR=0) variant 2x faster on NVFP4, but the production
UNR=1 variant still tracks mmv6 exactly. A plausible mechanism is that the duplicate pairs in the
cold routing already hit Infinity Cache in mmv6, so the remaining U1 cost is not the saved weight
traffic; no counter capture was taken to confirm. The FMT9 U0 regression (0.97-0.98x) is unchanged
by this attempt.

## When to apply

Use compile-time pair-count specialization whenever a dedup shader must stay bit-exact against a
per-pair reference and items have short pair lists. Prefer UNR=0 for NVFP4 on this card if a host
toggle is available; keep UNR=1 as-is until an end-to-end step-level A/B confirms the rolled path.

## When not to apply

Do not claim a dedup cold-DRAM speedup from the UNR=1 numbers: they are 1.00x in every cell. Do not
replace the compile-time specialization with a runtime loop or a guard without re-running the full
bit-diff oracle. No `.rs` file or live service was touched; no engine step-level gate was run.
