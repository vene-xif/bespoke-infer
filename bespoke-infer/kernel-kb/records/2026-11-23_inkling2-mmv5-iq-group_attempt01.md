---
task: Inkling 2 expert gate_up mat-vec, IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS, K 2304, batch 1, 8 expert pairs
platform: gfx803
stage: refine
state: unknown
action: one lane per 32-weight group (2-4 per lane), scales once per group, x in LDS once per workgroup, codebook in LDS over 1-8 row blocks, shared float atomics for row sums
compiled: yes
correct: yes
tolerance: max rel err < 3e-8 vs CPU dequant (selftest, llvmpipe and gfx803)
latency_ms: IQ2_S 0.52-0.60, IQ3_XXS 0.52-0.59 per 8-pair dispatch (naive mmv 0.28 / 0.32)
speedup_vs_baseline: 0.5
verifier: aux-inkling2-vulkan bench-mmv (aux, 20 reps)
verdict: rejected
---

## Evidence
23-31 GB/s for every groups-per-lane (2/3/4) and row-blocks (1/2/4/8) variant; naive mmv 49-51 GB/s.

## Why it worked or failed
Not yet confirmed by ISA. Likely: each lane issues ~7 tiny u8/u16 loads per group at an 82-98 byte stride, so a
load instruction spans up to 64 cache lines, where the naive kernel's lanes read consecutive bytes of one row.

## When to apply
—

## When not to apply
Per-lane global field loads at superblock stride; stage rows with coalesced quads first (docs/plans/aux-inkling2-optimizations.md §2).
