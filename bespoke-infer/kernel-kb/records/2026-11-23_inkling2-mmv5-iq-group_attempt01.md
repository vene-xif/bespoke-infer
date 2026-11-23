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
Revised by mmv6 (same day): the likely cause is LDS bank conflicts on the activation reads — lanes of a row read x
at a stride of GPT x 128 bytes, all in one bank. mmv6 with the same per-group decode but padded x reached 2x the naive
kernel (`2026-11-23_inkling2-mmv6-iq-group-padded_attempt01.md`). The first guess (uncoalesced field loads) was wrong:
mmv6's loads-only knock-out runs at 120-132 GB/s with the same field-load pattern.

## When to apply
—

## When not to apply
Unpadded shared activations read by lanes at a multiple of 128 bytes (see hardware/gfx803/lds-banks.md).
