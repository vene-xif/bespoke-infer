---
task: Inkling 2 decode mat-vec (same shapes), whole-row LDS staging, batch 1
platform: gfx803
stage: refine
state: unknown
action: R rows (4/8/16) per 256-thread workgroup staged in one burst of dword loads, codebooks in LDS sized per format, word-wise LDS byte fetch, fused decode+dot for batch 1
compiled: yes
correct: yes
tolerance: max rel err < 1e-5 (selftest)
latency_ms: head 5.26 (60 GB/s), q 0.098 (59 GB/s), IQ2_S experts 0.36 (38 GB/s), NVFP4 experts 0.18 (68 GB/s)
speedup_vs_baseline: 1.0-1.8 by shape (worse for Q8_0 3072-wide)
verifier: bench-mmv on aux (raw / notab / constx / xlds knock-out variants)
verdict: adopted
---

## Evidence
Raw staging alone peaks at 120-145 GB/s; decoding from LDS triples the time. Knock-outs: no codebook lookups +0-13 %,
constant x +15-20 %, x staged in LDS slower (occupancy). Fused decode+dot changed little. Codebooks through L1 instead of
LDS: slower.

## Why it worked or failed
Staging fixes load latency; the per-lane decode loop (byte extraction, scales, lookups) is now the limit, not bandwidth.

## When to apply
IQ / K-quant rows up to ~16 KB per workgroup; the autotuner chooses R per shape.

## When not to apply
Q8_0 with long rows (naive wins).
