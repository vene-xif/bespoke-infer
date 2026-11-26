---
task: Inkling 2 decode mat-vec, GGUF formats in place (Q8_0/Q4_K/Q5_K/Q6_K/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ4_NL/NVFP4/F32/BF16), batch 1-16
platform: gfx803
stage: draft
state: memory-bound
action: one wave per output row, threads stride over 8-value units, dequant from global byte loads (dq8), wave reduction
compiled: yes
correct: yes
tolerance: max rel err < 1e-5 vs sdk/weights CPU dequant (all 12 formats, selftest)
latency_ms: q (7 MB) 0.105, head (318 MB) 6.95, expert gate_up x8 (13.6 MB) 0.28-0.32
speedup_vs_baseline: 1.00
verifier: aux-inkling2-vulkan selftest / bench-mmv (aux, 20 reps, timestamps)
verdict: adopted
---

## Evidence
bench-mmv: 37-55 GB/s for most shapes, 121 GB/s for Q8_0 3072-wide rows (attn_output). Codebooks first as GLSL const
arrays: 450x slower (scratch), moved to a buffer.

## Why it worked or failed
Correct and simple; one row per wave leaves the per-lane decode loop latency-bound on short rows.

## When to apply
Large rows of simple formats (Q8_0 K=3072 beat every staged variant).

## When not to apply
IQ formats and short rows: see mmv3; the autotuner picks per shape.
