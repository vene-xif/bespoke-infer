---
task: Inkling 2 prefill GEMMs: projections (dense) and experts (grouped by expert after moe_route), 512-row chunks
platform: gfx803
stage: draft
state: compute-bound
action: 64x64 output tiles, K step 64, weights decoded once per tile from global (dq8) into LDS, 4x4 register blocks
compiled: yes
correct: yes
tolerance: short-case KL vs llama.cpp 0.0033 (G2)
latency_ms: expert gate_up 46 ms / down 25 ms per call at 512 rows (4096 pairs): ~0.9 TFLOPS
speedup_vs_baseline: prefill 20 -> 95 tok/s (vs mat-vecs per 16 rows)
verifier: forward long --chunk 512 --last-only (aux)
verdict: adopted
---

## Evidence
At 64-row chunks the grouped GEMM is slower than per-pair mat-vecs (~4 tokens per expert, tiles mostly empty); at 512
rows ~32 pairs per expert fill half of a 64-token tile.

## Why it worked or failed
Weight reuse across tokens; 15 % of fp32 peak leaves room (tile fill, 8x8 register blocks, decode cost per tile).

## When to apply
>= 256 rows per chunk.

## When not to apply
Decode or small chunks (mat-vecs).
