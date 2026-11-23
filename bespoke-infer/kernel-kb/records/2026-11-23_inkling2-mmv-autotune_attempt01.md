---
task: per-shape choice between mmv and mmv3 R4/8/16 for every mat-vec shape of Inkling 2 (decode)
platform: gfx803
stage: refine
state: unknown
action: time the candidates on the card with the real tensor on first use, persist the winner per card (~/.cache/aux-inkling2/tune-<pci>.json)
compiled: yes
correct: yes
tolerance: decode logits KL 1e-4 vs previous kernels (summation order)
latency_ms: decode 84 -> 73 ms per token
speedup_vs_baseline: 1.15
verifier: forward t32 --chunk 1 (aux)
verdict: adopted
---

## Evidence
Winners: mmv for Q8_0 / BF16 / F32 router and most IQ expert shapes, mmv3 R16 for IQ2_XXS and NVFP4 experts, R8 for the
Q5_K head and Q6_K q.

## Why it worked or failed
No single kernel wins every format and shape on this card.

## When to apply
Always; re-run after kernel changes (delete the cache file).

## When not to apply
—
