---
task: Inkling 2 expert mat-vecs at batch 1 — gate_up (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS, K 2304) and down (NVFP4 / IQ4_NL, K 1152), 8 expert pairs
platform: gfx803
stage: refine
state: unknown
action: 8 lanes per row, a lane decodes whole 32-weight groups (scales once per group), codebook / value tables and x in LDS, x padded 2 floats per 32 against bank conflicts
compiled: yes
correct: yes
tolerance: max rel err < 2e-8 vs CPU dequant (selftest, all six formats); decode-path KL 0.0051 vs llama.cpp over 1,024 positions; G3 / G4 bit-identical
latency_ms: IQ2_S 0.148, IQ3_XXS 0.146, NVFP4 down 0.082 per 8-pair dispatch (previous best 0.278 / 0.318 / 0.178)
speedup_vs_baseline: 1.9-2.2
verifier: aux-inkling2-vulkan bench-mmv, bench-depth, forward --chunk 1 + cmp_logits.py, multi-check, state-check (aux)
verdict: adopted
---

## Evidence
bench-mmv GB/s: IQ2_S 49 -> 92, IQ3_XXS 51 -> 112, NVFP4 67 -> 145. Decode 63.1 -> 51.0 ms/token (1 seq), 34 -> 55
tok/s (8 seqs). Knock-outs on the final kernel: loads only 120-132 GB/s; no codebook lookups +0-1 %; constant x +13-15 %.

## Why it worked or failed
The earlier plateau (~50 GB/s for every IQ kernel) was LDS bank conflicts on the activation reads, not decode ALU:
cutting instructions (sign by OR instead of xor on x, rolled loops) changed nothing until x was padded; padding alone
was +65-80 %. Lane-per-group decode then pays the scales once per 32 weights.

## When to apply
Batch-1 mat-vecs over block formats where lanes of a row own separate K segments and share x through LDS.

## When not to apply
Formats decoded unit by unit from global memory (a generic dq8 fallback in this layout ran Q5_K / Q8_0 / NVFP4 at
31-50 GB/s, below mmv4).
