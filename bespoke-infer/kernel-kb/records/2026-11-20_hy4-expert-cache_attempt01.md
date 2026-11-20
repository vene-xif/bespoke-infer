---
task: Hy4-Flash decode MoE miss handling, 41 layers x 16 picks of 512 experts (IQ3_XXS 2.71 MB / IQ4_XS 3.76 MB per expert), 26 % of experts VRAM-resident, misses from a 60.6 GB pinned host store
platform: sm86
stage: refine
state: memory-bound
action: Replaced zero-copy expert reads with a GPU-planned adaptive cache (decayed-frequency admission) whose misses are copied into VRAM by a 16-byte-load fetch kernel before the expert GEMVs.
compiled: yes
correct: yes
tolerance: weights only move between memories; outputs identical by construction (same kernels, same bytes)
latency_ms: 36.8 (per decode token, 200 greedy tokens)
speedup_vs_baseline: 2.79
verifier: vene-hy4-cuda gen --profile refs/hy4/prof-base4.u32 --prompt "<LRU cache prompt>" --n 200, HY4_ADAPT=1 vs 0 (VENE)
verdict: adopted
---

## Evidence
HY4_ADAPT=0 (static residency, zero-copy misses): 9.72 tok/s; HY4_ADAPT=1: 27.15 tok/s. nsys (200 tokens): zero-copy
hy_moe_gu_iq3_xxs_1 1.24 ms per layer-token (~11 GB/s effective over PCIe); with the cache hy_fetch 486 µs per layer for
~4 misses (10.8 MB) = 22 GB/s. Simulation on a 600-token decode trace: hit rate 0.38 static vs 0.758 decayed frequency
(0.95) at 21 % residency.

## Why it worked or failed
Zero-copy reads from GPU kernels issue small scattered PCIe reads (8 lanes per weight row, ~12-byte units), so PCIe
runs at half its bandwidth and the SMs stall. A dedicated copy kernel moves whole blobs with coalesced 16-byte loads
(PCIe-bound at 22 GB/s), and admission keeps the reply's recurring experts resident (temporal locality: hits 0.38 → 0.76).

## When to apply
MoE decode with experts that do not fit VRAM and routing with temporal locality (measure with a trace + simulation
first). Planning on the GPU keeps the step capturable as a CUDA graph.

## When not to apply
When routing has no reuse within a context (check the trace); when host DRAM bandwidth is already saturated by a CPU
tier (they share it). Prompt chunks: stream all experts once per chunk instead (GEMM path).
