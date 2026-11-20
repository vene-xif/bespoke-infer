# Dead ends

<date> | <platform> | <operator> | <what failed> | <why> | <do not retry if>

2026-11-20 | sm86 | hy4 MoE decode misses | zero-copy expert GEMVs reading the pinned host store directly | scattered small PCIe reads (~11 GB/s) and stalled SMs | do not retry if misses can be copied by a coalesced fetch kernel first
2026-11-20 | sm86 | hy4 MoE decode misses | expecting CPU tier + PCIe to add up (22 + 36 GB/s) | both read the same host DDR4 (~40 GB/s total); the split only moves the bottleneck | do not retry if host DRAM is the shared source
2026-11-20 | sm86 | hy4 adaptive expert cache | sizing the fetch kernel's job grid by the staging-slot count | admissions are not bounded by staging slots; jobs past the grid were never copied, slot tables went stale | do not retry if any admission path can exceed the grid; size the grid by the maximum unique experts per window
2026-11-20 | sm86 | hy4 validation | comparing two internal paths that read the same cache state | a corrupted shared table makes both agree | do not retry if a cache or table is shared; validate each path against an external reference
2026-11-20 | sm86 | hy4 hc_part (prompt) | 8 tokens per block with 17 accumulators each (136 floats) | register spills: 1.6 -> 2.0 ms per call | do not retry if accumulators per thread exceed ~80 floats; 4 tokens per block works
2026-11-20 | sm86 | hy4 prompt attention | converting a sub-batch's keys once and slicing V^T per micro-batch | hg7 needs contiguous weight rows; a strided V^T slice needs a copy anyway | do not retry if the GEMM cannot take a row stride for the weight operand
2026-11-20 | sm86 | hy4 prompt router / indexer GEMMs | f16 weights (exact from BF16) with f16 activations on tensor cores | 3-6 top-16 routing flips per layer on identical input; KL 0.25 -> 0.37-0.39 | do not retry if the op feeds a discrete selection (top-k routing, top-k key selection); keep f32 there
2026-11-20 | sm86 | hy4 decode MoE misses | pre-gating prefetch: layer L+1's router on layer L's FFN input, predicted misses fetched on a side stream | precision 35 % (all 16) / 60 % (top 4) with ~10 % recall; the prediction costs 1.1 ms/token; wasted PCIe bytes slow real misses | do not retry if the model mixes several residual streams per layer (iHC) or host DRAM is saturated; measure predictor recall first
2026-11-20 | sm86 | hy4 miss fetch kernel | more blocks per job (64-256) and 4 loads in flight per thread | no change: already at the ~22 GB/s PCIe read ceiling | do not retry: reduce miss bytes instead
