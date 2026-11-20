---
platform: sm86 host (VENE: i5-12400F, 6 cores / 12 threads, logical CPUs 2k and 2k+1 are one core)
source: measurement — vene-hy4-cuda bench, CPU expert tier (5 spinning SpinPool participants), H-013
verified_on: 2026-11-20, VENE
---

Unpinned, the CPU tier's 5 spinning participants landed two-on-one-core in about half the runs: 155-190 µs per 2.71 MB
IQ3_XXS expert vs 119-123 µs pinned one per physical core (logical 2,4,6,8,10). The Hy4 tier now pins by default
(`bespoke_cpu::distinct_core_cpus`, skipping CPU 0's core). The owner's own desktop load (browsers, other services) still
moves it to 160-235 µs at times: interleave A/B runs and repeat; CPU-free metrics (HY4_CPU=0) for GPU-side changes.
Standalone (cpu_gguf_bench BENCH_HY4=1, 1 row, 2 experts per post): 136 / 126 / 113 µs at 4 / 5 / 6 threads.
