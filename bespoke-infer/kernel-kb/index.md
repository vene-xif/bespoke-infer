# kernel-kb index

<path> | <platform> | <stage or hardware> | <one-line summary>

hardware/sm86/tensor-throughput.md | sm86 | hardware | measured MMA peaks on VENE's unlocked 3090: int8 283.6 TOPS, f16→f32 141.9 TF
hardware/sm86/memory-bandwidth.md | sm86 | hardware | 936 GB/s DRAM spec; big Q8/IQ GEMVs reach ~85-90 %; PCIe gen4 x16 ~25 GB/s H2D measured
hardware/sm86/host-cpu-memory.md | sm86 | hardware | VENE host i5-12400F + DDR4-3200: CPU expert dot floor ~58 µs per 2.08 MiB expert (~36-38 GB/s)
records/2026-11-20_hy4-token-path_attempt01.md | sm86 | draft | Hy4 token-path kernel set ported from Maya; end-to-end KL at Maya's own noise floor
records/2026-11-20_hy4-expert-cache_attempt01.md | sm86 | refine | adaptive GPU expert cache + coalesced fetch kernel vs zero-copy misses: decode 2.8x
hardware/sm86/host-dram-shared-budget.md | sm86 | hardware | PCIe reads of host memory and CPU compute share ~40 GB/s of DDR4 on VENE
records/2026-11-20_hy4-prompt-path_attempt01.md | sm86 | draft | Hy4 GEMM prompt path from Flash Next hg7/hg8 + streamed experts: 372-392 tok/s, KL at Maya's floor
records/2026-11-20_hy4-prompt-attention_attempt01.md | sm86 | refine | MLA prompt attention as two tensor-core GEMMs + masked softmax: 17x vs per-token CUDA-core kernel
records/2026-11-20_hy4-engram-reads_attempt01.md | sm86 | refine | on-disk n-gram table reads: dedup + 128 threads + background: 3.3 s -> 0.08 s per 3.8k-token prompt
records/2026-11-20_hy4-expert-prefetch_attempt01.md | sm86 | draft | pre-gating expert prefetch (next layer's router on this layer's input): rejected, 0.97x
records/2026-11-20_hy4-vram-lending_attempt01.md | sm86 | refine | prompt arena lent to the expert cache between prompts: hit 0.741 -> 0.789, 1.10x decode
records/2026-11-20_hy4-fetch-kernel_attempt02.md | sm86 | refine | fetch kernel grid / ILP variants: no change, PCIe-bound at ~22 GB/s
hardware/sm86/host-cpu-smt-pinning.md | sm86 | hardware | spinning CPU-tier threads must be pinned one per physical core (SMT siblings: +30-50 % per expert)
records/2026-11-23_ling32-token-path_attempt01.md | sm86 | draft | Ling-3.2 token path (KDA step, grouped router, clamped expert gate/up, absorbed gated MLA): correct, KL 0.005-0.011 vs harness
