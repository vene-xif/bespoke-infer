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
hardware/gfx803/device.md | gfx803 | hardware | aux1 RX 580: 36 CU wave64, 6.17 TF fp32, 256 GB/s, full BAR, 4 GiB alloc cap, x16 + x4 links, 120 s lockup reboots
hardware/gfx803/memory-hazards.md | gfx803 | hardware | VRAM overcommit evicts silently (and crawls past the lockup); sysfs undercounts; chunk tails count
hardware/gfx803/compiler-scratch.md | gfx803 | hardware | dynamically indexed const / private arrays go to scratch (450x / 3x slower); keep loops unrollable
hardware/gfx803/launch-overhead.md | gfx803 | hardware | ~13 µs idle per dispatch+barrier; 1,400 dispatches/token = ~18 ms of 73
records/2026-11-23_inkling2-mmv-naive_attempt01.md | gfx803 | draft | one wave per row, global byte loads: 37-55 GB/s, 121 GB/s for Q8_0 3072-wide
records/2026-11-23_inkling2-mmv2-tiled-lds_attempt01.md | gfx803 | refine | tile-by-tile LDS staging: rejected, 3x slower (barriers, occupancy)
records/2026-11-23_inkling2-mmv3-row-staging_attempt01.md | gfx803 | refine | whole-row LDS staging: 38-68 GB/s; staging ceiling 140 GB/s, decode loop is the limit
records/2026-11-23_inkling2-mmv-autotune_attempt01.md | gfx803 | refine | per-shape mmv vs mmv3 choice timed on the card: decode 84 -> 73 ms/token
records/2026-11-23_inkling2-gemm-prefill_attempt01.md | gfx803 | draft | 64x64 dequant-in-LDS GEMM + grouped experts: prefill 20 -> 95 tok/s, ~0.9 TFLOPS
records/2026-11-23_inkling2-mmv5-iq-group_attempt01.md | gfx803 | refine | lane per 32-weight IQ group, unpadded x in LDS: rejected, 0.5x (LDS bank conflicts)
records/2026-11-23_inkling2-mmv6-iq-group-padded_attempt01.md | gfx803 | refine | lane per 32-weight group, x padded in LDS: expert mat-vecs 1.9-2.2x, decode 63 -> 51 ms/token
hardware/gfx803/aux1-power.md | gfx803 | aux1 | card B compute-ring hangs under heavy prefill at 100 W: power (shared PCIe cable, low-voltage BIOS curve); 85 W cap
hardware/gfx803/submit-cost.md | gfx803 | aux1 | userptr imports cost ~14 us/MB per submit; shared dma-buf serializes devices; host-copy hand-off instead; grid barrier only 0.5 us cheaper than a dispatch
records/2026-11-25_gfx803-fma-vs-mac-peak_attempt01.md | gfx803 | refine | GLSL fma()/acc*x+y lower to v_mul+v_add (3.04 TFLOPS); acc += a*b emits v_mac_f32 (5.39 TFLOPS, 87.3 %)
records/2026-11-25_iq4xs-mmv6_attempt01.md | gfx803 | draft | IQ4_XS batch-1 decode mat-vec in mmv6: CPU-oracle PASS (1.22e-7), 92.0 GB/s = 40.07 % of ceiling; weighted average 47.48 %
records/2026-11-25_gdn-single-token_attempt01.md | gfx803 | draft | single-token GDN attention vs fork dumps: 24 tensors x 24 positions x layers 0-2 PASS, worst rel_l2 1.08e-5
records/2026-11-26_gfx803-attn-decode_attempt01.md | gfx803 | draft | single-token q8_0 KV full-attention decode vs fork dumps: 17 tensors x 24 positions, 10/10 fresh runs PASS, worst rel_l2 1.573e-3
records/2026-11-26_gfx803-full-forward_attempt01.md | gfx803 | draft | 56-execution decode + head vs fork logits: chain 0-55 PASS (worst rel_l2 3.05e-3), gate KL/top-1 in engine/kl-gate.md, ~122 ms/token
records/2026-11-26_gfx803-prefill-gemm_attempt01.md | gfx803 | draft | prefill GEMM Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS: 15/15 shapes PASS in 3/3 fresh runs, 43.23 % of 5.39 TFLOPS at T=512, 1024 v_mac_f32 in hot loop
records/2026-11-26_gfx803-prefill-full_attempt01.md | gfx803 | draft | full batched prefill (GEMM projections + batch shaders, token-ordered recurrence) vs decode logits
