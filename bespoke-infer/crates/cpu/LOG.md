# bespoke-cpu LOG

## L-001 · Q4L expert kernel on the i5-12400F (WORKPLAN 3.2)

- **Date:** 2026-11-08
- **Format:** 32-weight blocks, f16 scale + 16 bytes of 4-bit codes into a 16-entry int8 codebook (IQ4_NL grid for
  now): 4.5 bits/weight, a Flash Next expert (gate/up 640×2560, down 2560×640) = 2.76 MB. Activations int8 per
  32-block (f32 scale).
- **Kernel:** `pshufb` codebook lookup → `vpsignb` → AVX-VNNI `vpdpbusd` (VEX, inline asm) → f32 FMA per block; weight
  rows read once for all T rows; two rows per pass share activation loads; persistent spin pool (no sleeps).
- **Result (`cpu_expert_bench 256`, 708 MB of distinct experts, DRAM-bound reads; VENE, DDR4-3200 dual channel):**

  | version | 1 thread T=1 | 6 threads T=1 | 6 threads T=3 | 6 threads T=5 |
  |---|---|---|---|---|
  | first (software f16 scales) | 431 µs | 102 µs (27 GB/s) | 194 µs | 253 µs |
  | F16C scales | 333 µs | 93.5 µs (29.6 GB/s) | 130 µs | 180 µs |
  | + two rows per pass | 230 µs | **89 µs (31 GB/s)** | 119 µs | 174 µs |

  12 threads (SMT) no better than 6. PCIe staging of a 3.5-bit EXL3 expert (2.36 MB): ~94 µs (cuda LOG L-037).
- **Read:** viable by the WORKPLAN 3.2 bar (≤ 100 µs per 4-bit expert): a CPU-computed miss costs about one PCIe
  copy, and runs in parallel with the PCIe path. Remaining: handoff latency (GPU→CPU→GPU per layer), quality of the
  4-bit CPU format from BF16 (the kit's encoder), engine integration.
- **Verdict:** ADOPTED as the tier-3 kernel prototype.
