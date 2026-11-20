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

## L-002 · GGUF IQ3_XXS gate/up rows at the gather limit; pipelined forward; hardware ceilings (cuda L-168)

- **Date:** 2026-11-17
- **Start:** one core, IQ3_XXS gate/up rows of a Flash Next expert (1.25 MB) were 9-44 % slower than Strata's
  (`tools/parity/cpu`: ours 263 / 307 / 371 µs at 1 / 2 / 3 rows vs Strata's default 237 / 230 / 259, its multi-token
  kernel 198 at one row). Down rows (IQ4_NL) already at parity (80 vs 79 µs). Compute-bound: cache-hot times equal the
  DRAM-streaming ones for both engines.
- **Changes (each measured, cache-hot µs per expert at 1 / 2 / 3 rows):**

  | step | µs |
  |---|---|
  | before | 263 / 307 / 371 |
  | decode monomorphized per type and gather mode (`dot_sb::<N, TY, G>`: no type `match` or `OnceLock` read per sub-block) | 233 / 274 / 333 |
  | per-block prefetch 2 KB ahead (Strata's `rows_ahead`; the per-row burst prefetch off) | 217 / 265 / 328 |
  | one sub-block decoded at a time, f32 vector accumulators, one hsum per row | 212 / 276 / 331 |
  | **`vpdpwssd` back in `asm!`** (the intrinsic is split by LLVM into `vpmaddwd` + `vpaddd`, which also let it hoist all eight gathers with spills) | **205 / 222 / 261** |
  | Strata, multi-token kernel / default path | 194 / 228 / 256 · 230 / 228 / 257 |

  Masked gathers with an opaque all-ones register (no `vpcmpeqd` per gather): neutral, kept.
- **Hardware check (`ports.c`, `stream.c`):** at 4.37 GHz `vpgatherdd` ymm 4.43 cycles, `vpgatherdq` ymm + index 3.26,
  decode-only loop 8.30 cycles per 32-value sub-block, per-row ops 1.50. Our kernel at one row = 8.75 cycles per
  sub-block: within 5 % of its decode-only floor (Strata's is the same decode). DRAM: 39.6-41.7 GB/s sustained read
  (5-6 threads; one thread 31; DDR4-3200 4 DIMMs, 51.2 theoretical); 2-3 streams per thread and THP do not move it.
- **5-thread post (2 experts, the engine's shape):** 87.2 / 103.5 / 123 → 75.0 / 82.6 / 99.3 µs per expert; Strata's
  throughput bench (no sync) 74 / 79-98 / 94-97. One thread needs ~7.6 GB/s, five ~38: compute and DRAM balanced at the
  roofline knee (achieved ~29 GB/s). Per-participant busy 94 % of wall (no pool idle problem).
- **Pipelined forward (BESPOKE_CPU_PIPE, default on):** one pool pass, tasks gu(0), gu(1), dn(0), … from one counter; the
  participant finishing a job's last gate/up unit quantizes its h once. Bench −1 % (2 experts) / −4 % (1 expert); served
  155.7 / 157.4 vs 162.8 / 164.8 µs per post (−4 %).
- **Served (cuda abl kern3 / pipe1):** 177.3 µs/post (1.75 experts, 101 µs each) → 156 (1.75, 89 µs each), −12 %.
  Decode ms/token within seed noise: the fake-latency sweep (cuda L-168) shows the whole CPU tier costs ~1 ms per
  round over an instant one.
- **Rejected (measured):** IQ3_XXS signs by pdep + parity on the scalar ports instead of the second gather (224 vs 206 µs:
  the vector ports are the bound); down rows prefetched during gate/up (BESPOKE_CPU_DNPF: gate/up +22 µs, down
  unchanged); more chunks per participant (TASKS 3 / 8 vs 0 / 1: −4..−7 % worse on gate/up, default kept at 3 for
  preemption robustness in serving).
- **Beyond the ceiling (measured, not built):** a 6th core −11 % per expert (core 0 is the GPU host thread's: needs the
  host to compute while it waits, Strata's design); SMT siblings −3.5 %; one gather from a 16 KB signed table
  [sign nibble][grid byte] −4 % decode and −17 % per-row ops (`x + 128` unsigned rows, shared correction): ~6-8 % at
  one row. Upper bound for all of them together: the ~1 ms per round the tier costs.
- **Verdict:** ADOPTED (kernel changes, pipelined pass).
