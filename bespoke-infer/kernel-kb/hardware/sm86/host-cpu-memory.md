---
platform: sm86 host (VENE: i5-12400F, 6 cores / 12 threads, DDR4-3200 dual channel, 125 GB)
source: measurement — cpu_gguf_bench and served A/Bs, engine LOG L-235 (and L-163 CPU tier)
verified_on: 2026-11-20, VENE
---

- A CPU-side IQ3_XXS expert dot (gate/up/down, 2.08 MiB of weights) has a hard floor of ~58 µs per expert, set by
  DDR4-3200 bandwidth (~36-38 GB/s achievable). Measured `cpu_gguf_bench` 64.4 / 70.7 / 81.1 µs for 1 / 2 / 3 rows
  after the L-235 overhaul.
- Under decode load (KV + PCIe traffic) a CPU post costs ~145 µs at 8k → ~195 µs at 128k: DRAM contention, so more
  than ~5 CPU workers does not help (10 SMT workers were no faster than 5, LOG L-140/141 area).

How checked: `cpu_gguf_bench` (crates/cpu/src/bin/cpu_gguf_bench.rs), served A/Bs with pool statistics.
Implication: CPU-tier capacity is ~60 GB/s combined with PCIe for expert misses; size miss splits accordingly.
