---
platform: sm86 host (VENE: i5-12400F, DDR4-3200 dual channel)
source: measurement — vene-hy4-cuda bench with the CPU expert tier at several PCIe / CPU splits (Hy4 LOG H-006)
verified_on: 2026-11-20, VENE
---

GPU reads of pinned host memory (PCIe DMA or kernel loads, ~22 GB/s) and CPU compute over host RAM draw from the same
DDR4 bandwidth (~40 GB/s usable of 51.2 GB/s theoretical). With a GPU fetch kernel streaming experts at ~22 GB/s, the
CPU expert tier's cost per 2.71 MB expert rose from ~126 µs (light PCIe load) to 175-229 µs. Treat "PCIe + CPU tier" as
one host-DRAM budget of ~40 GB/s, not 22 + 36.

How checked: CPU tier timing per expert at PCIe fractions 0.5-1.0 (bench, 256 forced tokens); per-expert cost
counted in the worker thread.
