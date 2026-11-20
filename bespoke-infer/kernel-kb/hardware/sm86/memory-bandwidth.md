---
platform: sm86 (VENE, RTX 3090)
source: vendor spec (936 GB/s) + measurements in engine LOG L-012 and later decode work
verified_on: 2026-11-12..19, VENE RTX 3090
---

- DRAM: GDDR6X, 936 GB/s spec. Early unfused GEMVs reached 45-50 % on large shapes (lm_head 1.06 ms = 451 GB/s, LOG
  near L-012); the tuned MMVQ / GGUF decode kernels reach ~85-90 % on large weight matrices (use ~880 GB/s as the
  practical ceiling for a weight-streaming GEMV).
- PCIe gen4 x16 host→device: ~25 GB/s for pinned copies (an expert of 2.36 MB ≈ 94 µs, LOG L-012 area). A concurrent
  PCIe read load (tools: pcieload.cu, 20 GB/s) was used to study contention (LOG ~L-170).
- VRAM 24,576 MiB; with VENE headless about 23.5 GB is usable by one process (driver/context ~0.4-0.8 GB).

How checked: CUDA-event timing of kernels and copies, nsys traces; numbers per LOG entry.
Unknown: exact achieved DRAM % per kernel family for the Hy4 shapes — measure with ncu and add here.
