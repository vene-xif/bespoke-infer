---
platform: sm86 (VENE, RTX 3090, gpu-unlock kernel module active)
source: measurement — mma microbenchmark, engine LOG L-141 (bespoke-infer/cores/vene-flashnext-cuda/engine/LOG.md)
verified_on: 2026-11-15, VENE RTX 3090 (280 W cap)
---

- int8 `mma.m16n8k32.s8`: 283.6 TOPS; `m16n8k16.s8`: 283.1 TOPS (k16 runs at full rate).
- f16 with f32 accumulate: 141.9 TF. Stock GA102 GeForce halves f32-accumulate f16/bf16/tf32 MMA; VENE runs the
  zagitta/gpu-unlock module, which lifts that cap (f16-accumulate tricks therefore gain nothing here, LOG L-074 / note
  at LOG line "VENE's 3090 runs gpu-unlock").
- int8 / fp8 / int4 MMA are not affected by the unlock.
- Achieved in real kernels: f16 expert GEMMs (hg8m, warp-specialized weight decode) ~55 TF ≈ 40 % of the f16 peak
  (LOG L-211 / L-212); an int8 MMQ study reached 50-60 TOPS (LOG L-141), no better than f16 here.

How checked: dedicated mma throughput kernels, round-robin timed after warm-up.
Implication: on this card judge prefill kernels against ~142 TF f16→f32; f16/bf16 tensor formulations are as good as
int8 ones in practice.
