# LOG: cuda (EXL3 kernels on sm_86)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Plain EXL3 reconstruct + reference matvec vs the CPU decoder

- **Date:** 2026-11-06
- **Change:** First kernels: `exl3_reconstruct` (one block per tile, one thread per trellis step, any K incl.
  half-integer, all three codebooks), `hadamard128_f32`, `gemm_f16w_naive`. Loaded via cudarc from nvcc cubins.
- **Hypothesis:** reconstruct is bit-identical to the CPU LUT decoder; matvec equal up to f32 rounding.
- **Setup:** `vene` RTX 3090 (280 W), CUDA 13.2, driver 610.57; pinned quant shards 1–3; commit 3019bb6.
- **Result:** 0 mismatching f16 values out of 78.6 M across 7 tensors (K = 7 dense / attention / indexer, K = 4
  experts in layer 1). Matvec relative error 2.2e-7 … 3.5e-7 vs the CPU reference.
- **Verdict:** ADOPTED (as the GPU correctness reference; speed not measured, these kernels are not meant to be fast)
- **Why:** bit-exact decode; matvec error is f32 accumulation order.
- **Reopen if:** never; tuned kernels are new entries tested against this one.
- **Commit:** 3019bb6
