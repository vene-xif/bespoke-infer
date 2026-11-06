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

## L-002 · GPU engine v0 (plain kernels, token by token) vs the CPU reference

- **Date:** 2026-11-06
- **Change:** `flashnext::Engine`: every op as a plain kernel (`kernels/flashnext.cu`): EXL3 GEMV decoding on the
  fly (one block per 16-column tile column), Hadamard stages, dense f16/bf16 GEMV (warp per row), grouped RMSNorm,
  HC mix/inject, conv4 with rolling state, GDN recurrent step (block per value head), attention prep (norm + RoPE +
  KV write), attention over selected positions, QSA indexer + threshold top-k selection, router softmax/top-10, PLE
  gate + dilated conv with history. Non-expert weights uploaded once; experts uploaded on first use into a FIFO VRAM
  cache (12 GB). One `step()` per token: the decode path and all state handling are exercised.
- **Hypothesis:** equal to the CPU reference up to f32 rounding.
- **Setup:** `vene` 3090 at 280 W, commit after 3bb0c42 (`run_gpu_forward.sh arithmetic_65,en_prose_129`).
- **Result:** vs CPU reference: mean KL 2.0e-12, max 1.3e-11, EAR 0.9999993, top-1 1.000; max |logit diff| 3.2e-5
  (logit RMS 2.49). vs BF16 references: identical to the CPU reference to 6 digits (KL 0.0415, top-1 0.853,
  EAR 0.916). Speed: 1.77 t/s (55 + 129 tokens, cold expert cache).
- **Verdict:** ADOPTED (correct baseline engine for speed work)
- **Why:** agreement is f32 rounding level.
- **Reopen if:** never; faster versions are new entries checked against this one.
- **Commit:** (this commit)
