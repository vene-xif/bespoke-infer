# LOG: vulkan (runtime + shaders for cherry / aux1)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · Vulkan runtime + EXL3 reconstruct shader, bit-exact on RDNA2

- **Date:** 2026-11-07
- **Change:** `bespoke-vulkan`: ash 0.38 runtime (device by name, host-visible storage buffers, compute pipelines from
  SPIR-V with N buffers + push constants, synchronous dispatch). `shaders/exl3_reconstruct.comp`: same math as the
  CUDA reference kernel, f16 arithmetic native (`float16_t` fma / add) so rounding matches `__hfma` / `__hadd`.
- **Setup:** cherry, RX 6900 XT (RADV NAVI21, Mesa, Vulkan 1.4.335), 5 Flash-Next tensors (K = 7 dense, K = 3.5
  experts) fetched by range.
- **Result:** 0 mismatching f16 values out of 34.4 M (all 5 tensors).
- **Verdict:** ADOPTED (reference shader; speed irrelevant here)
- **Commit:** (this commit)
