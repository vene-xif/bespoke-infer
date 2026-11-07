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

## L-002 · Sage decode engine on the 6900 XT: first end-to-end run

- **Date:** 2026-11-07
- **Change:** `rt.rs`: arenas addressed by buffer device address (Device = ReBAR-mapped VRAM, Host = GTT, Readback =
  host-cached), push-constant-only pipelines with required subgroup size 32, a recorder with a compute barrier
  after every dispatch. `sage.rs`: `qwen3_5_moe_text` decode, one command buffer per token. Shaders: batched EXL3
  (rot_in / gemv (port of CUDA batch_gemv4, shuffles, dot4 mul1 decode, f16x2 FMA) / rot_out), rmsnorm, dense f32
  gemv, conv4, GDN step, attention prep / partial / merge, router + on-GPU descriptor build, swiglu, MoE combine.
  Experts: first N per layer in VRAM (uniform, budget 12 GiB → 202/256), the rest in GTT, read zero-copy.
- **Setup:** cherry, RX 6900 XT, `Sage-A1.5-exl3-4.0bpw`, the two xcheck cases (prose 23+46, code 26+48 tokens);
  reference = our CPU forward (model L-002). `tools/xcheck/kl_dirs.py` (full-vocab KL).
- **Result:** KL vs CPU reference mean 1e-5 (prose) / <1e-5 (code), max 2e-4; top-1 100%. Decode median 21.3 /
  19.9 ms/token (46.9 / 50.2 t/s); 884 dispatches per token; experts 8080 VRAM / 2160 host. Load 115 s.
- **Verdict:** ADOPTED (baseline for speed work)
- **Reopen if:** —
- **Commit:** (this)
