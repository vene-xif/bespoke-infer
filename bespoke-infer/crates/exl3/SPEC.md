# SPEC: exl3 (CPU reference)

> Input artifact (DESIGN §5.4a).

**Version:** 1 · **Status:** adopted · **Owner review:** pending

## Purpose

Decode EXL3 linears bit-exactly as exllamav3 does, as the reference every GPU EXL3 kernel is tested against.

## Scope

- **Bundle(s):** every EXL3 bundle. First: `vene` / Flash Next `3.68bpw_h6_ng8`; now `3.18bpw_h6_ng8` (2026-11-11).
- **Device / API:** CPU.
- **Architecture:** any EXL3 linear: integer K 1..8, half-integer K 1.5 / 2.5 / 3.5 (mul1), codebooks plain / mcg / mul1.
- **Shapes:** `[in, out]` multiples of 16 (Hadamard blocks of 128).
- **Batch buckets:** n/a.

## Interface

| Name | Direction | Dtype | Shape | Layout | Owner / lifetime |
|---|---|---|---|---|---|
| trellis | in | u16 | `[in/16, out/16, 16·K]` | tile-major circular bitstreams | borrowed (mmap) |
| suh / svh | in | f16 | `[in]` / `[out]` | | borrowed |
| codebook marker | in | i32 scalar | `mcg` / `mul1` / absent | | |
| inner weight Ŵ | out | f16 | `[in, out]` | row-major | owned |
| weight W | out | f32 | `[in, out]` | `diag(suh) H Ŵ H diag(svh)` | owned |
| matvec | out | f32 | `[out]` | `H(H(x∘suh)·Ŵ)∘svh` | owned |

## Correctness

- **Oracle cases:** the same tensor decoded from two turboderp bitrates of one model must agree to the cosine that
  the lower bitrate allows (≥ 0.99 at ≥ 3.5 bits); a wrong decode gives ~0. Bit-exact checks against exllamav3's
  `reconstruct` once O3 is available.
- **Tolerances:** f16 values exact (codebook arithmetic emulated with one rounding per f16 op).
- **Determinism:** pure function.
- **Adversarial checks:** K and codebook validated from shapes (an untrusted checkpoint can't select an invalid K).

## Performance

- **Targets:** none (reference only).
- **Roofline ceiling:** n/a.
- **Measured how:** n/a.

## Constraints

- **Memory:** one f16 copy of a matrix.
- **Licence:** Apache-2.0. Ported from exllamav3 (MIT, turboderp): `codebook.cuh`, `exl3_dq.cuh`, `reconstruct.cu`,
  `exl3.py`, `quantize.py` (listed in NOTICE).
- **Dependencies:** `half`.

## Out of scope

- Quantization (encoding). GPU kernels (separate CUDA module).

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-06 | initial | M0 step 3 groundwork |
