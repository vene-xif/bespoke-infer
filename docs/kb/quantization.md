# Quantization: GPU-tier quants, CPU-tier encoding, quant choice

## GPU tier: EXL3 (trellis codes + Hadamard sandwich)
- **Decoder correctness:** cross-bitrate check (the same tensor from 3.68 and 6.05 bpw quants gives cosine ≈ 1)
  validated our decoder before any engine existed (exl3 LOG L-001). The self-calibrated quants put dense / shared
  tensors at 7 bits and experts at 3–3.5 bits.
- **Quant choice on VENE (Flash Next), KL vs BF16 on 21 cases, decode / prefill path:**

  | quant | KL | top-1 | decode vs 3.18 |
  |---|---|---|---|
  | 3.18 bpw (working quant, size parity with Strata's IQ3_S) | 0.166 / 0.158 | 0.900 | — |
  | 3.68 bpw | 0.088 / 0.086 | 0.920 | sampled ms per token +11…+18 % |
  | 5.05 bpw | 0.052 / 0.051 | 0.943 | 0.65–0.75× t/s (VRAM / PCIe-bound) |

  3.18 vs Strata's IQ3_S at the same size: KL 0.0948 vs 0.1428 (9 cases, WORKPLAN 3.0). The owner's quant decision
  (3.18 vs 3.68) is open in STATUS.
- **Pitfall:** one bad case (code_4097) dominates means; report per-case and "without outliers" alongside the mean.

## CPU tier: Q4L (4.5-bit, 32-weight blocks, 16-entry int8 codebook)
- **Kernel:** `pshufb` codebook lookup + AVX-VNNI, rows read once for all T rows, persistent spin pool: 89 µs per
  expert on 6 threads (i5-12400F, DDR4-3200; cpu LOG L-001), about one PCIe copy of a 3.5-bit EXL3 expert (~94 µs).
- **Encoding:** learned per-matrix codebooks −7 % weight error (quant L-001); importance-weighted scale search −12 %
  (quant L-002). Plain-weight error of 4.5-bit Q4L is below the 3.5-bit EXL3 experts'.
- **GPTQ into Q4L with pooled per-layer Hessians:** worse KL than RTN at 1 % damping (quant L-003): the pooled Hessian
  is dominated by hot experts' inputs. 30 % damping got near-neutral (CPU tier on layers 0–11: KL 0.0799 vs 0.0784
  without the tier).
- **Engine verdict:** the CPU tier stays opt-in on VENE (expert-cache.md); the encoder work feeds the Phase 3 quant
  kit.

## Current choice (owner, 2026-11-16)
- VENE runs the **unsloth UD-IQ3_XXS GGUF** for the foreseeable future (21-case KL 0.131 vs EXL3 3.18's 0.166 and
  Strata's GSQ IQ3_S 0.184 at the same size, archive Phase G). No quant work on the current plan.
