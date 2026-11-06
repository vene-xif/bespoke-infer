# LOG: model (Flash Next CPU reference forward, O3′)

> Progress artifact (DESIGN §5.4a). Append-only.

## Summary of closed paths

None.

---

## L-001 · End-to-end check of the CPU reference against the published BF16 references

- **Date:** 2026-11-06
- **Change:** First `bespoke ref-forward`: embedding ×4 streams, gated residuals (hyper-connections), PLE with the
  official BF16 n-gram table (rows fetched by range for these cases), 36 Gated DeltaNet layers (recurrent form,
  sigmoid output gate), 12 attention layers (sigmoid output gate, partial RoPE; QSA is dense at ≤ 2048 tokens),
  MoE 512×top-10 + shared expert, final mixer, 6-bit head. f32 activations, f64 reductions, layer-major.
- **Hypothesis:** if our reading of `qwen4_exp` is right, KL vs the BF16 references is at quantization level
  (≈ 0.02–0.1 at 3.5–7 bits); a structural mistake gives KL ≫ 1.
- **Setup:** `vene` CPU (i5-12400F), pinned quant `3.68bpw_h6_ng8`, cases `arithmetic_65` (55 scored) and
  `en_prose_129` (129), commit 3bb0c42. ~6 min per case.
- **Result:** arithmetic_65 KL 0.0189, top-1 0.818, EAR 0.937; en_prose_129 KL 0.0511, top-1 0.868, EAR 0.907.
  All rows KL 0.0415, p99 0.343, top-1 0.853, EAR 0.916. For scale, the published XeStrata 3.05 bpw candidate on
  the same cases: 0.0389 / 0.0742. No non-finite values.
- **Verdict:** ADOPTED (as the reference for GPU work)
- **Why:** fidelity at quantization-noise level, better than a lower-bitrate quant on the same rows. Not yet tested:
  QSA block selection (needs > 2048-token cases: code_4097, natural_4097, nitinpanj long4k).
- **Reopen if:** long cases show a QSA mismatch, or the GPU path disagrees and the CPU side is at fault.
- **Commit:** 3bb0c42
