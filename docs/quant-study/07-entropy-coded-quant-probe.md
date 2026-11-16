# Probe: entropy-coded uniform quantization vs unsloth's IQ formats (weight error only)

2026-11-16, owner question ("can the lossless-packing ideas be the basis of a quantization scheme?"). A first
viability probe, **not a quality result**: it measures weight error against the BF16 checkpoint, not KL. The model is
fixed on the current plan (unsloth UD-IQ3_XXS); this belongs to the parked quant kit.

## Setup

- Same weights: Qwen3.8 Flash Next BF16 checkpoint vs unsloth's UD-IQ3_XXS GGUF encoding of the **same** expert
  matrices (decoded with our own dequantizers' tables; correlation with BF16 0.967–0.997 confirms the mapping).
- Layers 30 (gate / up IQ3_XXS) and 21 (gate / up IQ2_S), both with IQ4_NL down; 16 well-routed experts each
  (calibration counts 18,794–162,467 rows).
- **ecsq:** uniform quantizer, step = α × RMS of each 256-weight block (F16 block scale, 0.0625 bpw), plain
  round-to-nearest (no importance weighting, no rate-distortion rounding), codes Huffman-coded per tensor; α solved
  so the size equals unsloth's bits per weight exactly.
- Error: relative MSE, plain and weighted by each input channel's mean squared activation (our calibration
  statistics, 524k tokens; unsloth tuned its encodings with its own importance matrix).

## Results (weighted relative error at equal bits per weight)

| Matrix | unsloth | ecsq + Huffman | fixed-rate uniform | GPU-friendly window + escapes |
|---|---|---|---|---|
| L30 gate, IQ3_XXS 3.06 bpw | 0.0346 | 0.0249 (**−28 %**) | 0.0410 (+18 %) | 0.0870 (+152 %) |
| L30 up, IQ3_XXS | 0.0345 | 0.0249 (**−28 %**) | 0.0403 (+17 %) | 0.0869 (+152 %) |
| L30 down, IQ4_NL 4.5 bpw | 0.00585 | 0.00323 (**−45 %**) | (4.06 bpw: 0.0131) | 0.00559 (−4 %) |
| L21 gate, IQ2_S 2.56 bpw | 0.0665 | 0.0493 (**−26 %**) | (2.06 bpw: 0.122) | 0.130 (+95 %) |
| L21 up, IQ2_S | 0.0661 | 0.0491 (**−26 %**) | (2.06 bpw: 0.122) | 0.129 (+95 %) |
| L21 down, IQ4_NL | 0.00572 | 0.00320 (**−44 %**) | (4.06 bpw: 0.0123) | 0.00554 (−3 %) |

Plain (unweighted) error tells the same story. Read as bits (error ∝ 2^−2R): ecsq matches unsloth's error at
~0.22 (IQ2_S), ~0.24 (IQ3_XXS) and ~0.43 (IQ4_NL) bits per weight **less** — roughly 8–9 % fewer expert bytes.

## What it means, and what it does not

- **Consistent with theory:** IQ3_XXS's lattice beats plain fixed-rate uniform (+17–18 %); entropy coding beats both.
- **The fast fixed-width code does not carry it:** at 2.5–3 bits the code entropy is already ~2.5–3.0 bits, so a
  narrow window + escapes cannot work (+95–152 %). The gain needs real variable-length decoding.
- **Overheads not counted:** random access to variable-length codes costs ~0.1 bit per weight (per-group offsets,
  quant-study 06), which takes back roughly a third to a half of the 3-bit gain.
- **The hard part is the decode:** cached experts are read from VRAM by bandwidth-bound GEMVs; a serial Huffman
  decode (~200 GB/s on the 3090 in quant-study 06) is far slower than reading IQ blocks directly. It needs a tiled,
  interleaved decode fused into the GEMV (the rANS-tiling paper, arXiv 2606.15789, reports 1.0–1.2× of CUTLASS). For
  PCIe staging alone, fewer bytes are a direct win.
- **Not shown:** KL. Weight error is a proxy; the quantizer here is untuned (plain rounding) — tuning could add,
  KL could subtract.

## Next test, if pursued

KL of a substituted model: ecsq-quantized experts (dequantized back to BF16) in a reference forward pass on the
21 cases, against unsloth's IQ experts at equal bits.

## Reproduce

`python3 bespoke-infer/tools/ecsq_test.py LAYER 16 [path/to/gguf_tables.cuh]` on VENE (reads the BF16 checkpoint,
the UD-IQ3_XXS GGUF and `/mnt/barbara/bespoke/stats/calib-v0`; ~5 min per layer on the CPU). Logs in
[07-results/](07-results/).

## Follow-up (same day): trellis, fixed-size groups, IQ4_XS

`tools/ecsq_test2.py`; EXL3 weights reconstructed with `bespoke exl3 dump` from our EXL3 3.18 checkpoint (its
experts are 3.0 bpw + F16 row / column scales = 3.03). Weighted error relative to unsloth's encoding of the same
16 experts:

| Matrix (unsloth format) | EXL3 trellis 3.03 bpw | ecsq variable groups, same bpw | ecsq **fixed-size groups** (rate-controlled), same bpw |
|---|---|---|---|
| L30 gate (IQ3_XXS 3.06) | **−36.7 %** | −28.0 % (at 3.00: −22.3 %) | −21.1 % (at 3.00: −14.9 %) |
| L30 up (IQ3_XXS 3.06) | **−36.4 %** | −27.8 % (at 3.00: −22.1 %) | −20.8 % (at 3.00: −14.6 %) |
| L30 down (IQ4_NL 4.5) | (3.03 bpw: +233 %) | −44.8 % | −40.1 % |
| L47 gate (**IQ4_XS** 4.25) | — | −25.0 % | −17.9 % |
| L47 up (IQ4_XS 4.25) | — | −22.6 % | −15.0 % |
| L47 down (IQ4_NL 4.5) | — | −28.2 % | −22.1 % |

- **Trellis wins at 3 bits:** EXL3's fixed-rate trellis code beats both entropy-coded variants by a wide margin, and
  it is the GPU-friendly route (fixed rate, decoded in our own kernels since the EXL3 era).
- **Fixed-size groups keep about two thirds of the entropy-coding gain:** every 256-weight group gets the same bit
  budget and the encoder picks the group's step to fit — fixed addresses, no offset index, groups decode
  independently.
- **The IQ4_NL gain is partly IQ4_NL's 0.5-bpw scales:** against IQ4_XS (same codebook, cheaper scales) the gain is
  −23 to −25 %, about the same ~0.2 bits as at 2.5–3 bits; against IQ4_NL it varies by layer (−28 % at L47, −45 % at
  L30).
- **Allocation is a separate lever:** our EXL3 3.18 experts beat IQ3_XXS per weight, yet the UD-IQ3_XXS bundle had
  the better model KL (0.131 vs 0.166) — UD gives the down projections 4.5 bpw (3 bits there is 3–5× the error) and
  other tensors more bits. A better coder *with* UD's allocation is the combination to test (KL), not "everything at
  4.5 bpw" (larger than the bundle).
