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
