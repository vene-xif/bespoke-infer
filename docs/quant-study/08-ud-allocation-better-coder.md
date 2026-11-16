# Idea: UD's bit allocation with a better coder

2026-11-16, owner. **Status: idea, recorded for the quantization track** — the owner's direction: Bespoke *will* move
on to quantization once enough inference-time improvements are in (WORKPLAN "Future: quantization track"). Nothing
here is scheduled before that.

## The idea in one paragraph

A quantized model's quality depends on two separable things: **how many bits each tensor gets** (allocation) and
**how well each tensor is coded at its bits** (the coder). Unsloth's UD-IQ3_XXS has the better allocation — down
projections at 4.5 bpw, gate / up at 2.56–3.06 bpw, dense tensors at Q6_K / Q8_0 — which is why it beats our EXL3
3.18 on model KL (0.131 vs 0.166 at the same size) even though its per-weight coding is clearly worse. Keep UD's
allocation (or a measured refinement of it) and replace the coder with a better one: **trellis (EXL3 / QTIP-style)**
where a fast fixed-rate GPU decode is needed, **entropy-coded uniform in fixed-size groups** where it is not. Expected:
lower KL than UD-IQ3_XXS at equal size, or equal KL at fewer bytes (fewer bytes = less PCIe staging, more expert
cache slots).

## Lineage (how we got here, all 2026-11-16)

1. **pk12** (cuda L-115, quant-study 02): the n-gram table packed losslessly — a group base exponent + 4-bit offsets.
2. **Lossless float ladder** (quant-study 05 / 06): why BF16 exponents carry ~2.6 of their 8 bits; pk4 → pf3z →
   Huffman, tested bit-exact on 1.55B values; entropy coding is within 0.03–0.04 bits of the entropy, the real cost is
   random access.
3. **Float inventory of the bundle** (WORKPLAN Q2 / Q3): the bundle is 99 % quantized; lossless float packing has
   little to grab there — the owner asked whether the packing ideas could found a quantization scheme instead.
4. **Entropy-coded quantization probe** (quant-study 07): on the same BF16 experts, uniform quantization + Huffman beats
   unsloth's IQ formats at equal bits by 22–28 % (2.5–3 bpw) and 23–45 % (4–4.5 bpw) in importance-weighted weight
   error (≈ 0.2 bits per weight); a fixed-width window + escapes cannot carry it at these rates.
5. **Follow-up** (quant-study 07): EXL3's trellis code beats both (−36 % vs IQ3_XXS at ~3 bpw); entropy coding in
   rate-controlled fixed-size groups keeps ~2/3 of its gain with fixed addresses; the IQ4_NL gain was partly IQ4_NL's
   0.5-bpw scales (vs IQ4_XS: −23 to −25 %). And the observation that turned it into this idea: EXL3 3.18 is the
   better coder but the worse model, because of allocation.

## What we know and what we do not

| Known (measured) | Not known |
|---|---|
| Per weight, at ~3 bpw: EXL3 trellis −36 %, ecsq −22..−28 %, ecsq fixed groups −15..−21 % vs IQ3_XXS | Model KL of any of these at UD's allocation |
| The gain is ~0.2 bits per weight at every rate tested (2.56–4.5) vs a good same-rate format | Whether UD's allocation is optimal for a different coder (it was tuned for IQ formats) |
| Down projections at 3 bpw have 3–5× the error of IQ4_NL at 4.5 | Allocation sensitivity per tensor kind (KL per bit) |
| EXL3 decodes at GEMV speed on our GPU (the EXL3-era engine) | Decode cost of fixed-group entropy coding inside a GEMV |

## Lossless parts of a quant (owner, 2026-11-16)

Whatever coder the quantized tensors get, the parts a quant leaves at 16 bits — or quantizes lossily today — take
the **lossless BF16 ladder** (quant-study 06) instead:

- **Token embedding** (248,320 × 2,560 BF16 ≈ 1.27 GB; EXL3 keeps it at 16 bits by default, `--embed_bits`, or
  trellis-codes it lossily): read one row per token, the n-gram table's access pattern — pk4 (~76 %, any row, no
  index, the cheapest decode) or 4 KiB Huffman row pages (~67 %, L1's layout) when it lives on disk / in RAM;
  exact, so no calibration effect on the layers after it.
- **N-gram (PLE) table**: lossless (pk12 / L1's Huffman pages), never EXL3's default lossy `--ngram_bits`.
- **Vision tower** (BF16 by default): pf3z, as D4 V8.
- **MTP layers when kept unquantized** (`--mtp_bits 16`), and any other BF16 tensor kept exact: the ladder applies.
- **Router and float vectors**: exact BF16 / F32 (WORKPLAN Q2) — EXL3 stores the router F16, the same rounding.
- Not worth it: the trellis bits themselves (fixed-rate codes use their bits fully, ~uniform) and the F16 `suh` /
  `svh` scales (~1 % of a tensor, mantissas incompressible: ~0.1–0.2 % saving).

## First experiments (when the track starts)

1. **Allocation readout:** the exact per-tensor formats / bpw of UD-IQ3_XXS (tools/gguf_inventory.py does it).
2. **EXL3 at UD's allocation:** quantize the experts with the EXL3 pipeline at per-tensor bitrates matching UD (down
   ~4.5, gate / up ~2.5–3.1, dense ~6.5 / 8.5); 21-case KL vs UD-IQ3_XXS at equal size. Needs the EXL3 quantizer
   understood in detail (quant-study 09) and its calibration (Hessians) on our corpus.
3. **Allocation search:** KL sensitivity per tensor kind and layer (bits where KL per byte is highest), then re-allocate
   at constant size.
4. **Entropy-coded variant** only where trellis does not apply (CPU-tier encodings, storage / transfer formats).
5. Engine: the expert path must read the chosen coder (EXL3 kernels exist from the EXL3 era; mixed per-tensor rates
   need checking).

Pointers: quant-study 06 / 07, tools `ecsq_test.py`, `ecsq_test2.py`, `bespoke exl3 dump`.
