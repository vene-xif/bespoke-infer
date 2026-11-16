# Lossless BF16 packing: the technique and its size / speed ladder

> **Superseded for the ladder itself by [06-lossless-float-ladder.md](06-lossless-float-ladder.md)** (every rung
> implemented and verified bit-exact on CPU and GPU, five data sets, decode speeds measured). This file keeps the
> mechanism, the analysis and the literature; its ladder numbers were analytical estimates.

2026-11-16, with the owner. Status: **analysis and design only.** Two rungs exist in code: pk12 (n-gram table, cuda
L-115 / quant-study 02) and hcpk13 (HC weights, quant-study 03). The other rungs are measured on real data and
described here, but not built. Read this before packing any BF16 (or bf16-exact f16) data.

All sizes below are **exact (lossless)** re-encodings: decode returns the original bits, so model outputs cannot change.

## 1. What a BF16 value spends its bits on

```
 s  eeeeeeee  mmmmmmm        value = ±1.mmmmmmm × 2^(eeeeeeee − 127)
 1     8         7
```

Measured information content per field (bits per value):

| Field | Stored | Vision tower (444M values) | n-gram table (128M-value sample) |
|---|---|---|---|
| Sign | 1 | 1.0000 | 1.0000 |
| Mantissa | 7 | 6.9723 (6.932 given the exponent) | 6.9722 (6.921 given the exponent) |
| Exponent, as "steps below the row's max" (160-value rows) | 8 | 2.648 | 2.558 |
| **Floor** (sign + mantissa given exponent + exponent + one row byte) | 16 | **10.63 bits = 66.4 %** | **10.53 bits = 65.8 %** |

Sign and mantissa are essentially incompressible. All of the redundancy sits in the exponent.

## 2. Why the exponent is redundant (the mechanism)

The exponent field can express ~250 powers of two; a row of weights uses about 10. Share of values by how many
exponent steps they sit below their row's largest exponent (vision tower; the n-gram table looks the same):

```
step:    0      1      2      3      4      5      6      7      8      9     10
share:  4.3%  21.7%  29.1%  20.8%  11.7%   6.1%   3.1%   1.6%   0.8%   0.4%   0.2%
ratio:                             ×0.57  ×0.52  ×0.51  ×0.50  ×0.50  ×0.50  ×0.50
```

- The top 2–4 steps hold the bulk of the distribution (values of the order of the row's typical magnitude).
- **Below that, every step holds exactly half as many values as the one above.** Near zero, any smooth distribution
  centred on zero has a locally constant density, and each exponent step down covers an interval half as wide
  (2⁻ᵏ⁻¹…2⁻ᵏ of the scale), so it catches half as many values. This follows from smoothness alone, not from the model,
  which is why every BF16 weight family measured here behaves alike (n-gram embeddings 2.56 bits, tower 2.63–2.66 per
  tensor kind, HC weights 2.90 in 32-groups).
- The halving tail also fixes the **exponent spread inside a group**: in 160 values the smallest one lands ~9 steps
  below the largest (measured median 9, p90 12, p99 15–16). Spread grows only logarithmically with group size.
- Exact zeros (exponent field 0) and subnormals break the spread; real weights have almost none (1 exact zero in the
  tower, none in the n-gram table, 84 in the HC weights).

## 3. Where the gap to the floor goes

Two separate costs:

1. **Coding inefficiency:** a fixed-width exponent field (4 bits in pk12) where the information is ~2.6 bits.
   Entropy coding fixes this almost completely — Huffman on "steps below the row max" averages 2.681 / 2.594 bits on
   tower / n-gram, **within 0.03–0.04 bits of the entropy**. ANS or arithmetic coding can only recover those last
   0.03 bits.
2. **Fixed-size units for random access:** variable-length rows padded to a fixed budget waste the slack, and
   over-budget rows must spill. **This is the real cost of random access**, and the main design lever is the
   granularity at which the size is fixed.

## 4. The ladder

Sizes are % of BF16; "n-gram" = the PLE n-gram table sample, "tower" = the Qwen3.8 vision tower (mmproj BF16).

| Rung | Format | n-gram | tower | Decode per value | Parallel decode | Random access | Status |
|---|---|---|---|---|---|---|---|
| **R0** | raw BF16 | 100 % | 100 % | none | yes | any value | — |
| **R1 hcpk13** | per 32 values: base exponent, 5-bit offsets, sign / mantissa byte; **no exception path** | — | — (HC: 82.8 %) | add + shift | yes, fully | any 32-group | designed + verified (quant-study 03); engine opt-in L-115 (exact, no speed gain) |
| **R2 pk12** | per 160 values: base = row min, 4-bit offsets, sign / mantissa byte; rows with spread > 15 raw in a side store | 75.5 % | 75.7 % | add + shift | yes, fully | any row (fixed 241 B) | **in use** (n-gram table, 78 GB) |
| **R3 PFOR-3** | per 160 values: base = row max, 3-bit "steps below max" 0–6, code 7 = escape; escaped values' steps in a 4-bit list after the row | 70.3 % (pages) | 69.9 % (tiles, computed from the 3.17 % escape rate) / 71.8 % (pages) | shift + mask; escapes patched (prefix popcount of the escape code) | yes (fixed-position fields) | rows within a fixed-budget page, or tiles | measured |
| **R4 Huffman, pages** | Huffman on "steps below row max", one shared table; R rows per page, page budget fixed, 12-bit row offsets inside; over-budget pages spill | 67.4 % (64-row pages) | 70.0 % (per-tensor tables) | table lookup + shift + add, serial within a row | across rows / pages; inside a row needs stored bit offsets (DFloat11-style) | any row: page = row / R, then offset | measured |
| **R4′ Huffman, tiles + index** | as R4, variable-length tiles, one 32-bit offset per tile | — | ~67.1 % | as R4 | across tiles; inside, as R4 | any tile | measured (index cost ~0.003 bits / value at ~10k-value tiles) |
| **R5 floor** | ideal entropy code, no random-access cost | 65.8 % | 66.4 % | — | — | — | bound |

Full measurements (fixed budgets at the best percentile, spills costed as a pk12 copy plus the slot):

| Scheme | n-gram | tower |
|---|---|---|
| PFOR-2 (2-bit, escape list), fixed rows | 87.1 % | 90.5 % (too many escapes: 28 %) |
| PFOR-3, 8-bit escape list, average / fixed rows | 70.6 / 72.2 % | 70.6 / 73.3 % |
| PFOR-3, 4-bit escapes, pages of 1 / 16 / 256 rows | 71.0 / 70.5 / 70.3 % | 72.1 / 72.0 / 71.8 % |
| PFOR-4 (= pk12 anchored at the max), fixed rows | 75.6 % | 75.6 % |
| Huffman, variable rows | 66.5 % | 67.1 % |
| Huffman, fixed rows | 68.8–69.3 % | 70.7–72.0 % |
| Huffman, pages of 4 / 16 / 64 / 256 rows | 68.2 / 67.7 / 67.4 / 67.2 % | 71.6 / 71.3 / 71.1 / 70.8 % |
| Huffman, per-tensor tables, 64-row pages | — | 70.0 % |

**Why pages work on the n-gram table but less on the tower:** n-gram rows vary randomly in coded length, so a page's
total converges (√R averaging) and spills fall to 0.06 % at 64 rows. Tower rows vary *systematically* (by tensor and
by output row), which averaging cannot remove: ~1–2 % of pages keep spilling. Per-tensor tables help (71.1 → 70.0 %);
for weights the better answer is R4′ — a GEMM reads tiles, not rows, so a per-tile offset index is enough.

### Huffman code used (both data sets)

Steps below the row max → code length: 0 → 5, 1 → 2, 2 → 2, 3 → 2, 4 → 3, 5 → 5, 6 → 5, 7 → 6, then +1 bit per
step (8 → 7 … 14 → 13). A length-limited variant (max 8 bits + an escape with the raw step) lets one 256-entry table
decode every code: `(symbol, length) = T[next 8 bits]`.

## 5. What each rung is good for

- **R1 (hcpk13-style, no exceptions):** GEMV / GEMM operands decoded in registers where any branch or side lookup
  hurts; small groups (32) keep every group within a 5-bit spread. Highest size, simplest kernel. Pays only where the
  read is bandwidth-bound (L-115: the HC kernels were latency / L2-bound, so 17 % fewer bytes bought nothing).
- **R2 (pk12):** random-access rows of host- or disk-resident data with a trivial decode on CPU or GPU — the n-gram
  table. Decode ≈ free; exceptions are whole rows, rare (≈1 %).
- **R3 (PFOR-3):** the middle: two thirds of R4's gain with a fixed-position decode. Candidates: GPU-side weights or
  tables where a warp must decode values independently (vision tower tiles, an n-gram hot set in VRAM), and SIMD CPU
  decode.
- **R4 (Huffman pages):** largest random-access data where a few hundred ns of serial decode per row is free — the
  disk-resident n-gram table (78 → ~69 GB; but the drive is IOPS-bound, L-160, so the gain is disk space and page-cache
  reach, not read speed), archives, prompt-cache spill files, checkpoints.
- **R4′ (Huffman tiles + index):** weights streamed through a GEMM when bytes are the bottleneck (PCIe- or
  DRAM-bound streams); needs DFloat11-style per-thread bit offsets for warp-parallel decode inside a tile.

## 6. Measured dead ends (do not re-try without new evidence)

| Idea | Gain | Verdict |
|---|---|---|
| Code the mantissa given its exponent | 0.04–0.05 bits / value | not worth a table |
| Code the exponent given its column (input channel) | ≤ 0.04 (tower), 0.000 (n-gram) | not worth it |
| Code the exponent given the previous value | ≤ 0.004 | none |
| ANS / arithmetic instead of Huffman | ≤ 0.03–0.04 | only with an existing ANS path |
| Per-tensor Huffman tables (code length) | 0.011 (tower) | helps fixed budgets (above), not the code |
| PFOR-2 (2-bit fields) | worse than pk12 | the top 3 steps hold only ~71 % |

The ~66 % floor is therefore real in practice: at most ~0.1 bits / value of further structure was found.

## 7. Literature (read 2026-11-16; all sources opened, numbers as the papers state them)

Everyone in this space starts from the same observation: ~2.6 bits of exponent entropy, sign and mantissa
incompressible. They differ in where they pay for random access and how they decode on a GPU. Mapped onto the
ladder:

| System | Rung | Format | Random access / parallel decode | Reported | Source |
|---|---|---|---|---|---|
| **ZipServ** (ASPLOS '26) | **R3** | per weight matrix, a contiguous window of the 7 most frequent exponents → 3-bit codes 001–111; **000 = outlier**, stored as a full BF16 value in a fallback buffer; the 3-bit codes stored as three 64-bit bit-planes per 8×8 tile ("triple bitmap") | fixed-length: each thread finds its value and its buffer offset with `__popc` on the bitmaps; **fused into the tensor-core GEMM** (ZipGEMM, `mma.sync`) | window covers 96–97 % of weights; models at 71.1–72.4 %; decode GEMM 1.31× (avg) / 1.71× (peak) over cuBLAS on RTX 4090, 1.36× on L40S; prefill decode overhead ~2–4 % of GEMM time | arXiv 2603.17435; github.com/HPMLL/ZipServ_ASPLOS26 |
| **Unweight** (Cloudflare TR, Apr 2026) | R2 / R4′ | per tensor: 16-exponent palette; a 64-wide tile row containing any non-palette exponent is a **verbatim row** (raw exponent bytes, located by popcount on a per-tile u64 bitmask); other rows Huffman-coded over the palette only, **flat single-lookup table** (2^L entries, L ≤ 15, no escapes); sign+mantissa bytes verbatim; per tile: start bit, verbatim offset, bitmask; `u16 row_end_offsets[64]` per tile | per-row bit offsets give row-parallel decode; three pipelines chosen per projection and batch size: full decode → cuBLAS, Huffman decode → fused matmul, or a **4-bit palette index transcode** (12 bits/value, pk12-sized) → fused matmul (WGMMA, Hopper) | ~30 % smaller MLP weights (Llama-3.1-8B), ~20 % total VRAM | research.cloudflare.com/papers/unweight-2026.pdf; github.com/cloudflareresearch/unweight-kernels |
| **DFloat11** | R4′ | per-model Huffman on exponents, hierarchical 8-bit lookup tables (4–8 sub-tables, ~2.3 KB), sign+mantissa raw | per-thread 5-bit gap array (start-bit offsets) + block output positions; two-phase kernel (count, Blelloch prefix sum, decode); decodes to HBM, then cuBLAS | ~70 % of BF16 | arXiv 2504.11651 (as summarized in the Unweight TR) |
| **"Approaching the Shannon bound"** (Tan et al., Jun 2026) | R4′ with ANS | rANS, 12-bit frequency tables, one shared codebook per layer; **tiles aligned to the GEMM tiling** (32×128 on A100, 64×256 on H200), a 4-byte offset per tile; inside a tile each warp lane owns its own rANS state and substream (interleaved rANS) | fused: warp 0 decodes tile k+1 into shared memory while the GEMM runs on tile k (double buffering) | BF16 within 0.1–0.2 bits of entropy (finite-precision tables); metadata 0.008–0.017 bits/weight; 1.1–1.6× end-to-end (A100, H200) | arXiv 2606.15789 |
| **NeuralZip** (Oct 2026) | R4 + | Huffman codebooks shared across chunks with similar exponent histograms (Jensen–Shannon clustering, chunks ≤ 256 KiB); adds up to 254 **packed symbols for frequent adjacent exponent pairs** | chunk-level; GPU path decodes per transformer block | pairs lower exponent entropy by 0.007–0.235 bits, 4-tuples by 0.016–0.429 (their models, raw exponents); GPU memory −27.5 % | arXiv 2610.09916 |
| **ZipNN** | R4 (storage) | byte grouping + Huffman, raw fallback | host-side only | ~67 % | arXiv 2411.05239 |
| **DietGPU** | R4 (transfer) | GPU rANS on float exponents | chunked; reported ~44 % of peak bandwidth on L40S (ANS state divergence, per the Unweight TR) | — | github.com/facebookresearch/dietgpu |
| **ECF8** (Oct 2025) | FP8 variant | entropy-coded FP8 exponents; claims exponent concentration follows from α-stable SGD noise; a bound "around FP4.67" | GPU decode | 26.9 % memory saving, up to 671B models | arXiv 2510.02676 (abstract) |
| **ENEC** (Mar 2026) | R3-like | block-based fixed-length coding, "hierarchical halving bit-packing", prefix sums | Huawei Ascend NPU | 1.12× better ratio than nvCOMP | arXiv 2604.03298 (abstract) |

How their findings relate to ours:

- **ZipServ is R3** with a per-matrix window and a 16-bit outlier; our per-row "steps below the max" window with a
  4-bit escape measures 69.9–70.3 % against their 71–72 % — and they show R3 **pays in the decode GEMM on consumer
  GPUs** (RTX 4090 / 5090), the closest hardware to VENE's 3090.
- **NeuralZip's pair packing does not transfer to row-anchored codes:** their gains come from raw exponents, where a
  pair carries the local scale. Coded as "steps below the row max", our neighbour dependence is ≤ 0.004 bits (§6).
- **The ANS paper is R4′ done with ANS**, fused, within 0.1–0.2 bits of entropy (our Huffman: 0.03–0.04 above the
  entropy, so ANS buys nothing here).
- **Unweight's verbatim rows and 4-bit palette transcode** are pk12's exception rows and pk12's own 12-bit size,
  arrived at independently; its flat lookup table (no escapes) is the length-limited table of §4.

Not applicable: **EntQuant / Float8@2bits** (arXiv 2601.22787) is lossy (FP8 + entropy coding). **Spherical-coordinate
embedding compression** (arXiv 2602.00079) is error-bounded to float32 epsilon, not bit-exact, and needs unit-norm
vectors. **Huff-LLM** (arXiv 2502.00922) needs custom decoder hardware (FPGA / accelerators).

## 8. How the sources were read

arXiv abstract pages and `arxiv.org/html/…` load as text. NeuralZip has no HTML rendering (404) and the Unweight TR
is a PDF only; the web fetcher's text extraction failed on both PDFs, so they were read as page images from the
downloaded files. DFloat11's details are from the Unweight TR's related-work section, not from the paper itself.

## 9. Reproduce

Scripts in `bespoke-infer/tools/` (numpy; run on VENE, read-only):

```bash
python3 bespoke-infer/tools/bf16_exp.py   /mnt/chonker/projects/Strata-data/mmproj/mmproj-Qwen3.8-Flash-Next-BF16.gguf 160
python3 bespoke-infer/tools/bf16_why.py   /mnt/chonker/projects/Strata-data/mmproj/mmproj-Qwen3.8-Flash-Next-BF16.gguf
python3 bespoke-infer/tools/bf16_schemes.py gguf /mnt/chonker/projects/Strata-data/mmproj/mmproj-Qwen3.8-Flash-Next-BF16.gguf
nice ionice -c3 python3 bespoke-infer/tools/bf16_schemes.py ngram /mnt/barbara/bespoke/models/flash-next-ngram-bf16/ngram-bf16.bin 4 200000
python3 bespoke-infer/tools/bf16_pages.py  gguf|ngram ...   # page budgets (same arguments as bf16_schemes.py)
python3 bespoke-infer/tools/bf16_tensor.py gguf FILE        # per-tensor Huffman tables
```

The n-gram sample is 4 chunks of 200,000 rows spread evenly over the 102 GB file (~128M values).
