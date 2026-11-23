# aux1 Inkling 2 core — optimization plan (state 2026-11-23)

Where the time goes, why, and what to try next, with the evidence for each claim. Sources: `engine/LOG.md`
(L-007 .. L-013), `bespoke-infer/kernel-kb` (platform `gfx803`), and the profiles quoted below (`AUX_PROF=1`,
`bench-mmv`, `bench-depth` on aux1). Update this file as items land or die; record attempts in LOG + kernel-kb.

## 1. Roofline and the gap

**Decode, one sequence** reads ~3.2 GB of weights per token: attention projections + router 1.34 GB (48 slot
visits x ~28 MB), experts 1.27 GB (8 x ~3.3 MB x 48), loop control gates 0.23 GB (24 visits x 9.4 MB), head 0.32 GB.
The layer split makes the two cards run one after the other for a single stream, so the floor is
3.2 GB / 256 GB/s = **12.3 ms/token (~81 tok/s)**. Measured: **63 ms/token** (~20 % of the roofline).

Profile at depth 0 (ms per token; before the barrier groups of L-013, which took 65.4 -> 63.1):

| Bucket | ms | Achieved | Floor at 256 GB/s |
|---|---|---|---|
| expert gate_up mat-vecs (IQ2_S / IQ2_XS / IQ2_XXS / IQ3_XXS) | 14.8 | ~45 GB/s | 2.6 |
| expert down mat-vecs (NVFP4 / IQ4_NL) | 8.5 | ~67 GB/s | 2.2 |
| head (Q5_K, 318 MB) | 5.1 | ~62 GB/s | 1.2 |
| q / gate / o projections (Q8_0 / Q6_K) | ~8.7 | 90-140 GB/s | ~4 |
| router (F32), k / v / rel / sink | ~4 | 25-60 GB/s | ~0.5 |
| small ops: depth mix, convs, loop controls, norms, top-k, SiTU, combine, residuals | ~13 | latency | ~0 |
| GPU idle at barriers (~1,400 dispatches/token) | ~8 | — | 0 |

**Batched decode, 8 sequences:** ~50 distinct experts per slot visit -> ~9.8 GB per step, both cards in parallel:
floor ~19 ms/step (~420 tok/s); measured 234 ms/step (34 tok/s, ~8 %).
**Prefill:** ~8.7 GFLOP/token, 12.3 TFLOPS for two cards: floor ~1,400 tok/s; measured 95-116 tok/s (~7 %); the
grouped expert GEMM runs at ~0.9 TFLOPS (15 % of one card).
**Depth:** KV reads at 131k add ~9 ms/token at the floor (q8), measured +30 ms.

## 2. Why the IQ expert mat-vecs are slow (the main item)

- **Format cost.** IQ2_* / IQ3_XXS store each 8 (IQ3: 4) weights as an index into a codebook (256-2048 entries),
  plus sign bits (IQ2_XS / IQ2_XXS / IQ3_XXS: a 7-bit index into a sign table), a 4-bit scale per 32 and an f16 per
  256 (ggml `dequantize_row_iq2_*`, our `shaders/dq.glsl`). Decoding 8 weights is: unaligned byte field extraction,
  grid lookup (8 bytes), sign fetch, two-level scale, 8 byte->float conversions, 8 sign flips, 8 FMAs:
  ~8-12 instructions per weight; plain 4-bit formats need ~3-4.
- **The card's balance.** gfx803: 36 CU x 64 lanes x 1.36 GHz = ~3.1 T lane-instructions/s against 256 GB/s. At
  ~2.75 bits per weight memory delivers ~745 G weights/s, so the budget is ~4 instructions per weight. There is no
  packed fp16 and no int8 dot product (kernel-kb `hardware/gfx803/device.md`), so every weight is its own convert +
  FMA. CUDA / RDNA hide this with dp4a / dot4 (4 MACs per instruction) and more ALU per byte (3090: ~38 FLOP/byte
  vs ~24 here); llama.cpp's MMQ path expands IQ weights to int8 for exactly that.
- **Measured.** `bench-mmv` (kernel-kb `records/2026-11-23_inkling2-mmv3-row-staging_attempt01.md`): staging the
  raw row bytes into LDS alone reaches 120-145 GB/s; decoding cuts that to 37-50 GB/s. Knock-outs: removing the
  codebook lookups +0-13 %, constant x +15-20 %. The RADV ISA (`RADV_DEBUG=shaders`) showed the staging loop waiting
  on each load and the decode loop stalling on its own activation loads (fixed in mmv4, which helped Q8_0 / NVFP4,
  not IQ). Best IQ2_S kernel today: the naive `mmv` (one wave per row, global byte loads) at ~49 GB/s.
- **mmv5 (2026-11-23, rejected as written).** One lane per 32-weight group (2-4 groups per lane), block scales once
  per group, x staged once per workgroup in LDS, codebook in LDS amortized over 1-8 row blocks, row sums by shared
  float atomics. Correct (selftest, all four IQ formats) but **23-31 GB/s**, half the naive kernel. Likely reasons
  (not yet confirmed with ISA): each lane issues ~7 tiny loads (u8 / u16) per group at a 82-98 byte stride, so one
  load instruction touches up to 64 different cache lines (the naive kernel's lanes read consecutive bytes of one
  row); and per-lane work grew while lanes per row fell.

### Ideas to fix (in order)

1. **Coalesced field loads.** Keep lane-per-group decoding but load the superblock fields cooperatively: lanes read
   whole 16-byte quads of the rows into LDS (mmv4's staging, measured at 120-145 GB/s), then each lane decodes its
   group from LDS with aligned word reads (`s8x8`-style funnel shifts), one scale computation per group. Combines
   mmv4's memory side with mmv5's per-group decode.
2. **Cheaper sign / grid math.** Per 4 weights: expand 4 sign bits to a byte mask with one multiply
   (`(s * 0x00204081) & 0x01010101`, then `* 0xFF`), negate grid bytes in a register (`(g ^ m) + (m & 0x01010101)`,
   no carries since IQ grid values are >= 8), then `v_cvt_f32` of sign-extended bytes (`bitfieldExtract`): ~2.5 ops
   per weight instead of ~4.
3. **Rows per lane.** Reuse each lane's decoded x across 2 rows of the same expert only helps batched decode; for
   batch 1, reuse x registers across rows (mmv4) and keep decode per weight minimal.
4. **Check the ISA for each variant** before measuring (`RADV_DEBUG=shaders`, count instructions per group, look
   for `s_waitcnt vmcnt(0)` inside loops and scratch use).
5. **If 1-4 stay under ~80 GB/s:** a lossless re-layout at load into word-aligned fixed-size records per 32
   weights (indices, resolved signs, precomputed scale): +15-20 % expert bytes (~0.5 GB per card, KV pool ~245k ->
   ~190k tokens at k6v6). Owner decision.
6. **Not by default:** integer activations (llama.cpp's CPU path quantizes x to q8_K) to use `v_mad_u32_u24` /
   `v_sad_u8` tricks — adds rounding error to a model whose outputs already sit at the reference's noise floor.

## 3. Too many small kernels (~21 ms/token of overhead)

- **Evidence:** ~30 dispatches per slot visit, ~1,400 per token; kernel time ~55 ms vs wall 73 ms before replay;
  replay changed nothing (GPU-bound), barrier groups saved 2.3 ms (LOG L-011, L-013; kernel-kb
  `hardware/gfx803/launch-overhead.md`: ~13 µs idle per dispatch + barrier). The small kernels themselves (mix 3.1,
  conv 2.4, ctrl 2.4 + 2.2, router 2.3, norms 1.6 ms/token, ...) move almost no data and are latency-bound.
- **Fusions to do** (each removes dispatches and their barriers):
  - attention input: depth mix (+ loop control on passes 2-3) + RMS norm -> one kernel writing the normed inputs;
  - K / V convolution output + state commit -> one kernel (a thread per (sequence, channel) walking its rows), and
    fold `qkvr` (clip / norm / rotation) into it for K and V;
  - Q clip + relative table + sinks -> one kernel;
  - gate multiply into the o-projection's input staging; residual add into the post-attention conv;
  - router mat-vec + top-k (`router.comp`) -> one kernel (128 x 2304 F32, one workgroup per row);
  - SiTU into the down mat-vec's x staging; combine + FFN post-conv + residual -> one kernel;
  - loop controls: the four q / k / v / ffn gates of a slot share inputs: one down-projection kernel for all four.
  Target: ~10 dispatches per visit; expected saving 10-15 ms/token.

## 4. Batched decode (subagents)

- **Evidence:** 4 sequences 29.8 tok/s, 8 sequences 34 tok/s (LOG L-011); the expert mat-vec runs per (row,
  expert) pair, so two rows routed to the same expert read it twice.
- **Fix:** group pairs by expert in decode too (`moe_route` already builds expert-sorted lists and work items for
  prefill) and a grouped mat-vec that stages an expert's rows once and dots them with every routed row (NB <= 8).
  Expected: expert bytes per step at 8 sequences from 64 to ~50 expert reads per visit (-22 %), more with skewed
  routing; plus the kernel wins above apply per read.

## 5. Prefill

- **Evidence:** grouped expert GEMM ~0.9 TFLOPS; at 512-row chunks ~32 pairs per expert fill half of a 64-token
  tile (kernel-kb `records/2026-11-23_inkling2-gemm-prefill_attempt01.md`); prefill attention at depth is the decode
  kernel run per row.
- **Fixes:** 32-token expert tiles (or adaptive by count); 8x8 register blocks with a 128x64 tile; decode weights
  per K-step from LDS-staged raw bytes (coalesced) instead of per-lane global byte loads; a real flash-attention
  kernel for prompt chunks (Q tiles x K tiles in LDS; JunkInfer's ji_fa2 reached ~62 % of fp32 peak on this card,
  CARRYOVER J-list); pipelining of chunks across the cards is in place (`run_many`).

## 6. Long context

- **Evidence:** attn2 at 131k reads KV at ~103 GB/s (LOG L-011); 32k costs +17 ms/token, 131k +30 ms.
- **Fixes:** 8 keys per group per iteration and fewer, larger chunks at depth (more bytes in flight per wave);
  the merge pass reads every chunk's 392-float partial — fold chunks per workgroup; later: block-sparse decode
  attention (Quest-style, JunkInfer candidate list) for the 4 full-attention layers.

## 7. Done / rejected so far (do not redo without a reason)

- Done: autotuned kernel choice per shape (L-009), mmv4 (L-011), attn2 (L-011), replay (L-011, no speed change),
  barrier groups (L-013), 6-bit rotated KV (L-012).
- Rejected: mmv2 tile-by-tile staging (3x slower), activations in LDS for mmv3, codebooks via L1, persistent mmv4,
  mmv5 as written (above) — all in `kernel-kb/deadends.md`.
