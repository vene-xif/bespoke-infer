# aux1 Inkling 2 core — optimization plan (state 2026-11-23)

Where the time goes, why, and what to try next, with the evidence for each claim. Sources: `engine/LOG.md`
(L-007 .. L-013), `bespoke-infer/kernel-kb` (platform `gfx803`), and the profiles quoted below (`AUX_PROF=1`,
`bench-mmv`, `bench-depth` on aux1). Update this file as items land or die; record attempts in LOG + kernel-kb.

## 1. Roofline and the gap

**Decode, one sequence** reads ~3.2 GB of weights per token: attention projections + router 1.34 GB (48 slot
visits x ~28 MB), experts 1.27 GB (8 x ~3.3 MB x 48), loop control gates 0.23 GB (24 visits x 9.4 MB), head 0.32 GB.
The layer split makes the two cards run one after the other for a single stream, so the floor is
3.2 GB / 256 GB/s = **12.3 ms/token (~81 tok/s)**. Measured: **63 ms/token** (~20 % of the roofline); 51 ms after
L-014 (~24 %).

Profile at depth 0 (ms per token; before the barrier groups of L-013, which took 65.4 -> 63.1):

| Bucket | ms | Achieved | Floor at 256 GB/s |
|---|---|---|---|
| expert gate_up mat-vecs (IQ2_S / IQ2_XS / IQ2_XXS / IQ3_XXS) | 14.8 -> 7.35 (L-014) | ~45 -> ~100 GB/s | 2.6 |
| expert down mat-vecs (NVFP4 / IQ4_NL) | 8.5 -> 4.3 (L-014) | ~67 -> ~145 GB/s | 2.2 |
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

## 2. Expert mat-vecs (IQ gate_up, NVFP4 / IQ4_NL down) — DONE first pass (LOG L-014)

- **State:** `mmv6` (8 lanes per row, lane per 32-weight group, tables + padded x in LDS) runs every expert tensor:
  IQ2_S 49 -> 92 GB/s, IQ3_XXS 51 -> 112, NVFP4 down 67 -> 145. Profile: gate_up 14.8 -> 7.35 ms/token, down 8.5 ->
  4.3. Decode 63.1 -> 51.0 ms/token (1 seq), 29.8 -> 41.4 tok/s (4), 34 -> 55.1 tok/s (8).
- **What the plateau really was.** Every IQ kernel sat at ~50 GB/s. The format-cost argument (below) was plausible
  but the measurements disagreed: removing instructions changed nothing. The cause was LDS bank conflicts on the
  activation reads — the 8 lanes of a row read x 128 bytes apart (one bank); padding x by 2 floats per 32 gave
  +65-80 % on its own (kernel-kb `hardware/gfx803/lds-banks.md`). mmv5's failure had the same cause.
- **Format cost (still true, now secondary).** IQ2_* / IQ3_XXS store 8 (IQ3: 4) weights as a codebook index plus sign
  bits (raw or a 7-bit index into ksigns), a 4-bit scale per 32 and an f16 per 256. Final ISA: ~9 instructions per
  weight incl. addressing; gfx803 has ~4 per weight at full bandwidth (36 CU x 64 lanes x 1.34 GHz vs 256 GB/s at
  ~2.75 bpw; no packed fp16, no int8 dot). The knock-outs now put decode math + x reads at ~25 % of the time.
- **Remaining headroom:** loads only reaches 120-132 GB/s (each lane issues ~5-7 u8 / u16 field loads per group with a
  64-bit address add each — gfx8 flat loads have no immediate offset). Ideas:
  1. Wider field loads: load a group's fields as aligned u32s (row bases are 2-aligned for IQ2_S / IQ2_XS; handle
     the misalignment once per row), or have the 8 lanes of a row load the superblock cooperatively as u32s and
     exchange through LDS / DPP.
  2. Fewer address computations: one 64-bit base per superblock, 32-bit offsets via `buffer` descriptors (gfx8
     `buffer_load` has an immediate offset) — needs descriptor-bound weights in the engine.
  3. Sign handling at ~3 ops per weight (shift, and, or); a bfi form (shift + bfi) would save one if ACO emits it.
  4. Lossless re-layout at load (word-aligned records, resolved signs; +15-20 % bytes, KV pool ~245k -> ~190k at
     k6v6) only if 1-3 stall below ~110 GB/s. Owner decision.
  5. Not by default: integer activations (adds rounding error to outputs now at the reference's noise floor).
- **Audit the other mat-vecs for the same bank conflict:** q (Q8_0 / Q6_K, ~56 GB/s), head (Q5_K, ~58 GB/s, 5.1
  ms/token) run mmv3 / mmv4; a generic-dq8 fallback in mmv6's layout was slower (31-50 GB/s), so they need their
  own group decoders or a padded-x mmv4.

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
  barrier groups (L-013), 6-bit rotated KV (L-012), mmv6 expert mat-vecs (L-014).
- Rejected: mmv2 tile-by-tile staging (3x slower), activations in LDS for mmv3 (unpadded — worth retrying padded),
  codebooks via L1, persistent mmv4, mmv5 (bank conflicts), a sign-mask table in LDS (0.6x), mmv6's generic dq8 path
  for non-expert formats — all in `kernel-kb/deadends.md`.
