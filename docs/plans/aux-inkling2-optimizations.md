# aux1 Inkling 2 core — optimization plan (state 2026-11-24)

Where the time goes, why, what was tried, and what is left — with the evidence for each claim. Sources: `engine/LOG.md`
(L-007 .. L-023), `bespoke-infer/kernel-kb` (platform `gfx803`, `deadends.md`), and the tools below. Update this file as
items land or die.

Tools (aux1, `~/inkling`): `bench-mmv` (mat-vec GB/s per kernel; `BENCH_ONLY=<name>`), `bench-depth` (decode at a fake
depth; `AUX_PROF=1` per-kernel times, `AUX_SEGT=1` host timeline of the segments), `AUX_SKIP=ctrl,conv,mix,attn,moe,
proj,layer` (timing-only knock-outs, outputs wrong), `forward --chunk N` + `cmp_logits.py` (KL vs llama.cpp),
`multi-check` (G3), `state-check` (G4), `mem-bw` (streaming ceiling), `grid-test` (grid barrier), `repro.sh` (serve
warmup loop with a sensor log; GPU-hang reproducer).

## 0. Hardware facts that bound everything

- Streaming read ceiling: **~220 GB/s per card** under the power caps (`mem-bw`), not the 256 GB/s spec.
- Card B is capped at **85 W** (udev rule; compute-ring hangs at 100 W under heavy prefill, LOG L-016), card A 100 W:
  clocks drop to ~1.0-1.1 GHz under load, so FP32 peak is ~5 TFLOPS per card, not 6.2.
- A dependent dispatch + barrier costs ~2.3 us; a persistent-kernel grid barrier ~1.8 us (`grid-test`). A megakernel
  would save ~1 ms per token: not built (LOG L-017).
- vkQueueSubmit cost scales with imported host memory (~14 us per MB, kernel revalidation); a dma-buf shared between the
  cards serializes them. The exchange is now per-card cached memory + host memcpy (LOG L-017).
- gfx803 LDS: 32 banks; strided per-lane reads must be padded (kernel-kb `hardware/gfx803/lds-banks.md`).
- ACO's device-scope acquire does not invalidate the vector L1: cross-workgroup data needs coherent loads.
- aux1 also hard-resets without any kernel log under GPU load (even decode-only G3 runs, 2026-11-24); card B now at
  75 W. Run long tests with output to a file on aux so a reset does not lose them.
- Compute-ring hangs still happen on both cards (card B at 85 W, and once with sclk capped at 1162 MHz); both share one
  daisy-chained PCIe power cable. Treat a hang during a test as hardware until shown otherwise (LOG L-019).

## 1. Current numbers (k6v6 KV, 8 slots, 1024-row prefill chunks)

| Mode | Now | Start of the day | Floor (realistic) |
|---|---|---|---|
| Decode 1 seq, depth 0 | 37.8 ms (26.5 tok/s; card B 75 W) | 63 ms | ~15 ms (3.2 GB at 220 GB/s, cards sequential) |
| Decode 1 seq, 32k | ~45.5 ms | ~80 ms | ~17 ms |
| Decode 1 seq, 131k | 59.6 ms | ~93 ms | ~23 ms |
| Decode 8 seqs | ~47 tok/s (171 ms/step; mmv7 dense and MOE opt-in, see 4) | 34 tok/s | ~300 tok/s |
| Prefill (4k prompt, `forward --pipe`) | 17.3 s (237 tok/s at card B 75 W) | 42.5 s | ~600-800 tok/s at the capped clocks |
| Prefill via server (pipelined) | ~242-256 tok/s (3.5k-13k prompts) | 73 tok/s | |
| KV pool | 869 pages (~222k tokens) | 953 pages | |

## 2. Decode, single sequence (39.5 ms): where it goes (`AUX_SKIP` knock-outs)

- MoE (router + experts): ~13.6 ms. Expert mat-vecs (mmv6, lane per 32-weight group, padded x) run 92-145 GB/s; the
  loads-only ceiling of this access pattern is 120-132 GB/s. Tried and dead: wave-staged mmv8 (33-76 GB/s), unaligned
  dword loads (no gain), sign-mask tables, SiTU fused into the down staging (per-workgroup recompute).
  **Open:** an access pattern that streams whole superblocks without losing to mmv6's direct loads; the gap to 220 GB/s
  is ~1.7x on ~11 ms.
- Projections q / rel / gate / sink / k / v: q (Q6_K) 46.6 us / visit (124 GB/s) after the byte-oriented K-quant
  path (LOG L-023); Q8_0 ones ~150-185 GB/s.
- Head (Q5_K, 318 MB): ~2.0 ms (161 GB/s) after L-023.
- Expert gate_up (IQ2 / IQ3): loads alone cap the mmv6 pattern at ~120-130 GB/s; aligned + funnel loads made it
  slower (L-023 dead end).
- Small stages (controls, mixes, convs, attention chain, norms): ~10 ms after grouping; each stage costs ~2-3 us of
  launch + its own memory latency. Further fusion saves ~3 us per removed stage.
- Host hand-offs: ~0.6 ms (7 segments; submit 16 us each).

## 3. Decode at depth: attn3 (LOG L-018)

- attn3: a key per thread, K rows with 16-byte loads, queries broadcast from shared memory, V streamed per dim (8 keys
  per load batch); full-attention chunks >= 512 keys. 131k: attention ~20 ms of 59.6 (KV data ~1.7 GB -> ~8 ms at the
  ceiling). **Open:** phase 1 page lookups per key (one per chunk would do), V phase occupancy; ~2x headroom.

## 4. Batched decode (subagents)

- 8 seqs run as two microbatches of 4, pipelined across the cards; per step card A ~92 ms of work, card B ~85 ms, step
  ~131 ms (pipeline bubbles: the loop structure fixes the segments: A 12 visits, B 6, A 6, B 6, A 6, B 12, A head).
- Batched dense mat-vecs: mmv / mmv3 (tuned). mmv7 (group decoded once, dotted with every row; 145 vs 172 ms/step)
  is opt-in (`AUX_MMV7=1`): deterministic alone, not inside the engine (LOG L-021). Experts: mmv7 expert mode, pairs grouped
  by expert (moe_route), up to 8 pairs per item: 131 -> 108 ms/step (LOG L-019).
- Batches with several rows of one sequence (below 16 rows) run the prefill kernels: the decode kernels are
  nondeterministic for them (~1 in 10 runs, root cause open, LOG L-019). One row per sequence is deterministic.
- **Open:** better segment balance (bubbles ~40 ms per step); mmv7 MOE's fault; the multi-row nondeterminism's cause;
  grouped dispatches that interfere although they touch separate buffers (ctrl gain / forget, LOG L-020).

## 5. Prefill (4k prompt, 24.1 s)

- Expert GEMMs: gate_up ~10.2 s, down ~4.4 s. gemm2: 8 x 8 register tiles, raw superblock staging for IQ, dq16
  decoders with shared tables, X / raw prefetch; tiles gate_up 128 x 64 (K step 16), down 256 x 64. ~50 % of the capped
  peak executed; the rest is partly-filled expert tiles (~64 tokens per expert per 1024-row chunk). Tried: 32-token
  tiles (LDS-bound, slower), 16 x 4 thread tiles (occupancy), 2048-row chunks (pool halves).
- Attention (attn_pf, 21-row tiles, inline relative bias): ~2.3 s.
- Dense projections (gemm2 128 x 128, split-K for few-row tensors): ~4.4 s.
- Small stages: ~2.6 s.
- Pipelined across chunk pairs (LOG L-020): card B is the bottleneck (busy 13.2 of 15.2 s at ~890 MHz vs A ~1200).
- Expert tiles are 62 % full; a wave skip for empty token bands gave gate_up -10 % but hung card B (off).
- **Open:** card balance (layer 12 to A costs KV pages), expert tile fill, GEMM occupancy (2 waves / SIMD).

## 6. Done / rejected (do not redo without a reason)

- Done: mmv6 (all expert + dense formats), mmv7 batched, gemm2 + dq16 + raw staging, attn_pf, attn3, depth-mix split,
  norm / gate / residual / combine fusions, stage grouping, per-card exchange copies, 1024-row chunks with scratch
  reclaim, split-K by shape (G3), wait-idle on drop, card B power cap.
- Rejected (kernel-kb deadends): mmv2, mmv5 (bank conflicts), mmv8 (wave staging), sign-mask table, generic dq8 in
  mmv6, unaligned loads, fused SiTU, megakernel, stage-exact barriers, dma-buf exchange, 32-token gate_up tiles, small
  tensors via batched mat-vec in prefill.
