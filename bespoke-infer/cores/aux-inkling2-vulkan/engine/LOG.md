# LOG: aux-inkling2-vulkan

> Progress artifact (DESIGN §5.4a). **Append-only:** never delete, rewrite or renumber an entry. Correct a wrong
> entry with a new one that marks the old one `SUPERSEDED by <ID>`. Read this whole file before proposing any change
> to the module. A `REJECTED` path is reopened only when its *reopen if* condition is met.

## Summary of closed paths

- L-002 · two independent model copies, one per card: the model doesn't fit on one card.
- L-003 · tensor / expert parallel across the cards (JunkInfer TP2 style): ~96 syncs per token over the x4 link.
- L-004 · whole loop core on card B: KV 6:2 and compute 36:12 between the cards, pool capped near 190k.
- L-005 · interleaved halves (A: 0-5 + 12-17): same balance as the single cut with 7 crossings instead of 5.
- L-006 · short convolutions on the CPU: ~200 PCIe round trips per token to move ~1.3 M multiply-adds.

---

## L-001 · Placement: one cut at physical layer 12, head on card A

- **Date:** 2026-11-23
- **Change:** Card A (x16) holds physical layers 0-11 and the head; card B (x4) holds 12-23. Embeddings in host RAM.
- **Hypothesis:** balances weights, compute and full-attention KV between the cards with the fewest crossings that
  any balanced placement allows, which maximizes the KV pool (the binding constraint for 8 subagents and 262k) and
  keeps both cards busy under pipelined microbatches.
- **Setup:** analysis, unmeasured. Tensor sizes from the UD-IQ3_XXS GGUF header; slot structure from
  `src/models/inkling2-loop.cpp` (llama.cpp, inkling2-loop branch).
- **Result:** weights 5,699 / 5,692 MB; 24 / 24 slot visits per token (+ head on A); 4 / 4 full-attention KV slots
  (8,704 B per token per card at q8_0); 5 crossings + 1 hand-back per token. Head on A instead of B: memory balanced
  within 10 MB vs 630 MB apart, at the cost of A doing ~7 % more work per tick at 8 sequences (head read once per tick).
- **Verdict:** ADOPTED
- **Why:** every other placement either fits worse, unbalances KV (smaller pool), or crosses more often (L-002..L-005).
  Memory balance wins over the head's time imbalance because the pool is what limits context.
- **Commit:** n/a (design)

## L-002 · Two independent copies, one per card

- **Date:** 2026-11-23
- **Change:** each card runs its own copy of the model for throughput (owner's first idea).
- **Hypothesis:** double throughput with no cross-card traffic.
- **Setup:** analysis.
- **Result:** the quant is 11.66 GB; a copy needs ~11.4 GB of weights on an 8 GB card, so each copy would need a CPU
  or host expert tier, and the two copies would share 6 CPU cores and DDR4 for every miss.
- **Verdict:** REJECTED
- **Why:** doesn't fit resident; batching on one model across both cards gives the throughput instead.
- **Reopen if:** a quant under ~6.5 GB meets the quality bar.
- **Commit:** n/a

## L-003 · Tensor / expert parallel across the cards

- **Date:** 2026-11-23
- **Change:** split attention by kv head and experts by ownership on every layer, as JunkInfer's TP2 (CARRYOVER J10).
- **Hypothesis:** perfect balance; worked for JunkInfer (46.3 -> 59.1 t/s short).
- **Setup:** analysis.
- **Result:** ~2 exchanges per slot x 48 slots = ~96 syncs per token, each through host memory and over the x4 link.
  At an assumed 30-50 µs per sync, 3-5 ms of fixed overhead per step at every batch size.
- **Verdict:** REJECTED
- **Why:** the loop doubles the slot count relative to the physical layers, and the layer split needs only 5-6 syncs.
- **Reopen if:** M0 measures a crossing under ~5 µs, or a placement needs one layer's KV split by heads.
- **Commit:** n/a

## L-004 · Whole loop core on card B

- **Date:** 2026-11-23
- **Change:** B holds core layers 6-17 (run 3x); A holds prelude, coda and head (owner's suggestion: the looped
  layers run several times, so keep them together).
- **Hypothesis:** only 2 crossings per token.
- **Setup:** analysis.
- **Result:** weights 5.68 / 5.71 GB balance, but compute is 12 : 36 slot visits and full-attention KV is 2 : 6 slots
  (4.4 vs 13 KB per token at q8_0); B's ~2.5 GB free caps the pool near 190k tokens while A's free VRAM goes unused;
  under concurrency B is the bottleneck and A idles about two thirds of the time.
- **Verdict:** REJECTED
- **Why:** the owner's goal is concurrency and context; L-001 gives both for 3-4 extra small crossings.
- **Reopen if:** a single-stream-only bundle where crossings dominate (crossing latency measured ≥ 0.5 ms).
- **Commit:** n/a

## L-005 · Interleaved halves

- **Date:** 2026-11-23
- **Change:** A: 0-5 + 12-17 + head, B: 6-11 + 18-23 (proposed earlier in the design session).
- **Hypothesis:** balance weights, compute and KV.
- **Setup:** analysis.
- **Result:** balance like L-001 (5.78 / 5.61 GB, 24 / 24, 4 / 4) but 7 crossings per token: the prelude and coda
  each sit on the opposite card from the core half they feed.
- **Verdict:** REJECTED
- **Why:** strictly dominated by L-001.
- **Reopen if:** never on this model; the single cut has the same balance with fewer crossings.
- **Commit:** n/a

## L-006 · Short convolutions on the CPU

- **Date:** 2026-11-23
- **Change:** run the kernel-4 depthwise convolutions (K, V, attention output, FFN output) on the CPU, an idea the
  owner heard.
- **Hypothesis:** free GPU time or VRAM.
- **Setup:** analysis.
- **Result:** compute ~1.3 M multiply-adds per token for all 48 slots; state ~80 KB per slot (~3.8 MB per sequence);
  moving them means ~4 PCIe round trips per slot, ~200 per token.
- **Verdict:** REJECTED
- **Why:** nothing to save and a large sync cost; on the GPU the conv fuses into the epilogue of the preceding
  mat-vec. Rollback for speculation keeps a short input tail instead (SPEC D3).
- **Reopen if:** a model with long convolutions (kernel ≫ 4) or a CPU-side path that already holds these activations.
- **Commit:** n/a
