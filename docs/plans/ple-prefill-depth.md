# Prefill at 256k

Rewritten 2026-11-19. The first version (2026-11-18) assumed the PLE / n-gram reads were exposed at depth; the VRAM-log
runs disproved that. History: git log of this file.

## Where we stand

Gate g11 (prefill tok/s, ours vs Strata, means): 8k 2,327 vs 2,012 (+16 %), 32k 2,529 vs 2,561 (−1.3 %), 128k 2,456
vs 2,437 (+0.8 %), **256k 2,164 vs 2,249 (−3.8 %)**, plus an out-of-memory failure at 256k in 2 of 6 runs (fix in
progress, LOG L-210).

## What a 256k prefill does (BESPOKE_PF_TIME + BESPOKE_VRAM_LOG run, 260,947 tokens, 2026-11-19)

Prompts deeper than 128k run entirely in 8,192-token passes (the C1 workaround, `BESPOKE_PF_DEEP` /
`BESPOKE_PF_PASS_DEEP` in `prefill.rs`): 32 passes.

| Per pass | Early (0-64k) | Late (230-254k) |
|---|---|---|
| Mixers (attention / GDN / HC) | 1.8-2.0 s | 2.6-2.8 s |
| MoE | 1.9-2.0 s | 1.9-2.0 s |
| Main thread's wait for the PLE rows | 34 ms (first pass 341 ms) | 35 ms |
| Expert slots borrowed from the cache | 120-200 | all 448 |

**The PLE reads are hidden** (~1.4 s across 32 passes, mostly the first pass). Both engines double-buffer them the
same way (Strata `prefill.cpp` ~3281-3500, ours `prefill.rs` ~2395-2446). Not the 256k problem.

## The two levers

1. **Pass size at depth.** Every pass streams each non-resident expert once (~410 per layer × 48 layers ≈ 40 GB over
   PCIe). MoE time stays flat at ~2 s per pass — about that streaming. 8k passes pay it twice per token compared with
   16k passes: 32 passes instead of 16, roughly 25-30 s of streaming in a 256k prefill. The 8k cap exists only because
   of the out-of-memory problem.
2. **Mixer growth with depth** (+0.8 s per 8k pass at 250k vs early passes). Candidates: the QSA indexer scoring every
   compressed block of the context, the top-k selection over those scores, and staging the prefix's KV from RAM for
   each attention layer and pass (KV streaming: 32,768 cells resident). See the attention discussion (WORKLOG
   2026-11-19).

## Plan

1. **Finish the out-of-memory fix** (L-210: the QSA score scratch allocated once per pass; an allocation retry after a
   pool trim). Verified by repeated 256k runs with the VRAM log.
2. **16k passes past 128k:** `BESPOKE_PF_PASS_DEEP=16384`, then make it the default if it holds. Gate: 256k passes in
   every run of ≥ 5 runs (VRAM log: minimum free memory per pass stays above a margin), prefill tok/s at 128k / 256k
   interleaved ×2. Expected: 256k from −3.8 % to ahead.
3. **Strata's own breakdown at 256k:** its prefill stats line (`PLE … ms`, host setup / sync / chunk; `prefill.cpp`
   ~6204) beside our pass log — which part of a chunk grows with depth on each side.
4. **Mixer growth:** per-kernel traces of an early and a late pass for both engines (nsys, one pass captured each):
   indexer scoring, selection, attention, KV staging. Port or beat whatever grows faster on our side.
5. **Gate:** prefill 32k / 128k / 256k ≥ Strata, interleaved ×2; outputs byte-identical (pass size does not change the
   result, L-064).
