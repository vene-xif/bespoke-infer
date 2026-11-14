# Engine review · research round 2026-11-14 (b): attention and decode at depth (4 Haiku agents)

For engine review 04. Agent reports summarized and checked against our measurements and Strata's source.
**Reliability:** many citations (arXiv numbers in the 26xx range, specific PR numbers) could not be checked here;
treat everything as leads, not facts, unless it matches our data or source we read. ⚠ marks claims that conflict with
what we observed.

## §5 · Drafter attention at long context

- Acceptance falling with context length is reported for long-context speculative decoding in general (LongSpec,
  MagicDec, OWL); causes given: drafter / verifier divergence as the prompt grows, attention drift.
- Long-context drafter designs mentioned: full attention, sliding window (+ sinks), sparse top-k, recurrent (OWL).
  A "Windowed-MTP" paper reportedly keeps acceptance with a small window and a constant KV buffer (unverified).
- vLLM / SGLang reportedly share the DSA indexer top-k with the MTP step instead of re-indexing
  (`index_share_for_mtp_iteration`, an SGLang PR skipping re-indexing) — unverified; basis of the A1 `share` arm.
- ⚠ "A sparse-trained drafter should not run dense" (train / test mismatch) — theoretical; Strata does exactly that
  (dense 32k window, read from its source) with flat acceptance. The A1 measurement decides.

## §6 · Long-context correctness checks

- Standard: NLL / perplexity by position on long documents (PG-19, code repositories), KL vs a reference at sampled
  positions, needle-in-a-haystack / RULER; LongPPL (key tokens only) as a sharper perplexity.
- Red flags: NLL rising with position, monotonic divergence from a reference, cliffs at specific depths
  (boundaries).
- Reported engine bugs: a GDN cumulative-decay clamp in llama.cpp broke Qwen3-Coder-Next near ~80k (repetition);
  Qwen3.5 hybrid q_norm / k_norm handling; quantized DeepSeek-V3 gibberish past ~7k. Pattern: failures are sharp at
  intermediate depths, not smooth.
- Precision notes: RoPE angles in reduced precision alias positions at long context (ours are double: fine); int8 KV
  loses mostly on retrieval tasks at depth (we run q8 with one fp16 scale per 64 values, Strata's format).
- Thresholds quoted by the agent (KL < 0.05 at 32k etc.) are not sourced well; we use "unchanged vs our own baseline".

## §7 · Sparse indexer kernels

- DeepSeek-V3.2 DSA: the lightning indexer runs in FP8 (keys + scales) — ranking is coarse, attention on the selected
  cells is full precision; reported without quality loss.
- Top-k: radix select is the standard (CUB, FlashInfer `top_k`, RAFT AIR top-k: iteration-fused histogram + filter,
  RadiK: hierarchical atomics). For batch 1–8 and k ≈ 512 out of 16k–64k, single-block is fine at the low end;
  multi-block histograms help as n grows.
- Pitfall seen in other engines: tie handling with atomics made sparse-attention selection non-deterministic (and
  wrong across tensor-parallel ranks); fix = deterministic tie order. Ours already breaks ties by ascending index.

## §8 · Expert cache after a long prefill

- A request's prefill routing predicts its decode routing (ELDR; ProMoE-style prediction) — supports refilling from
  the prompt tail's routing rather than from global history.
- Background refill competes with demand misses for PCIe; keep it behind demand (stop when decode misses).
- llama.cpp's expert-cache RFCs: fixed + LRU slot pools, hit rates 72–96 % depending on size (unverified numbers).
- No published warm-up curve after a long prefill — we measure our own (A5.1).
