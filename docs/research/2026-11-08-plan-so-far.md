# Plan so far (brainstorm with owner, 2026-11-07/08)

Status: **ideas list, not approved work.** The owner says explicitly when something moves to "do".
Each item ships as a ledger toggle, measured alone and in combination (speed, memory, quality /
acceptance). Background research: `2026-11-07-quant-prefetch-kv-roundup.md`.

Already agreed "on the list": confidence-cut drafting, depth sweep.

## A. Benchmarks and oracle

- **Depth sweep**: single long prompts at 8k/16k/32k/64k plus "long conversation, new turn
  appended", run identically against Strata and Bespoke. Strata reliably gets ~2,000 t/s prefill at
  depth for the owner; reproduce that and make it a standing benchmark (W5 done properly).
- **Drafter oracle**: accepted tokens per second over full rounds (draft + verify), on real
  workloads, not KL. Report acceptance rate alongside.
- Keep fp16 KV and the current quant until Bespoke beats Strata by +20% (apples to apples).

## B. N-gram table read path

- bf16 isn't the problem (Strata reads the same-format table from the same drive at full speed).
  Fix Bespoke's per-row FUSE fetch pattern. Owner action no longer needed; drop it from STATUS.

## C. Expert prefetching (main model)

- **Same-layer prediction with tiny nets**: a small predictor per layer from the layer's
  pre-attention input to its experts; copies overlap with the mixer. Window estimate: ~1.4 misses
  per layer × ~90 µs ≈ 125 µs of copying against ~330 µs per layer per step. Variant: predict 2–3
  layers ahead, prefetching only confident guesses.
- **Draft-informed prefetch for verify**: drafts reveal the verify batch's experts; start copies
  during drafting (~2 ms of lead time). Key for k=4.
- **Router-score-aware cache eviction** on top of the decayed LFU.
- **Token-ID expert tables** for prefill planning.
- Caveat: prefetch moves us toward being PCIe-bound, not past it; after that only fewer bytes
  per token help (→ quant).

## D. MTP drafter (all lossy tricks allowed: verify keeps output exact)

Drafter facts: its own 512 experts plus router and shared expert, used only for drafting. Experts
are EXL3 3.5-bit; attention, indexer and shared expert 7-bit; fc_embedding / fc_hidden 5-bit;
router and HC fp16; shares the 6-bit head. In the engine it's cache layer 48 and competes with
main experts under the same LFU (not pinned).

1. **Profile drafter routing**: usage histogram over real workloads (skew, hot set size).
2. **Skip non-resident experts**: never stall drafting on PCIe; renormalize the remaining router
   weights.
3. **Fewer experts per draft token**: top-k sweep (e.g. 4, 6, 8, 10).
4. **Approximate missing experts**: substitute the nearest resident expert, or merge cold experts.
5. **Per-importance quantization**: globally hot drafter experts get more bits, cold ones far fewer.
6. **Aggressive bits by acceptance rate**: sweep formats and bit widths (EXL3 2–4 bit, 4-bit
   non-uniform lookup à la IQ4_NL, int4 with group scales). Owner's prior: IQ4_NL usually won on
   simpler models.
7. **Pinning**: pin the drafter's hot set (or the whole drafter at low bits; ~630 MB at 2 bits vs
   ~1.1 GB at 3.5 bits) against the main-model slots that costs.
8. **Draft length**: confidence cut (Strata: `--spec 4`, `--spec-min-p 0.70`), then possibly a
   small learned acceptance predictor. See E.
9. **Draft overhead**: ~2.2 ms per draft against ~1.1 ms of GPU work. See E.

Not doing: replacing the drafter with a newly trained network (the MTP head is already trained
for this exact job; we can't match that with our resources).

## E. Draft length and overhead (detail in conversation; to be measured)

- Device-side draft chain: feed each draft token to the next draft on the GPU, one sync per round.
- Drafter cache bookkeeping off the critical path (or unnecessary once D2/D7 are in).
- Cost-model draft length: keep drafting while expected accepted tokens outweigh the marginal
  verify cost of another row (which depends on extra expert misses, so it interacts with C).
  Additive on top of the confidence cut.
- Drafter confidence is miscalibrated (owner's prior experiments; plain llama.cpp's confidence cut
  disappointed). Steps: (1) temperature calibration of the drafter softmax against observed
  acceptance; (2) if not enough, a tiny acceptance predictor whose inputs are the drafter hidden
  state, draft probabilities, position and recent acceptance. Trained on traces, regenerated per
  bundle. Its calibrated P(accept) feeds the cost model.
- GPU-side sampling and acceptance: removes the per-round full-logit copies (~1 MB per verify row)
  and host sampling from the critical path (~2–3% of a ~44 ms round). Its main value: enables a
  host-free round loop (device draft chain + GPU acceptance + async bookkeeping; one small copy per
  round to report accepted tokens). llama.cpp's backend sampling gave a few percent.
- Grammar / constrained decoding: not implemented. If added, use the XGrammar/llguidance shape
  (CPU automaton → ~31 KB token mask applied on GPU, overlapped; masks per draft row). Open
  question for the owner.

## F. Own quantization (main model)

- Three tiers: GPU-resident / PCIe-streamed / CPU-computed, allocated by sensitivity and routing
  frequency, with residency in the objective.
- Out for the main model: pruning, merging, skipping, compression (too lossy).

### F decisions pinned (2026-11-08)

- **Format fixed per expert, location dynamic.** Each expert has one canonical encoding (from the
  profile); where it runs (GPU-resident, streamed, CPU) is decided organically at runtime.
- **Reproducibility**: bit-exact output isn't required. Same weights with slightly different
  rounding (CPU vs GPU summation order) is acceptable; non-reproducible runs are fine.
- **No quality-varies-by-location tricks** for the main model (HOBBIT-style low-precision versions
  on a miss, base-only streaming).
- **Base-plus-residual encodings: dropped.**
- **GGUF reading / Strata-quant parity: dropped** (no time; already a lot of work).
- **Tier 3 (CPU) design** (subject to the prototype): 4–5-bit non-uniform codes, shuffle lookup to
  int8, VNNI dot products, row-interleaved layout, Hadamard input rotation, pinned spin thread pool,
  huge pages. Handoff: pinned mapped host memory, flags, busy-polling CPU worker (never sleeps),
  `cuStreamWaitValue32` inside graphs; no `cudaLaunchHostFunc` or syncs. Viable at ≤100 µs per
  4-bit expert end to end (bandwidth floor ~55–65 µs on dual-channel DDR4-3200). Optimisation of
  this tier is left to Claude. Details: roundup section 6.
- KTransformers-style expert deferral (CPU output added a layer late): out for the main model,
  allowed in the drafter.

### F quant kit decisions (2026-11-08)

- **exllamav3 is allowed**: build and use it for EXL3 encoding; never write an EXL3 encoder from
  scratch.
- **The current quant is the GPU-tier encoding** (at least to start). It's believed to be EXL3-SC
  (self-calibrated), which is much more expensive to produce than plain EXL3 and probably beyond
  what VENE can reasonably do. So reuse it; don't plan on regenerating it.
- **The quant kit is a reusable tool**, not one-off scripts: a proper, documented tool in the repo
  for future models and machines.
- **Allocator approach** (agreed in principle, still under discussion):
  1. per-tensor error of each candidate encoding from calibration statistics (no model run);
  2. a few dozen perturbation runs with the engine to fit sensitivity (error → KL) per tensor class
     and layer; first experiment checks whether KL is roughly additive across layers;
  3. speed predicted by replaying recorded routing traces through a cache/CPU-tier simulator;
  4. knapsack search: predicted KL + speed penalty under VRAM/RAM budgets;
  5. real KL and speed runs for finalists on held-out text.
- **First kit version: per-expert choice between the existing SC-EXL3 encoding and our own
  encodings.** Which own encodings depends on profiling: the cold CPU tier, and possibly a compact
  streamed tier (two vs three tiers still open). The kit's own EXL3 path (via exllamav3 YAML
  recipes) comes later, for other models.
- CPU-tier format candidates: any4-style per-row learned 16-entry codebooks (same `pshufb` decode
  cost as IQ4_NL) or IQ4_K/IQ5_K-style fixed non-linear grids; SINQ-style dual scales and optional
  Hadamard; quantized with importance-weighted rounding plus light scale search. Decide by measured
  KL per bit and CPU µs per expert.
- BF16 checkpoint download started 2026-11-08 → `/mnt/barbara/bespoke/models/Qwen3.8-Flash-Next-bf16`.
- BF16 ≈ 250 GB (≈121B expert parameters + dense).
- Model dims: hidden 2560, expert intermediate 640, 512 experts, 48 layers, vocab 248,320.

### F calibration decisions (2026-11-08)

- **Cold experts**: pool statistics (a cold expert gets its layer's pooled input statistics,
  blended with its own by token count) **plus** self-generated calibration text from the model
  where coverage is thin. Both accepted.
- **Calibration text**: publicly available Hugging Face corpora that fit the workloads, plus
  general text. No private usage text needed.
- Tuning and judging halves are disjoint; log the dataset hashes.
- Candidate mix (proposed, to confirm): code, agentic/tool-use traces, reasoning traces, chat,
  long documents, general web text, a small multilingual slice; all rendered through the model's
  chat template so thinking and tool-call formats are covered.

### F build approach and tier notes (2026-11-08)

- **Profile first.** Measure the real hot/cold expert distribution before fixing the tier design.
  Owner's prior on other models: "globally hot" ≈ 50%+ of experts; VRAM holds ~32%, so much of the
  hot set streams. The data might favour **two tiers** (GPU-resident-or-streamed, and primarily-CPU)
  over three.
- **Residency is organic per prompt and per session** (the hot set settles within a prompt or
  session and then gives a flat speed-up for a long time). Tune the cache's adaptation timescale on
  real sessions; seed the cache from prefill routing; consider saving and restoring cache scores
  with session KV snapshots.
- **Formats**: one encoding per expert in the RAM image (125 GB RAM; one full expert set ≈ 53 GB).
  Every format needs a GPU kernel, so experts can be promoted without re-encoding; CPU-tier formats
  additionally need an AVX2/VNNI kernel (i5-12400F: 6P/12T, AVX2 + AVX-VNNI). The CPU tier can
  afford more bits (size is irrelevant there).
- **Resident-tier bit width trades directly against hits** (3.5 bit ≈ 32% resident, 3 bit ≈ 37%):
  search it jointly with KL and hit rate.
- **Build**: quantize every expert once per tier format and keep all sets on SSD
  (`/mnt/barbara`, native btrfs NVMe, 2.9 TB free). A profile is a per-expert selection; assembling
  a bundle copies the chosen encodings. Changing the mix is minutes, not a requant.
- Model and n-gram table copied to `/mnt/barbara/bespoke/models/` (done 2026-11-08) for a cheap
  read-path test (server pointed at the new paths, fresh-prompt W2 run).

## G. KV cache (future)

- Per-layer layout search (RadianceMemory AutoQuant) with KVarN as one candidate layout. Draft
  acceptance is part of that oracle (2-bit V hurt drafting badly).
