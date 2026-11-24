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

## L-007 · M1: first correct forward on both cards

- **Date:** 2026-11-23
- **Change:** The full forward (48 slots, seven segments alternating A/B, exchange through imported host memory):
  generic mat-vec over 12 GGUF formats read in place (`mmv`, dense and expert mode), depth mix, loop controls,
  short convolutions with per-slot state, q/k/v/r post-processing, relative-bias tables, q8_0 batch KV, chunked
  attention with sink + merge, paged pool (full attention) and rings (sliding window), router, SiTU, combine, head.
  Single sequence, one microbatch at a time, recorded per tick.
- **Hypothesis:** matches llama.cpp (upstream + PR #32704, CPU, q8_0 KV, flash attention) within its own noise.
- **Setup:** aux, both RX 580s, unsloth UD-IQ3_XXS (Mainline_Support file); reference `tools/ref_logits.cpp` on aux CPU;
  cases `short` (181 tokens: prose, code, multilingual) and `long` (3,462 tokens: DESIGN.md prose).
- **Result:**
  - short, chunk 64 and chunk 1 bit-identical to each other: KL mean 0.0049, p99 0.059, top-1 99.45 %, NLL 1.2457 vs
    ref 1.2287.
  - reference against itself (ubatch 16 vs 512): KL mean 0.0047, p99 0.052, top-1 98.3 %, NLL 1.2161 vs 1.2287. The
    deviation is the reference's own noise floor (CPU vec_dot quantizes every mat-vec input to q8_K / q8_0, flash
    attention rounds Q through q8_0 and the bias mask through f16; emulating those in the engine (AUX_EMU=1) moves
    the KL to 0.0034-0.0037, not lower, so the floor is mostly batching-order sensitivity of the 48-slot loop).
  - long, chunk 64: KL mean 0.0050 flat over 14 blocks of 256 (no growth across pages or the 1024 window), p99 0.040,
    top-1 96.9 %, NLL 2.0528 vs ref 2.0529.
  - speed (unoptimized): prefill 20 tok/s (3,462 tokens in 173 s), decode ~11 tok/s incl. per-token recording.
- **Verdict:** ADOPTED (G2 gate set to: mean KL ≤ 2x the reference's self-noise on the same case, top-1 ≥ 96 %, NLL
  within 0.02 of the reference)
- **Why:** both the KL distribution and the NLL sit at the reference's batching-noise level, and batch / step paths
  agree bit for bit (G3 for the single-sequence case).
- **Commit:** this commit

## L-008 · Bring-up failures (kept so they are not repeated)

- **Date:** 2026-11-23
- **Change / result:** (1) dynamically indexed GLSL `const` codebooks are copied to per-thread scratch by the
  compiler: 166 s for 8 tokens, codebooks now live in a device buffer (0.37 s). (2) arena chunk tails wasted ~1.3 GB
  per card and the pool was sized from the nominal heap: VRAM overcommit made amdgpu evict buffers to system RAM, the
  segments crawled and hit the 120 s compute lockup (gpu_recovery=0 -> hung-task panic -> reboot, twice). Exact-size
  allocations, pool sized from our own accounting minus 512 MiB. sysfs `mem_info_vram_used` undercounts (lazy
  placement) and is not used for sizing. (3) llvmpipe (used for CPU-side bring-up) speculates loads through pointers
  guarded by `ptr != 0`: kernels never receive null pointers (a ones buffer stands in for missing expert scales).
  (4) the llama.cpp Vulkan reference on aux exhausted RAM (model mmap + host buffers) and reset the box: references
  run on the CPU only.
- **Verdict:** REJECTED (the failing variants)
- **Reopen if:** never; these are hazards.
- **Commit:** this commit

## L-009 · Decode and prefill kernels, first pass

- **Date:** 2026-11-23
- **Change:** (1) `mmv3`: whole-row LDS staging, per-format rows per workgroup, codebooks in LDS, word-wise LDS
  decoders, fused batch-1 decode+dot. (2) per-shape autotune of mat-vec kernels (mmv vs mmv3 R4/8/16), persisted
  per card. (3) `gemm` (64x64x64 tiles, weights decoded once per tile into LDS) for projections at >= 16 rows and a
  grouped-by-expert GEMM after `moe_route` for the experts. (4) depth mix without scratch arrays.
- **Hypothesis:** decode bound by memory, prefill by fp32 math.
- **Setup:** aux, both cards, `bench-mmv` (20 reps, timestamps), `forward` on `t32` (decode) and `long` (prefill).
- **Result:**
  - bench-mmv (GB/s of weight bytes, batch 1): raw LDS staging peaks at 120-145 GB/s; full decode 37-70 GB/s. Knock-outs:
    no codebook lookups +0-13 %, constant x +15-20 %, so the per-lane decode loop is the limit, not memory.
  - decode 90 -> 73 ms/token (13.6 tok/s, single stream, recorded per token, ~18 ms of it CPU recording).
  - prefill (long, 512-row chunks): 20 -> 95 tok/s; grouped expert GEMM ~0.9 TFLOPS (15 % of peak), half its tiles
    empty at ~32 pairs per expert in 64-token tiles.
  - correctness: short case vs reference KL 0.0033, top-1 98.3 %; long-case last position KL 0.0069, same top-1.
- **Verdict:** ADOPTED (first pass; the numbers set the next targets)
- **Why:** each step measured faster and stayed inside the G2 gate.
- **Commit:** this commit

## L-010 · M2/M3/M4 first pass: multi-sequence serving

- **Date:** 2026-11-23
- **Change:** `kv.rs` (elastic page pool shared by both cards, sequence states, resident slots, checkpoints of
  ring + conv in host memory, parking of pages + state, rollback), `run_many` (two microbatches interleaved across
  the cards; a later microbatch never overtakes an earlier one on a segment, so consecutive chunks of one sequence
  may be split across them), and the serving worker on `sdk/serve` jobs (admission by longest cached prefix,
  checkpoints at turn starts and prompt end, chunked prefill capped at 256 rows per tick while others decode,
  parking or dropping idle sequences when slots or pages run out). sdk: Inkling dialect (message-structured output,
  JSON tool calls), end token, turn markers, reasoning effort; HF `tojson(sort_keys, separators)`, `{% generation %}`.
- **Hypothesis:** sequences are independent in every kernel, so batching and pipelining change nothing per sequence.
- **Setup:** aux, `multi-check` (short + long token files, 96 positions, 32-row chunks), server on :8091.
- **Result:** multi-check: one microbatch and two pipelined microbatches both bit-identical to solo runs (G3).
  Server: chat with reasoning parsed (17 x 23 = 391), tool call parsed (`get_weather {"city":"Paris","days":3}`),
  second turn reused 219 of 257 prompt tokens; 4 concurrent 200-token requests in 35.7 s (22.4 tok/s aggregate,
  6.7 each) vs 13.6 tok/s single. Pool with 8 rings resident: 692 pages per card = 177k tokens.
- **Verdict:** ADOPTED
- **Why:** G3 holds bit for bit; the API paths work end to end.
- **Commit:** this commit

## L-011 · Decode kernels, second pass: mmv4, attention, replay

- **Date:** 2026-11-23
- **Change:** `mmv4` (batch 1: x loaded once per thread and reused across the workgroup's rows, unrolled 16-byte
  staging with every load issued before the stores; persistent variant measured), `attn2` (16-lane key groups, Q in
  registers, 4 keys per group per iteration with all loads first, one page-table lookup per cached chunk), replayed
  segment command buffers (all per-tick values in the tick block, attention grid by indirect dispatch).
- **Hypothesis:** the ISA (RADV_DEBUG=shaders) showed the staging loop waiting on each load and the decode loop
  stalling on its own activation loads; attention latency-bound on chained loads.
- **Setup:** aux, bench-mmv, bench-depth (fake depth, timing only), long case for KL.
- **Result:** attn_output 121 -> 141 GB/s, NVFP4 experts 69 GB/s, IQ2_S experts unchanged (~49 GB/s with mmv).
  Decode 67.7 -> 65.4 ms/token at depth 0; attention at 32k 16.7 -> 10.6 ms/token (80 ms/token total), 131k ~95 ms.
  4 sequences 134 ms/step (29.8 tok/s aggregate), 8 sequences 234 ms/step (34 tok/s). Replay: bit-identical, wall
  time unchanged (GPU-bound; ~18 ms/token is idle time at barriers).
- **Verdict:** ADOPTED (persistent mmv4: REJECTED, slower at every shape)
- **Why:** faster where measured, KL unchanged within the gate (long case 0.00496 vs reference).
- **Reopen if:** (persistent) a format whose codebook copy dominates a small expert matrix.
- **Commit:** see git log (mmv4, attn2, replay commits)

## L-012 · 6-bit KV with a Hadamard rotation

- **Date:** 2026-11-23
- **Change:** KV format per K / V: q8_0 or 6-bit symmetric per 32 dims (aligned low-nibble + 2-bit planes, 104 B per
  head row vs 136). Optional normalized Walsh-Hadamard rotation of every q / k / v head after its clip / norm (Q.K is
  unchanged), undone on the attention output in the merge kernel; on by default for 6-bit formats.
- **Hypothesis:** the rotation spreads outliers so 6-bit codes lose little; capacity +31 %.
- **Setup:** long case (3,462 tokens), KL against the engine's own q8_0 run; NLL on the text.
- **Result:** (KL mean vs own q8 / NLL; q8 run NLL 2.0551)
  - k6v8 unrotated 0.0048 / 2.0503; k8v6 unrotated 0.0067 / 2.0504; k6v6 unrotated 0.0075 / 2.0523
  - k8v6 rotated 0.0047 / 2.0525; **k6v6 rotated 0.0057 / 2.0552**
  - numeric floor: q8 with the rotation vs q8 without it: 0.0054 (short case); the reference against itself 0.0047.
  - pool with 8 slots: 692 pages (177k tokens) at q8 -> 956 pages (245k) at k6v6; 4 slots: > 1,024 pages (262k for
    one sequence). G3 multi-check and G4 state-check (park, rollback, fork) bit-identical with k6v6.
- **Verdict:** ADOPTED (k6v6 rotated is the serving default in deploy/; the engine default stays q8 for oracle runs)
- **Why:** quality at the numeric noise floor (NLL equal), 38 % more tokens in the same VRAM.
- **Reopen if:** a long-context (>= 128k) KL case shows k6v6 above 2x the q8 floor.
- **Commit:** this commit

## L-013 · Deep case past the log-position floor; barrier-free groups

- **Date:** 2026-11-23
- **Change:** (1) a 13,203-token reference case (`deep`: DESIGN.md + CARRYOVER.md) to exercise the log-scaled q / r
  of the full-attention layers past 8,192 positions; (2) independent dispatches recorded without barriers between them
  (projections, K / V convolutions and their state commits, gain / forget gates, attention + page commit; ring
  commits keep the barrier for batches where ring cells can alias).
- **Setup:** aux, `forward --chunk 64` vs llama.cpp CPU reference; decode via bench-depth.
- **Result:** q8: KL mean 0.0048 (blocks of 1,024: 0.0038-0.0061, slightly higher past 8k), NLL 1.9018 vs ref 1.9011,
  top-1 96.9 %. Rotated k6v6: KL 0.0056, NLL 1.9046 (+0.003 nats, +0.4 % ppl), top-1 96.5 %. Barrier groups:
  bit-identical outputs, decode 65.4 -> 63.1 ms/token.
- **Verdict:** ADOPTED
- **Why:** both formats inside G2; the log-position path matches the reference past its floor.
- **Commit:** this commit

## L-014 · mmv6: expert mat-vecs at 2x (lane per 32-weight group, padded activations)

- **Date:** 2026-11-23
- **Change:** `mmv6`, a batch-1 mat-vec for the expert formats (IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS gate_up, NVFP4 /
  IQ4_NL down): a wave covers 8 rows with 8 lanes per row; a lane decodes whole 32-weight groups (block scales once per
  group), the 8 lanes of a row read one superblock's fields together; codebook / value tables and the activations in
  shared memory, the activations padded by 2 floats per 32 so the 8 lanes of a row (groups 128 bytes apart) fall in
  different banks. Autotuner candidates 3000 + waves (4, 8); tuning keys carry a candidate-set version (re-tune on
  change). Startup waits up to 15 s for VRAM held by a just-exited process before sizing the pool.
- **Setup:** aux, `bench-mmv` (8 expert pairs, 20 reps), `bench-depth`, `forward --chunk 1` (decode path) vs the deep
  reference, multi-check, state-check.
- **Result:**
  - bench-mmv: IQ2_S 49 -> 92 GB/s, IQ3_XXS 51 -> 112, NVFP4 down 67 -> 145 (previous best per shape -> mmv6).
    Knock-outs: loads only 120-132 GB/s (the ceiling of this access pattern), no codebook lookups +0-1 %.
  - The cause of the plateau was LDS bank conflicts: unpadded, the 8 lanes of a row read x at a 128-byte stride (one
    bank), an 8-way conflict on every activation read; padding alone took IQ2_S 53 -> 88 GB/s. Instruction cuts
    (sign via OR, rolled loops) changed nothing until then; a sign-mask table (random 16-byte LDS reads) was 0.6x.
  - profile (ms/token): moe_gate_up 14.8 -> 7.35, moe_down 8.5 -> 4.3.
  - decode at depth 0: 1 seq 63.1 -> 51.0 ms (19.6 tok/s); 4 seqs 29.8 -> 41.4 tok/s; 8 seqs 34 -> 55.1 tok/s.
  - decode-path logits (1,024 positions of `deep`): KL 0.0051, top-1 96.5 % (prefill path on the same block: 0.0046).
    G3 multi-check and G4 state-check bit-identical.
- **Verdict:** ADOPTED (the autotuner picks mmv6 for every expert tensor)
- **Why:** 2x on the largest decode bucket, numerics at the floor.
- **Next:** the same bank-conflict audit for mmv4 / mmv3 (q, o, head: 57-60 GB/s); loads-only ceiling (field loads at
  superblock stride) caps mmv6 at ~120-130 GB/s.
- **Commit:** this commit

## L-015 · Decode fusions, batched decode, prefill GEMM / attention rewrite

- **Date:** 2026-11-23
- **Change:** mmv6 for Q8_0 / Q5_K / Q6_K (dense, batch 1); fused norms into the depth mix and the loop-control apply,
  gate into attn_merge, residual and MoE combine into the post convolutions; two-phase parallel depth mix
  (mix_a / mix_b); mmv7 batched decode (2-16 rows: a group decoded once, dotted with every row); gemm2 prefill
  GEMM (8 x 8 / 8 x 4 register blocks, dq16 expert decode with shared-memory tables, per-GEMM tiles: gate_up 128 x
  64 with K step 32, down 256 x 32), split-K for few-row tensors (split chosen from the shape only: G3); reltab one
  workgroup per (row, 256 offsets); attn_pf tiled prefill attention (21-row tiles, 16-key blocks staged once per
  tile, padded slices); wait-idle in Engine::drop (VM faults on error exits).
- **Result:** decode 51.0 -> 46.6 ms/token (1 seq); 8 seqs 52 -> ~60 tok/s; forward prefill of a 4k prompt (one
  batch at a time) 96 -> 153 tok/s; deep 13k reference KL 0.0048, NLL 1.9014 (ref 1.9011); G3 / G4 bit-identical
  with k6v6. Dead ends: stage-exact barriers (no gain), sign-mask table, generic dq8 in mmv6, small-M tensors via
  batched mat-vec in prefill (slower), 32-token gate_up items (decode-bound: slower).
- **Verdict:** ADOPTED
- **Commit:** this commit

## L-016 · Card B compute hangs: power, not code

- **Date:** 2026-11-23
- **Finding:** the serve warmup hung card B about every other run at its 100 W cap (always at "prefill 256 x2"); step
  mode (serialized) passed, so timing / load dependent. Card B at 75 W: 12/12 clean; 85 W: 6/6 plus a sustained
  prefill soak clean. Card B has the lower BIOS voltage curve and shares a PCIe power cable with card A. See
  kernel-kb hardware/gfx803/aux1-power.md. The full barrier is kept (the stage-exact variant was a suspect, cleared).
- **Verdict:** card B capped at 85 W (udev rule on aux); revisit after the PSU swap.
- **Commit:** this commit

## L-017 · Submission cost: imported host memory; megakernel not worth it

- **Date:** 2026-11-23
- **Finding 1 (megakernel):** gridtest (persistent kernel, sense-reversing grid barrier with device-scope atomics):
  1.83 us per phase vs 2.28 us for the same phases as separate dispatches with barriers. A megakernel would save
  ~0.5 us per dependent stage (~1 ms per token): not built. The small kernels' cost is their own latency (dependent
  memory round trips), not launch overhead. Also: ACO's device-scope acquire does not invalidate the gfx8 vector L1;
  cross-phase reads need coherent (glc) loads (stale reads seen with a 2,304-float array).
- **Finding 2:** with every layer skipped, a token still took 13.4 ms (GPU 3.5 ms): vkQueueSubmit took 1.3 ms each
  (7 per token). Cause: the 94 MiB of host memory imported into both devices (exchange area, userptr) is revalidated by
  the kernel on every submission (~14 us per MB; a 6 MiB area: 0.1 ms). A dma-buf exported by A and imported by B
  made submits cheap (16 us) but serialized the cards' work (8 seqs 146 -> 180 ms/step), even with one buffer per
  microbatch.
- **Change:** each card keeps its own exchange copy in CPU-cached system memory; run_many copies the rows in use to the
  other card when a segment completes (decode: < 200 KB; a 1024-row prefill chunk: ~47 MB, ~1 % of its time).
- **Result:** decode 1 seq 51.0 -> 42.8 ms/token (85 W card B); 8 seqs 145.9 -> 137.4 ms/step; prefill unchanged;
  KL / G3 / G4 unchanged.
- **Verdict:** ADOPTED
- **Commit:** this commit

## L-018 · Decode stage grouping, attn3 for decode attention, Q4_K

- **Date:** 2026-11-23
- **Change:** q / k / v loop controls side by side for small batches (separate scratch sets), message and attention-input
  depth mixes side by side, bias table + KV quantization in one stage, small-batch conv output + state commit in one
  stage; Q4_K in mmv6 / mmv7 (three attn_q tensors ran mmv3); attn3: decode attention with a key per thread (K rows
  read with 16-byte loads, scores against queries broadcast from shared memory, softmax in shared memory, V streamed
  per dim with 8 keys per load batch), for full and sliding-window layers; full-attention chunks >= 512 keys
  (attn3's shared arrays sized per batch bucket for the longest context).
- **Result (k6v6, card B at 85 W):** decode 1 seq 42.8 -> 39.5 ms/token at depth 0; 32k 56.2 -> 46.4 ms; 131k
  82.8 -> 59.6 ms (attention: full layers ~45 GB/s -> ~2x; sliding-window layers 7.5 ms -> part of attn3's total).
  KL (decode path, 1024 positions) 0.0051; G3 / G4 bit-identical.
- **Dead ends:** SiTU fused into the down mat-vec (per-workgroup recompute), mmv8 wave-staged IQ mat-vec, unaligned
  dword loads (see kernel-kb deadends); stage fusions now save ~3 us each (a stage costs ~2-3 us).
- **Verdict:** ADOPTED
- **Commit:** this commit

## L-019 · Multi-row decode-kernel nondeterminism (mitigated); grouped experts for batched decode

- **Date:** 2026-11-24
- **Symptom:** G3 with two sequences in separate microbatches and decode-size chunks (2-16 rows per sequence) gave
  intermittently wrong logits (diffs ~1-37). Pre-existing (reproduces on b41c419, before attn3 / conv mode 2 / grouped
  controls, and without the grouped-expert path).
- **What it is:** not a pipelining race. A solo forward (one sequence, no pipelining) at chunk 4 on the decode kernels
  is nondeterministic: run-to-run hashes differ in ~1 of 6-10 runs of 256 positions (with and without grouped experts).
  Chunk 1 (one row) is deterministic (6/6); the prefill kernels at chunk 4 / 64 are deterministic (12/12, 1024 positions).
  Pipelined runs only fail more often.
- **Ruled out:** missing barriers (`AUX_NO_GROUPS` still failed pipelined; every command buffer starts with a full
  barrier; indirect-argument reads are covered), stale per-visit scratch (NaN poisoning at every segment start: solo KL
  unchanged), the exchange path (uncached memory, shader copies), command replay, coherent scalar reads, mmv7 staging
  (fenced both sides, uniform early returns), attn3 shared-memory phases and its overlap with kv_commit (the indirect
  dispatch always barriers), the partials buffer size. Root cause not found.
- **Change:** a microbatch in which some sequence has 2+ rows runs the prefill kernels whatever its size (`K::pf`,
  replay cache keyed by it; `AUX_NO_MULTI_PF` restores the old choice for debugging). Decode steps (one row per sequence)
  are unchanged. mmv7 expert mode (items grouped by expert, MOE7_ROWS = 8) for batched decode experts (n >= 2).
- **Result:** G3 at chunk 4 bit-identical (6/6 runs, pipelined and one microbatch), chunk 32 bit-identical; G4
  bit-identical; KL (chunk 4, 256 positions) 0.0033. Chunk 1 one-microbatch vs solo differs by 1.6 as before (nb1 vs nb2
  kernels, never batch-invariant). 8 seqs ~131 -> ~108 ms/step (grouped experts).
- **Also seen:** compute-ring timeouts on both cards tonight (card B 20:15, 02:26, 03:39, ~04:05; card A 23:10), with
  card B at 85 W; capping sclk at 1162 MHz did not prevent one. Both cards share one daisy-chained PCIe power cable
  (udev rule note). The power cap reduced but did not remove the hangs.
- **Open:** the multi-row nondeterminism's cause; one G3 run at chunk 16 (prefill kernels) differed by 0.53 once, later
  runs exact (watch for it); the hangs.
- **Verdict:** ADOPTED (mitigation)
- **Commit:** this commit

## L-020 · Pipelined prefill across chunk pairs; hang and race hunt (wave skip off, gain/forget ungrouped, mmv7 MOE opt-in)

- **Date:** 2026-11-24
- **Prefill pipeline:** run_many takes any number of batches; batch i uses slot i % 2 and starts once batch i - 2 is
  done (tick written then, logits read on completion), so the chunks of a long prompt keep both cards busy instead of
  draining after every pair. `forward --pipe`; the server feeds up to 4 chunks per call when nobody is decoding (a
  chunk ending at a turn-start checkpoint ends the sequence's chunks for that call; batches capped at NMAX rows).
  4k prompt (k6v6, card B 85 W): 22.7 -> 15.2 s (270 tok/s), bit-identical to the unpipelined run; server 3.5k prompt
  256 tok/s, 13k prompt 242 tok/s (was ~211). Card B is now the bottleneck (busy 13.2 of 15.2 s: ~890 MHz at its cap
  vs ~1200 MHz on A, same visit count); moving layer 12 to A would balance it but costs KV pages.
- **Hand-off:** only the vectors the finished segment wrote are copied (A: 3 after seg 1, else 1; B: 2 after 2 / 4, 1
  after 6); the first copies were 14 ms from page faults, later ~3 ms per 45 MB.
- **Expert tile fill:** 62 % of the 64 token slots per expert item are used (85 of ~206 items have <= 32 tokens).
  A wave skip (waves whose 16 tokens lie past the item's count skip the FMA loop) gave gate_up -10 %, but with it the
  mixed decode + prefill load hung card B's compute ring every time (server, `mixed-check`; 4 machine resets), also at
  75 W and also with the condition made wave-uniform (subgroupBroadcastFirst); without it no hang in the same runs.
  Off by default (`AUX_WSKIP=1`). All GEMM variants run at 2 waves / SIMD (92-128 VGPRs, 16-32 KB LDS).
- **Race found:** `mixed-check` (one sequence decoding while another prefills in 256-row chunks, pipelined) made the
  prefilling sequence's logits differ every rep (~0.3-1.0), the decoding one exact. Per-group bisection (`AUX_NO_GROUP`
  tags): only the group running ctrl_gain and ctrl_forget side by side matters (prefill-size batches: two GEMMs reading
  cgate, writing separate buffers). Ungrouped: exact (4/4); G3 chunk 16 flake (L-019) likely the same. Root cause of
  the interference unknown.
- **mmv7 MOE opt-in (`AUX_MOE7=1`):** with it, G3 at chunk 1 gave varying diffs (up to 32) and multi-row batches on the
  decode kernels KL 0.22 (vs 0.0037 without); the same with the 38ae09c build tonight. Batched decode back to mmv6 per
  pair (~131 ms/step for 8 seqs instead of ~108).
- **Card B:** power cap 85 -> 75 W (udev); hangs tonight: 20:15, 02:26, 03:39, ~04:05, 05:52, 06:2x, 06:42 (mostly the
  wave-skip mixed load after 05:46).
- **Verdict:** ADOPTED (pipeline, hand-off, serve); wave skip and mmv7 MOE off pending root causes
- **Commit:** this commit

## L-021 · Batched decode nondeterminism: mmv7 (dense) out of the tuner

- **Date:** 2026-11-24
- **Symptom:** `decode-check` (two sequences decoding together, one row each, one microbatch, 64 steps, repeated):
  every rep diverged from rep 0 somewhere in steps 5-31 (logit diffs 0.02-1.5, up to 30 in G3 runs). Production
  batched decode path; pipelining not involved.
- **Bisection:** `AUX_NO_GROUPS` / `AUX_NO_ATTN3` / no replay: still diverge. All families on the prefill kernels
  (`AUX_GEMM_MIN=1`): exact. Per family (`AUX_PF_FAM`): dense on GEMMs exact, attention / MoE not. Per kernel:
  `AUX_NO_MMV7` exact (4/4), `AUX_NO_MMV3` not. `mmv7-stress` (identical mmv7 dispatches compared bitwise, every
  format / shape the engine uses incl. the head, waves 1-8, both cards): 0 differences in ~12k dispatches. Self-tests
  pass on both cards (12 runs x 74 checks). So mmv7 is deterministic alone but not inside the engine; the in-engine
  cause is open (rep 0 often the odd one: a first-use effect may be part of it).
- **Change:** mmv7 left out of the batched-dense tuning candidates (opt-in `AUX_MMV7=1`, CANDIDATES_VERSION 11).
- **Result:** decode-check identical (4/4); 2 seqs 59.1 -> 57.8 ms/step, 8 seqs 145 -> 172 ms/step (mmv / mmv3).
- **Also:** aux1 reset abruptly (no kernel log) during a decode-only G3 run. Card B at 75 W costs speed: 4k prefill
  (pipelined) 15.2 -> 18.7 s (B is the bottleneck), decode 1 seq 39.5 -> 41.0 ms (32k: 48.9 ms).
- **Validation:** G3 chunk 1 repeatable (1.792 / 2.298 one-microbatch vs solo, pipelined exact), chunk 4 / 16 exact;
  G4 bit-identical; mixed-check exact; KL chunk 1 0.0035, pipelined chunk 64 0.0033.
- **Verdict:** ADOPTED (correctness over the 8-seq speed)
- **Commit:** this commit

## L-022 · Wave skip back on (wave-uniform form); small-chunk cost

- **Date:** 2026-11-24
- **Hang attribution revisited:** the 09:26 card B ring timeout (G3 decode-only run) happened with the skip off, so
  card B hangs are not specific to it. The wave-uniform skip (subgroupBroadcastFirst, scalar branch): 5/5 mixed-check
  runs (256-row chunks) without a ring timeout, exact.
- **Small chunks:** a 256-row prefill chunk costs ~2.7 s per tick against a decode row (mixed load: the decoder gets a
  token per tick), mostly gate_up (29 ms per visit vs 53 ms for 1024 rows: ~16 tokens per 64-wide expert tile).
  32-token tiles: 256-row chunks -7 %, 1024-row +8 % (not adopted).
- **Result:** skip on by default (`AUX_WSKIP=0` turns it off): mixed 256-row chunks 21.4 -> 18.8 s per 2k prompt, 4k
  prefill (pipelined, card B 75 W) 18.7 -> 17.3 s; bit-identical to the unskipped output; G3 chunk 16 exact.
- **Verdict:** ADOPTED
- **Commit:** this commit

## L-023 · Byte-oriented K-quant mat-vecs (mmv6 Q4_K / Q5_K / Q6_K)

- **Date:** 2026-11-24
- **Problem:** mmv6 gave each of a row's 8 lanes one 32-weight group; in the K-quant layouts a group's bits are
  interleaved with other groups' (Q6_K: half of each ql byte, 2 of 8 qh bits; Q5_K: half of each qs byte, 1 of 8 qh
  bits), so every lane re-read 32 bytes of ql / qh through 2-byte loads: load-instruction bound (Q6_K q 88 GB/s,
  Q5_K head ~98 GB/s; Q8_0 tensors ~185).
- **Change:** lanes own byte ranges instead of groups. Q6_K: lane j = (half j / 4, positions 8 (j % 4) .. + 7 of each
  quarter): ql 2 x 8 bytes + qh 8 bytes, each read once, through 12-byte aligned loads + funnel shift (superblocks are
  2-byte aligned), scales from one load. Q4_K / Q5_K: lane i = (64-weight chunk i / 2, 16 positions): 16 qs bytes,
  both nibbles used (two groups), Q5_K's 16 qh bytes, 6-bit scale / min pairs from the 12 scale bytes in 3 dwords.
  Offset / min terms from the lane's own x reads (no XH pass).
- **Result:** Q6_K q 65.9 -> 46.6 us (124 GB/s); Q5_K head ~3.2 -> 2.0 ms (161 GB/s); decode 1 seq 41.0 -> 38.6 ms
  (32k 48.9 -> 46.3). Self-tests pass; G3 chunk 4 / 16 exact; G4 bit-identical; KL chunk 1 0.0040 (was 0.0035,
  summation order), pipelined 0.0033 (unchanged). CANDIDATES_VERSION 12.
- **Open:** decode-check (2 seqs, one batch) still shows a rare small divergence on sequence 0 (0.007-0.028, ~1 rep
  in 3; also with mmv3 excluded, the batched tune choices unchanged): residual, cause unknown.
- **Verdict:** ADOPTED
- **Commit:** this commit
- **Dead end (same day):** the aligned-dword + funnel-shift loads for IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS groups and
  Q8_0 blocks made them slower (IQ2_S 150 -> 167 us, IQ3_XXS 147 -> 160 us, Q8_0 attn_output 47.8 -> 53.9 us): these
  read each byte once already; the gain in Q6_K came from removing redundant reads.
- **Follow-up:** ctrl gain / forget grouped again on the decode kernels (only the prefill GEMMs raced): decode 1 seq
  38.8 -> 37.8 ms; mixed-check exact.

## L-024 · GPU page faults from the Q6_K scale load (fixed)

- **Date:** 2026-11-24
- **Found:** dmesg on card A: "VM fault ... read from 'TC4'" (30 entries over two processes) after L-023. ld8 read three
  aligned dwords unconditionally; for the Q6_K scales of h = 1 (bytes 200..207 of a 210-byte superblock) at a 4-byte
  aligned address that reads 2 bytes past the superblock, i.e. past the tensor end for its last superblock. The extra
  bytes were unused (results unaffected), but the read faulted when the tensor ended at an unmapped page.
- **Change:** `ld8e` (third dword only when misaligned) for the scales; ql / qh keep the unconditional 12-byte load
  (they end >= 4 bytes before the superblock end). An all-conditional ld8 cost 10 us per call (46.6 -> 56.5); scales
  only: 49.2 us.
- **Result:** 0 faults; KL chunk 1 0.0040; G3 chunk 4 exact; decode-check 3/3 identical; decode 1 seq 38.4 ms.
- **Note:** a card B compute-ring hang followed during an AUX_MOE7=1 run; mmv7 MOE alone (dense mmv7 off) still
  diverged (15 logits at one step): stays opt-in.
- **Verdict:** ADOPTED (fix)
- **Commit:** this commit
- **mmv7 localization (same day):** with dense mmv7 re-enabled (separate tune dir), decode-check's first divergence
  is always in logical card A's segments 3 / 5 (layers 6-11, passes 2-3: the loop controls / messages), and it stays
  there with the physical cards swapped (`--card-a 05:00.0 --card-b 06:00.0`): software, not one GPU. Refilling every
  slot and scratch buffer before each rep (`AUX_FILL_ALL=0`, new `Engine::fill_all`) does not make the reps agree:
  a race, not a stale read. Card A's tuned mmv7 waves here were 1 / 2 (no 8-wave choice). Still open; mmv7 opt-in.

## L-025 · Can each layer be split across both cards? Cross-card sync and link probe (`xsync`)

- **Date:** 2026-11-24
- **Question:** tensor / expert parallelism (every layer on both cards, two all-reduces per layer visit) instead of
  the layer split, to use both cards' bandwidth for one sequence.
- **Device-side sync through host memory: not possible on this hardware.** A persistent kernel per card
  ping-ponging flags in host memory imported by both devices: neither card ever saw the other's flag. Narrowed with
  host <-> GPU handshakes on one card (xsync_nt: Vulkan memory model, volatile + nontemporal, ISA checked: the poll
  reloads every iteration with `flat_load_dword ... glc slc`): the GPU never sees a host write during the kernel and
  the host never sees the GPU's flag before the kernel ends. gfx8 caches system memory in L2, CPU writes do not
  invalidate it, shaders have no L2 writeback (buffer_wbl2 is gfx9+), and RADV exposes no uncached memory type on
  Polaris (no VK_AMD_device_coherent_memory types). Sync is only possible at submission boundaries.
- **Host-mediated hop:** 39 us (submit -> tiny kernel -> host sees the fence -> next submit), measured without host
  imports; with 32 MiB of imported host memory per device it was 540 us (the userptr revalidation of L-017).
- **Links:** card A (CPU, PCIe 3.0 x16): reads host 10.8 GB/s, writes 8.9-9.2 GB/s. Card B: behind the B450
  chipset, LnkSta 5 GT/s x4 (PCIe 2.0, downgraded from its x16 8 GT/s capability), sharing the chipset uplink:
  reads 1.27 GB/s, writes 1.10 GB/s. The board (Gigabyte B450 AORUS ELITE, Ryzen 5 2600) cannot run two CPU-attached
  x8 slots.
- **Consequence for a per-layer split:** decode, 96 syncs per token x ~40-45 us = ~4 ms against ~9 ms of halved
  weight streaming: maybe 37.8 -> ~33 ms, for a large rewrite (sharded weights, KV by heads, bitwise-identical
  replicated stages). Prefill: a 1024-row all-reduce moves 9.4 MB each way over card B's link (~16 ms), 96 per chunk
  = ~1.5 s per chunk against ~2.9 s of split compute: about neutral. Batched decode already keeps both cards busy
  (two pipelined microbatches). Verdict: keep the layer split; in-card persistent kernels (grid sync works within a
  device, `grid-test`) and stage fusion remain the decode path.
- **Also:** vulkanMemoryModel(+DeviceScope) enabled at device creation (needed by xsync_nt; no effect on the others).
- **Verdict:** REJECTED (per-layer cross-card split on this machine)
- **Commit:** this commit
