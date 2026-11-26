# SPEC: aux-inkling2-vulkan (Inkling 2 Mini on aux1's two RX 580s)

> Input artifact (DESIGN §5.4a). The requirements this module starts from. Change only deliberately, and bump the
> version on every change. Every section is required. Write "none" rather than deleting a section.

**Version:** 2 · **Status:** adopted · **Owner review:** v1 2026-11-23, design agreed in session (placement, elastic pool,
idle KV to RAM, pipelined microbatches, 8 sequences, 262k goal, DSpark as stretch); v2 pending

## Purpose

Serve Inkling 2 Mini to up to 8 concurrent subagents on aux1, with the weights fully resident across both RX 580s,
one shared elastic KV pool, idle sequences parked in host RAM, and the two cards kept busy by pipelined microbatches.

## Scope

- **Bundle(s):** aux1 / `thinkingmachines/Inkling-2-Mini` / unsloth `UD-IQ3_XXS` GGUF, the `Mainline_Support` file
  (`inkling2_loop` layout, the same tensor bytes as the root file; the reference reads this layout, so the core reads it
  too and no name translation exists anywhere). sha256 pinned at M0.
- **Device / API:** 2x RX 580 8 GB (Polaris 10, gfx803, 36 CU, wave64, fp32 6.17 TFLOPS, 256 GB/s, no packed fp16, no
  int8 dot, 32-bit integer multiply at quarter rate), Mesa RADV, Vulkan via `ash`, kernels in GLSL to SPIR-V. Both cards
  headless, 8192 MiB each, full BAR.
  - **Card A** = `card1`, PCI 06:00.0, PCIe 3.0 x16. Host I/O card (embeddings in, tokens out).
  - **Card B** = `card0`, PCI 05:00.0, PCIe 2.0 x4 through the chipset.
  - Host: Ryzen 5 2600 (6C/12T, Zen+), 32 GB DDR4-3000.
- **Architecture:** `inkling2_loop` text model; vision tower excluded (v1). 24 physical layers run as 48 *slots*:
  prelude 0-5, core 6-17 three times (passes 1-3), coda 18-23. Slot numbering follows the reference:
  physical layer `ip` in pass `p > 1` is slot `24 + 12 (p - 2) + (ip - 6)`. Every slot owns its own KV and conv state.
- **Shapes:** n_embd 2304; 24 query heads / 8 kv heads, head dim 128 (q 3072, kv 1024); full attention on physical
  layers 5, 11, 17, 23 (8 slots), sliding window 1024 on the other 20 (40 slots); 128 experts, top 8, expert width
  1152, fused gate_up `[2304 -> 2x1152]`, no shared expert, sigmoid router with bias, route scale 8, SiTU (beta 4,
  linear beta 25), per-expert f32 `.scale` multipliers on every pass; relative position bias d_rel 16, extent 1024, no
  RoPE; log position scale (floor 8192, alpha 0.1) on q and r of full-attention layers; per-query sink logit; q/k clip
  22.63, r clip 8; V RMS-norm without gain; depthwise short conv, kernel 4, on K, V, attention output and FFN output
  (dynamic conv projection on the full-attention layers); attention-residual blocks of 6; loop control gates rank 64
  on passes 2-3; final logit softcap 30; vocab 201,024 padded / 200,058 used.
- **Batch buckets:** decode rows per microbatch 1 / 2 / 4 / 8 (x DSpark window later); prefill chunks from a bucket set
  chosen by the autotuner (initial grid 128 / 256 / 512 / 1024 tokens).

## Design

### D1. Placement: one cut at physical layer 12

| | Card A (x16) | Card B (x4) |
|---|---|---|
| Physical layers | 0-11 (prelude + first half of the core) | 12-23 (second half of the core + coda) |
| Head | `output.weight` Q5_K, 318 MB | none |
| Weights | 5,699 MB | 5,692 MB |
| Slots per token | 24 (+ head) | 24 |
| Full-attention KV slots | 4 (layer 5; layer 11 x3) | 4 (layer 17 x3; layer 23) |
| Sliding-window slots | 20 (0-4; 6-10 x3) | 20 (12-16 x3; 18-22) |

Token embeddings (`token_embd`, Q4_K, 261 MB) live in host RAM: the host dequantizes the needed rows and uploads f32
rows to A. Weights, compute and KV all balance at this cut; it is the only balanced single cut (11 or 13 move ~0.5 GB).
Alternatives and why they lost: LOG L-001..L-007.

A token's path is seven segments, five card-to-card crossings plus the final hand-back to A:

    S1 A: slots 0-11 (prelude + core 6-11, pass 1)  -> B
    S2 B: core 12-17, pass 1                         -> A
    S3 A: core 6-11, pass 2                          -> B
    S4 B: core 12-17, pass 2                         -> A
    S5 A: core 6-11, pass 3                          -> B
    S6 B: core 12-17, pass 3 + coda 18-23 + output mix + output norm -> A
    S7 A: head, softcap, on-device top-k candidates  -> host

### D2. Cross-card exchange

Payload per row, f32, from the reference graph (block 0 is the normed embedding and block 6 is the prelude output in
every pass, so B keeps both after pass 1; verify at M1):

| Crossing | Vectors (2304 f32 each) |
|---|---|
| A->B after S1 | current, block 0, block 6 |
| A->B after S3, S5 | current |
| B->A after S2, S4 | bank for the next pass: block 12, pass output |
| B->A after S6 | normalized final hidden |

About 92 KB per row per token. Decode: under 1 MB per tick at 8 sequences. Prefill: ~46 KB per token in each direction
over B's x4 link, a cap far above what the cards can compute.

- **Memory:** exchange rings in pinned host memory imported into both `VkDevice`s (`VK_EXT_external_memory_host` on
  one allocation). The producer writes over its own link and makes the writes host-visible before signalling; the
  consumer reads over its own link, either zero-copy in the first kernel or through a transfer-queue copy (M0 decides,
  per payload size). No CPU copy.
- **Signalling (v2, implemented):** (c) a host submit per segment: the scheduler spins on the producing segment's
  fence and submits the consumer's replayed command buffer. With two microbatches each card always has the other
  microbatch's segment to run, so the hand-off latency is hidden under load. (a) relay-thread events and (b) a shared
  timeline semaphore remain options if single-stream decode ever becomes hand-off bound (it is GPU-bound now).
- **Teardown safety (mandatory, J10):** a hung gfx8 ring freezes the box. Never free or destroy anything a submitted
  command buffer may still wait on. On shutdown or error, release every pending wait first, then wait idle on both
  devices with a timeout. A watchdog aborts the process cleanly if a segment overruns.

### D3. Sequence state

| State | Where | Size | Shared between sequences |
|---|---|---|---|
| Full-attention K/V | elastic pool, paged (D4) | 8,704 B per token per card at q8_0 | yes, by prefix |
| Sliding-window K/V | per-sequence ring, 1024 cells x 20 slots per card | 44.6 MB per card at q8_0 | no |
| Conv history | last 3 inputs x 6,656 channels x 24 slots per card, f32 | 1.9 MB per card | no |

K and V do not depend on absolute position (there is no RoPE; the position terms are on the query side), so a page of
a shared prefix is exact for every sequence that shares it. For a prefill chunk, the sliding-window K/V of the chunk
itself lives in scratch; the ring receives the last 1024 positions after the chunk, so rings stay exactly 1024 cells.
Rolling back after a rejected draft (DSpark, later) needs the conv history and ring of the last accepted position:
both keep a short tail (3 + max window) so rollback is a pointer move.

### D4. Elastic KV pool

- One pool per card, carved into **pages of P tokens** (initial P = 256: 2.23 MB per card per page) holding K and V
  for all four full-attention slots on that card. Both cards' pools have the same page count and the same page ids:
  one allocator, one page table per sequence, uploaded to both cards.
- Layout inside a page, per slot (v2): a K plane then a V plane, each `[kv head][token][data]` followed by
  `[kv head][token][4 f16 scales]`. Formats per K / V: q8_0 (128 B data per head row) or 6-bit symmetric per 32 dims
  (96 B: aligned low-nibble plane + 2-bit plane), selected per bundle (`--kv k8v8 | k8v6 | k6v6`). 6-bit formats
  Hadamard-rotate every q / k / v head (Q.K unchanged) and the merge kernel rotates the output back (LOG L-012).
- Page tables: up to 1,024 u32 entries per sequence (262,144 / 256); the attention kernels read through them.
  Sage measured block-table walks at 99.8-100 % of sequential bandwidth on RDNA2; gfx803 is re-measured at M0 before
  P is fixed.
- No per-sequence reservation: any sequence can grow to the whole pool. Allocation happens when a step needs a new
  page; pages return to the pool when their refcount drops to zero.
- **Budget per card (planned, M0 measures the real allocatable VRAM):**

  | | MB |
  |---|---|
  | VRAM | 8,590 |
  | Weights | 5,699 (A) / 5,692 (B) |
  | Driver / allocator reserve | ~100 |
  | Scratch (activations, prefill chunk, exchange staging) | ~400 |
  | Sliding-window rings + conv, 8 sequences | ~372 |
  | **Pool** | **~2,020, ~900 pages, ~230k tokens at q8_0** |

  **Measured (v2):** scratch is 433-438 MiB and rings are allocated per configured slot. 8 slots: q8_0 692 pages
  (177k tokens), rotated k6v6 956 pages (245k). 4 slots at k6v6: > 1,024 pages (262k for one sequence).

### D5. Prefix sharing

- A radix tree over token pages; full pages are shared read-only with refcounts; a divergence inside a page copies
  that page (copy on write) for the new branch.
- Rings and conv history cannot be shared by reference. At *checkpoints* (end of each request's prompt, and the
  request's turn starts, which the prefill chunks are cut at) the engine snapshots both into host RAM (~48 MB per card
  at q8, ~37 MB at k6v6).
- Forking a new sequence from a cached prefix: share pages up to the deepest checkpoint that is a prefix of the new
  prompt, restore that checkpoint's ring and conv state, prefill the rest. Same semantics as the SDK's existing
  multi-conversation prompt cache, now with shared pages instead of copies.

### D6. Host tier: idle KV goes to RAM

- Sequence residency: **active** (in a batch), **idle-resident** (no request in flight, e.g. waiting for a tool
  result), **parked** (unshared pages, ring and conv in host RAM).
- When the pool can't satisfy an allocation: (1) free unreferenced prefix-cache pages, LRU first; (2) park idle-resident
  sequences, LRU first; (3) only then preempt an active sequence (the most recently arrived), which is parked and
  resumes later. Never deadlock: a lone sequence can always take the whole pool.
- Host pool: pinned memory, default 16 GiB (bundle setting), ~980k parked tokens at q8_0 for both cards. Pages shared
  with a resident sequence stay resident and aren't copied.
- Transfers run on each card's transfer queue, overlapped with compute. Restore cost per 100k tokens: ~0.12 s on A,
  ~0.6 s on B at an assumed ~1.5 GB/s for the x4 link (M0 measures). A restore starts as soon as a request for a parked
  sequence arrives, while its new tokens are still being tokenized and templated.
- Disk tier (J13 slot files) is later work; host RAM first.

### D7. Scheduler and pipelined microbatches

- The engine loop runs *ticks*. Each tick forms up to two microbatches from runnable work: decode rows (one per
  sequence; 1 + W with DSpark later) first, prefill chunks in the remaining budget. A sequence is in at most one
  microbatch per tick.
- Two microbatches interleave across the cards like a two-stage pipeline: while A runs segment k of microbatch 0, B runs
  segment k-1 of microbatch 1, and so on. With 4 or more decode sequences they split into two balanced halves (by row
  count and KV depth). Expert traffic grows modestly when splitting (two groups of 4 read ~58 distinct experts per slot
  against ~50 for one group of 8, ~16 % more) in exchange for two busy cards.
- One runnable sequence: a single microbatch, serial across the cards (DSpark verify windows split into two halves
  later).
- A prefill chunk can share a tick with a decode microbatch; the chunk bucket is capped while decodes wait, so decode
  latency inflation stays bounded (cap set by measurement, logged).
- Execution: command buffers pre-recorded per (segment, bucket) and replayed (J2); per-tick parameters (row to
  sequence, positions, page-table pointers, ring offsets) go into a device parameter buffer per microbatch.
- Sampling: S7 returns top-32 candidates per row (the SDK's `verify_cands` path); full logits only when asked (oracle).

### D8. Kernels

**v2 (implemented):** decode mat-vecs choose per shape between `mmv` (one wave per row), `mmv3` (whole-row LDS
staging, R rows per workgroup) and `mmv4` (batch 1, x reused across rows), timed on the card at first use and
persisted per card (`tune.rs`). Prefill uses `gemm` (64x64 tiles, weights decoded once per tile into LDS) from 16 rows
on, experts grouped by `moe_route`. Attention: `attn2` (16-lane key groups, all loads issued first) + `attn_merge`.
Segments are recorded once per (segment, slot, row bucket, output bucket) and replayed.


House style for gfx803: fp32 math, codebooks and grids in LDS, wave64, no repacking of GGUF blocks. Templates with
tuned parameters; the autotuner sets them per exact shape and bucket (bespoke-infer rule).

| Family | Covers |
|---|---|
| Quantized mat-vec / small GEMM, 1-16 rows | Q8_0, Q6_K, Q5_K, Q4_K attention and head; IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS gate_up; NVFP4, IQ4_NL down; F32 router and loop gates; BF16 sink and conv projections |
| Prefill GEMM | the same formats dequantized into LDS tiles, fp32 MAC |
| MoE | f32 router (sigmoid + bias, top-8, route scale), ragged token-expert lists, SiTU, `.scale` multipliers, combine |
| Attention | decode / verify: paged full attention (split over pages + merge) and ring sliding window; prefill flash attention (ji_fa2 as the reference design); relative-bias table gathered by distance, sinks, log position scale, clips |
| Fused small ops | RMS norms, short conv (static and dynamic), residual-block mix, loop control gates, V norm, softcap, unpadded vocab |
| Sampling | on-device top-k per row |

**Batch invariance:** the reduction order over K is fixed per tensor and independent of the number of rows, the
microbatch split and the pipeline schedule, so a sequence's decode logits don't depend on who else is running.

### D9. Serving

- `sdk/serve` gets a multi-sequence backend contract next to the single-sequence `Backend` (existing cores unchanged):
  open / fork / close sequences, submit per-sequence tokens, receive per-row candidates, residency hints. The server
  advertises `slots: 8` and runs one engine loop for all requests.
- An Inkling dialect in `sdk/serve` (reasoning, tool calls, end-of-turn ids, `reasoning_effort` as in the chat
  template), the Inkling tokenizer and chat template in `sdk/tokenize`.
- Bundle: `configs/shell-aux-inkling2.toml`.

### D10. DSpark (stretch, M6)

The checkpoint's drafter is DSpark (`dflash` arch, 3 dense layers, block 8, non-causal, Markov head rank 256, target
taps [5, 23, 41, 48]); unsloth ships it as `dspark-Inkling-2-Mini-Q8_0.gguf` (402 MB). It goes on A, using the
target's head. Verify windows are tuned against measured acceptance: with 8 of 128 experts per token, verifying W rows
reads ~1.5x (W=2), ~2.5x (W=4), ~4.1x (W=8) the bytes of one row, if adjacent tokens chose experts independently.
The tap numbering (logical slot vs physical layer) is confirmed against the reference before work starts.

### D11. Milestones

| | Deliverable | Gate |
|---|---|---|
| M0 | Platform probes on aux: allocatable VRAM per card, link bandwidth both ways on both cards, crossing latency for D2's three options, paged-read bandwidth vs page size, mat-vec roofline per quant format; `kernel-kb/hardware/gfx803/` files; the reference build and logit sets | numbers recorded |
| M1 | One sequence, both cards, final placement, contiguous KV: decode + prefill | oracle G1-G2 |
| M2 | Elastic paged pool, ragged batches up to 8 sequences, multi-sequence serve contract | G3, G5 |
| M3 | Pipelined microbatches, chunked prefill mixed with decode | G3, G5, throughput |
| M4 | Host tier (park / restore), prefix sharing with checkpoints | G4, G5 |
| M5 | Autotuned kernels, 6-bit KV, 262k | G2 at depth, targets |
| M6 | DSpark (stretch) | KL unchanged, speed |

**Status (v2, 2026-11-23):** M1-M4 done (G1 kernel self-tests, G2 within the reference's noise, G3 multi-check and G4
state-check bit-identical, server end to end), M5 partly (6-bit KV, 262k with 4 slots; kernels first-pass tuned),
M6 open. Measured numbers: LOG L-007 .. L-012.

## Interface

| Name | Direction | Dtype | Shape | Layout | Owner / lifetime |
|---|---|---|---|---|---|
| GGUF | in | GGUF v3 | per tensor | `inkling2_loop` names | mmapped at load, dropped after upload |
| sequence ops | in | API | open / fork(src, len) / close / park | `SeqId` handles | engine |
| work | in | u32 tokens | per sequence: 1 (decode), 1+W (verify), chunk (prefill) | per tick | scheduler |
| candidates | out | (u32, f32) | `[rows, 32]` | descending logit | per tick, host |
| logits | out | f32 | `[rows, 200058]` | row-major | on request (oracle) |
| KV pool | in-out | q8_0 (v1) | pages `[P tok][4 slots]` per card | D4 | engine, whole process |
| host pool | in-out | q8_0 | pages + checkpoints | D5 / D6 | engine, pinned |

Runs on each card's compute queue, transfer queue for park / restore and exchange copies. One engine per machine.

## Correctness

- **Reference:** upstream llama.cpp with PR #32704 (until merged: without it passes 2-3 lose the per-expert NVFP4
  scales; unsloth measured perplexity ~130 instead of 7.65), CPU backend, built in its own directory, on the same GGUF.
- **Oracle cases:** short chat, code, multilingual; long cases at 8k, 32k, 128k, 250k with positions sampled across the
  boundaries that matter: the 1024 window and relative extent, the log-scale floor at 8192, page edges.
- **Tolerances:**
  - G1 tensor level: per-slot intermediates (llama.cpp's eval callback dumps) vs the core on short inputs; max relative
    error recorded per tensor; used for bring-up, not as the final gate.
  - G2 logits (v2, calibrated in LOG L-007): mean KL ≤ 2x the reference's own self-noise on the same case (llama.cpp
    with ubatch 16 vs 512: 0.0047 on `short`), top-1 ≥ 96 %, NLL within 0.02 of the reference, zero non-finite.
    The reference quantizes every mat-vec input (q8_K / q8_0) and rounds attention Q / bias; a tighter gate is noise.
  - G3 batch invariance: decode logits bit-identical across batch composition, microbatch split and pipeline schedule;
    prefill chunking vs one chunk: KL ≤ 1e-5.
  - G4 state moves: park / restore and fork from a shared prefix give logits bit-identical to an unmoved sequence with
    the same chunking.
  - G5 soak: 8 sequences, random arrivals, lengths and cancellations, pool exhaustion forcing eviction and preemption;
    every sequence matches its solo run under G3; no NaN / Inf; no leaks (pool and host pages return to empty).
- **Determinism:** required as in G3 / G4 (DESIGN §4.6).
- **Adversarial checks:** randomized inputs, edge shapes off the bucket grid (1 row, 1-token chunks, chunk ending
  exactly on a page edge), NaN / Inf scans of every output.
- **Quality (report only):** KL against the BF16 original on a fixed corpus, alongside unsloth's published KLD for the
  quant.

## Performance

- **Measured (v2):** decode 65 ms/token at depth 0 (15.3 tok/s), 80 ms at 32k, ~95 ms at 131k; 4 sequences 29.8 tok/s
  and 8 sequences 34 tok/s aggregate; prefill ~95 tok/s single chunk stream (512-row chunks), both cards pipelined in
  serving. Decode is GPU-bound: ~55 ms of kernels + ~13 µs idle per dispatch barrier (~1,400 dispatches per token).
- **Targets (v1, from the roofline):**

  | Case | Roofline | Target |
  |---|---|---|
  | Decode, 1 sequence, short | ~3.1 GB per token, both cards in series: ~12 ms, ~82 tok/s | ≥ 45 tok/s |
  | Decode, 1 sequence, 230k deep | + ~2 GB KV per card per token: ~28 ms, ~36 tok/s | ≥ 22 tok/s |
  | Decode, 8 sequences, short, aggregate | ~4.6 GB per card per tick in parallel: ~440 tok/s | ≥ 200 tok/s |
  | Prefill, 8k | ~8.7 GFLOP per token, 12.3 TFLOPS for both cards: ~1,400 tok/s | ≥ 500 tok/s |
  | Crossing latency | n/a | ≤ 30 µs |

- **Roofline ceiling:** per kernel, % of 256 GB/s (decode) or 6.17 TFLOPS fp32 (prefill), reported with every tuned
  kernel.
- **Measured how:** aux at its production power cap and boot services (J16: fan curve, thermal guard, undervolt),
  warm runs, medians of 5, candidates interleaved, winners confirmed end to end in tok/s.

## Constraints

- **Memory:** VRAM per D4; host RAM 32 GB: embeddings 0.26 GB, host KV pool 16 GiB default, GGUF page cache released
  after upload.
- **Licence:** Apache-2.0 compatible only. Ported sources: ggml IQ grids and quant layouts (MIT, already in
  `sdk/weights`); JunkInfer designs (own project, re-implemented, not copied).
- **Dependencies:** `sdk/vk` (needs two devices, external host memory, transfer queues), `sdk/weights` (needs NVFP4,
  type 40: 64-value blocks of E2M1 nibbles with four UE4M3 sub-block scales), `sdk/serve` (multi-sequence contract,
  Inkling dialect), `sdk/tokenize`, `sdk/sample`, `crates/oracle`.
- **Machine safety:** one engine per machine; `junkinfer.service` is disabled (2026-11-23); the `ji-*` fan, thermal,
  undervolt and power-log services stay on.

## Out of scope

- Vision input (mmproj) in v1.
- A CPU expert tier: everything is resident.
- More than 8 concurrent sequences in v1 (the design has no hard limit; rings cost ~45 MB per card per sequence).
- Disk KV tier (after the host tier).

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-23 | initial | design agreed with the owner |
| 2 | 2026-11-23 | signalling by host-driven fence hand-offs; KV formats q8 / 6-bit + rotation; kernels as built (autotuned mat-vecs, gemm, attn2, replay); G2 gate calibrated to the reference's noise; measured pool and speed | implementation and measurements (LOG L-007 .. L-012) |
