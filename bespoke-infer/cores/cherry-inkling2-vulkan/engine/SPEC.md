# SPEC: cherry-inkling2-vulkan (Inkling 2 Mini on cherry's RX 6900 XT)

> Input artifact (DESIGN §5.4a). The requirements this module starts from. Change only deliberately, and bump the
> version on every change. Every section is required. Write "none" rather than deleting a section.

**Version:** 1 · **Status:** adopted · **Owner review:** plan 2026-11-24 (single-GPU collapse of aux-inkling2-vulkan,
256k context, desktop VRAM reserve, multi-sequence concurrency supported)

## Purpose

Serve Inkling 2 Mini on cherry (a desktop machine) with the weights fully resident on the RX 6900 XT, a 256k-token
context that fits entirely in VRAM, one shared elastic KV pool, idle sequences parked in host RAM, and multi-sequence
concurrency — first priority single-user max throughput, while subagents and tuning runs can share the server.

## Scope

- **Bundle:** cherry / `thinkingmachines/Inkling-2-Mini` / unsloth `UD-IQ3_XXS` GGUF, the `Mainline_Support` file
  (`inkling2_loop` layout, `/mnt/dura/models/inkling2/Inkling-2-Mini-UD-IQ3_XXS.mainline.gguf`, 11.66 GB). The
  reference logits live in `/mnt/dura/models/inkling2/ref/` (built by the aux1 core's reference chain, the same
  llama.cpp `inkling2-loop` branch).
- **Device / API:** RX 6900 XT 16 GiB (Navi 21, gfx1030, RDNA2, 80 CU wave32 / 40 CU wave64-equiv, 514.6 GB/s VRAM,
  packed fp16 math, no BAR resize needed), Mesa RADV, Vulkan via `ash`, kernels in GLSL to SPIR-V. Compute-only
  queue family (async compute); the same card drives the desktop.
  - **Desktop constraint (binding):** chrome/Firefox software video playback keeps ~350 MiB of VRAM used. The engine
    keeps **at least `CHERRY_RESERVE_MIB` (default 768) MiB of VRAM outside its allocations**, always accounting for
    the desktop base plus a 256 MiB driver margin.
  - Host: Ryzen 5 5500 (6C/12T), 31.2 GiB RAM, NVMe SSD `/mnt/dura`.
- **Architecture:** `inkling2_loop` text model; vision tower excluded (v1, mmproj present for later). 24 physical
  layers run as 48 *slots*: prelude 0-5, core 6-17 three times (passes 1-3), coda 18-23. Slot numbering follows the
  reference: physical layer `ip` in pass `p > 1` is slot `24 + 12 (p - 2) + (ip - 6)`. Every slot owns its own KV and
  conv state; **all 48 slots live on the one GPU** (8 full-attention, 40 sliding-window).
- **Shapes:** n_embd 2304; 24 query heads / 8 kv heads, head dim 128 (q 3072, kv 1024); full attention on physical
  layers 5, 11, 17, 23 (8 slots), sliding window 1024 on the other 20 (40 slots); 128 experts, top 8, expert width
  1152, fused gate_up `[2304 -> 2x1152]`, no shared expert, sigmoid router with bias, route scale 8, SiTU (beta 4,
  linear beta 25), per-expert f32 `.scale` multipliers on every pass; relative position bias d_rel 16, extent 1024,
  no RoPE; log position scale (floor 8192, alpha 0.1) on q and r of full-attention layers; per-query sink logit; q/k
  clip 22.63, r clip 8; V RMS-norm without gain; depthwise short conv, kernel 4, on K, V, attention output and FFN
  output (dynamic conv projection on the full-attention layers); attention-residual blocks of 6; loop control gates
  rank 64 on passes 2-3; final logit softcap 30; vocab 201,024 padded / 200,058 used.
- **Batch buckets:** decode rows per microbatch 1 / 2 / 4 / 8 (x DSpark window later); prefill chunks 16 / 32 / 64 /
  128 / 256 / 512 / 1024 rows.

## Design

### D1. Placement: everything on one GPU

The whole 24-layer model plus the head is resident on the 6900 XT; a forward pass is **one command buffer**:
input norm, prelude + core pass 1 (slots 0-17), bank saves, passes 2 (24-36) and 3 (36-48) re-loading the prelude
output, coda (18-23), final depth mix + output norm, gather + head + softcap. There is no layer split, no segment
alternation and no exchange memory (the aux core's `xa2b`/`xb2a` staging and 7-segment scheduler are gone; `NMB = 1`).
Weights ~10.2 GiB (all tensors except the token embedding, which stays host-side).

### D2. Cross-card exchange

None: one device. Data persists in device memory between passes (residual blocks `b[0..4]`, the loop bank
`bank_b12`/`bank_out`, the prelude output `pre_out`).

### D3. Sequence state

| State | Where | Size | Shared between sequences |
|---|---|---|---|
| Full-attention K/V | elastic pool, paged (D4) | 8 slots x 256 tok per page: 5.6 MB (k8v8) / 3.3 MB (k6v6) per page | yes, by prefix |
| Sliding-window K/V | per-sequence ring, 1,056 cells x 40 slots | 64.3 MB (k8v8) / 51.5 MB (k6v6) per resident slot | no |
| Conv history | last 3 inputs x 6,656 channels x 48 slots, f32 | 3.7 MB per resident slot | no |

K and V do not depend on absolute position (there is no RoPE; the position terms are on the query side), so a page of
a shared prefix is exact for every sequence that shares it. For a prefill chunk, the sliding-window K/V of the chunk
itself lives in scratch; the ring receives the last 1024 positions after the chunk, so rings stay 1,056 cells
(1,024 + rollback slack). Rolling back needs the conv history and ring of the last accepted position.

### D4. Elastic KV pool

- One pool, carved into **pages of 256 tokens** holding K and V for all 8 full-attention slots
  (`uint64_t(page) * 8 + slot` plane addressing in `shaders/kv.glsl` — the single-GPU change from aux's 4).
- Layout inside a page, per slot: a K plane then a V plane, each `[kv head][token][data]` followed by
  `[kv head][token][4 f16 scales]`. Formats per K / V: q8_0 (128 B data per head row) or 6-bit symmetric per 32 dims
  (96 B: aligned low-nibble plane + 2-bit plane), selected per bundle (`--kv k8v8 | k8v6 | k6v6`, env `CHERRY_KV`,
  fallback `AUX_KV`). 6-bit formats Hadamard-rotate every q / k / v head (Q.K unchanged) and the merge kernel rotates
  the output back (aux LOG L-012).
- Page tables: 1,024 u32 entries per sequence (262,144 / 256); the attention kernels read through them.
- No per-sequence reservation: any sequence can grow to the whole pool. Pages return when their refcount drops.
- **Budget (measured at bring-up, M0):** the pool takes VRAM minus engine allocations minus what must stay outside:
  `max(desktop_base + 256 MiB driver margin, CHERRY_RESERVE_MIB << 20)`.

  | | MiB |
  |---|---|
  | VRAM total | 16,368 |
  | Desktop + driver margin kept | ~768 (reserve floor, default; ~380 held by the desktop) |
  | Weights (all 24 layers + head) | 10,863 |
  | Scratch + rings + conv | 539 (1 slot) / 652 (2 slots), k6v6 |
  | **Pool** | **1,260 pages / 4,095 MiB at k6v6 (963 / 4,092 at k8v8) — the full 1,024-page / 262,144-token context fits at k6v6 with 2 resident slots** |

### D5. Prefix sharing

- A radix tree over token pages; full pages are shared read-only with refcounts; a divergence inside a page copies
  that page (copy on write) for the new branch.
- Rings and conv history cannot be shared by reference. At *checkpoints* (end of each request's prompt, and the
  request's turn starts, which the prefill chunks are cut at) the engine snapshots both into host RAM
  (~55 MB at k8v8, ~44 MB at k6v6 per checkpoint).
- Forking a new sequence from a cached prefix: share pages up to the deepest checkpoint that is a prefix of the new
  prompt, restore that checkpoint's ring and conv state, prefill the rest.

### D6. Host tier: idle KV goes to RAM

- Sequence residency: **active** (in a batch), **idle-resident** (no request in flight), **parked** (unshared pages,
  ring and conv in host RAM).
- When the pool can't satisfy an allocation: (1) free unreferenced prefix-cache pages, LRU first; (2) park
  idle-resident sequences, LRU first; (3) only then preempt an active sequence. A lone sequence can always take the
  whole pool.
- Host pool: imported host memory, default 1,024 parked pages + 8 state slots (bundle setting). Pages shared with a
  resident sequence stay resident and aren't copied. Transfers run as device copies on the compute queue (single
  queue family use as on aux).
- Disk tier: later work; host RAM first.

### D7. Scheduler and microbatches

- The engine loop runs *ticks*. Each tick forms microbatches of at most `NMAX = 1024` rows from runnable work:
  decode rows (one per sequence; 1 + W with DSpark later) first, prefill chunks in the remaining budget. A sequence
  is in at most one microbatch per tick; a sequence's chunks go to strictly increasing batches so each chunk sees
  its predecessor's KV / state. A single GPU runs the batches in order (`run_many` = sequence of `run`); the split
  into two microbatches that aux forced for card overlap is not done.
- A prefill chunk can share a tick with decode rows; the chunk budget is capped while decodes wait, so decode
  latency inflation stays bounded.
- Execution: the command buffer is recorded once per (microbatch slot, row bucket, output bucket, candidate path)
  and replayed; per-tick parameters (row to sequence, positions, page-table pointers, ring offsets) go to a device
  parameter buffer per microbatch (the tick block).
- Sampling: by default the head writes logits to VRAM only and `topk` (two stages: per-slice top-32 partials, then a
  64-way merge into `outs × 32` `(id, value)` pairs in the arena) reduces them on device; the SDK samples those
  candidates (exact for greedy and for the SDK sampler when `top_k <= 32` with no penalties / logit bias —
  `sampler::cands_exact`; `serve` verifies this per request and falls back to full logits otherwise).
  `CHERRY_NO_TOPK=1` or `--emu` keeps the host path: logits staged for PCIe readback and sampled in full (as on
  aux v2).

### D8. Kernels

Decode mat-vecs choose per shape between `mmv` (one wave per row), `mmv3` (whole-row LDS staging, R rows per
workgroup), `mmv4` (batch 1, x reused across rows) and `mmv6` (F32 / BF16 / IQ families, a lane per 32-weight
group; a wave covers 32 / 16 rows at K = 64 / 128 and 16 rows whenever K/32 is a multiple of 4 but not of 8 and the
format decodes per group — the K = 1152 experts; the codebook goes to LDS or stays cache-read, both tuned), timed on
the card at first use and persisted per device (`tune.rs`, `CHERRY_TUNE_DIR` or `~/.cache/cherry-inkling2`).
The head epilogue applies the final softcap (no separate pass; `CHERRY_NO_FUSED_SOFTCAP=1`).
Prefill uses `gemm2` (128-row tiles, weights decoded in LDS / raw IQ superblocks) from 16 rows on, experts grouped
by `moe_route`. Attention: `attn3` decode (key per thread; V accumulates 8 dims per thread x 16 keys with
page-plane addressing; chunks of <= 64 keys take the 2-parity-half V path) + `attn_merge` (parallel chunk
reduction), `attn_pf` prefill, `attn2` fallback with
the relative-bias table; sliding-window slots address 40 rings per set (`nsw = 40`);
`CHERRY_ATTN_V1=1` selects the pre-L-003 attention kernels. The router's top-8 is a parallel rank-scatter.

QSA decode uses per-row exact `sel[]` block lists. For 2..4 speculative verify rows of one sequence,
L-024c D-UNION (`CHERRY_QSA_UNION=1`, default off until the end-to-end gates are green) merges those
lists into ascending block entries with four-bit row masks. `attn_qsa_u` decodes each selected K/V key
once for all active rows; the exact recent window stays in per-row `attn_qsa` chunks. `uhead[1] =
ceil(U/32)` is the indirect grid and the window offset; all three writers/merge use the same fixed
`nch_cap` partial stride. `nrow=1`, mixed sequences, prefill and ungatherable slots keep the original
per-row path with a zero `uhead` pointer.

House style for gfx1030: fp32 math, codebooks and grids in LDS, native subgroup 64 on RADV/NAVI21
(four subgroups per 256-thread workgroup), no repacking of GGUF blocks. Templates with tuned parameters;
the autotuner sets them per exact shape and bucket (bespoke-infer rule).

| Family | Covers |
|---|---|
| Quantized mat-vec / small GEMM, 1-16 rows | Q8_0, Q6_K, Q5_K, Q4_K attention and head; IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS gate_up; NVFP4, IQ4_NL down; F32 router and loop gates; BF16 sink and conv projections |
| Prefill GEMM | the same formats dequantized into LDS tiles / raw superblocks, fp32 MAC |
| MoE | f32 router (sigmoid + bias, top-8, route scale), ragged token-expert lists, SiTU, `.scale` multipliers, combine |
| Attention | decode: paged full attention (split over pages + merge) and ring sliding window; prefill tiled flash attention; relative-bias table gathered by distance, sinks, log position scale, clips |
| Fused small ops | RMS norms (up to 3 shared-input triples in one dispatch), short conv (static and dynamic), residual-block mix, loop control gates (decode: one `ctrl_post` dispatch per control does gain, forget and the gate; the three attention controls share one `ctrl` dispatch and their shared input norm; `CHERRY_NO_BATCH_NORM=1` reverts both), V norm, softcap, top-32 vocabulary candidates, unpadded vocab |

**Batch invariance:** the reduction order over K is fixed per tensor and independent of the number of rows and the
microbatch split, so a sequence's decode logits don't depend on who else is running.

### D9. Serving

- `sdk/serve` contract as on aux: one engine loop, `--slots` resident sequences (default **2**), prefix reuse via
  checkpoints / forks, host parking on pressure. `configs/shell-cherry-inkling2.toml` (shell :8088, core :8097).
- `CoreInfo.extra` = `{"core": "cherry-inkling2-vulkan", "machine": "cherry", "quant": "unsloth UD-IQ3_XXS", "slots": slots}`.
- `CHERRY_DBG_TOKENS=1` traces each finished job's generated token ids to the log (used to A/B the candidate
  sampling path against `CHERRY_NO_TOPK=1` full-logits builds).

### D10. DSpark (stretch, later)

Same drafter as aux's M6 stretch (`dspark-Inkling-2-Mini-Q8_0.gguf`, 402 MB, on the same GPU). Out of this core's
first milestone; the decode row buckets already allow 1 + W windows.

### D11. Milestones

| | Deliverable | Gate |
|---|---|---|
| M0 | Platform probes on cherry: VRAM budget with the desktop reserve, streaming read bandwidth, grid-barrier cost, mat-vec bandwidth per format / kernel; `kernel-kb/hardware/gfx1030/` files | numbers recorded |
| M1 | Single-GPU forward (single command buffer), oracle logits | G1, G2 |
| M2 | Determinism, batch invariance, ragged batches | G3 |
| M3 | Elastic paged pool at 256k, multi-sequence serve contract | G3, depth bench |
| M4 | Host tier (park / restore), checkpoint / rollback / fork | G4 |
| M5 | Kernel tuning beyond first pass (mmv6/gemm tile shapes for RDNA2) | targets |

**Status (v1, 2026-11-25):** M0-M4 done (G1 74/74 kernels, G2 within the reference's noise at k8v8 and k6v6,
G3 / G4 bit-identical, 256k pool resident with 2 slots, desktop reserve held). M5 round 1 done (LOG L-003: router
top-8 gather, fused softcap head, attn3 / attn_merge v1 — decode 12.9 -> 12.3 ms at depth 0 and 24.4 -> 21.9 at
250k, 45.7 tok/s; mmv6 F32 / BF16 neutral; single-pass fused mix rejected), mmv6/gemm tile-shape tuning beyond
the mat-vec floor open. Measured numbers: LOG L-001 / L-002 / L-003.

## Interface

| Name | Direction | Dtype | Shape | Layout | Owner / lifetime |
|---|---|---|---|---|---|
| GGUF | in | GGUF v3 | per tensor | `inkling2_loop` names | mmapped at load, dropped after upload |
| sequence ops | in | API | open / fork(src, len) / close / park | `SeqId` handles | engine |
| work | in | u32 tokens | per sequence: 1 (decode), 1+W (verify), chunk (prefill) | per tick | scheduler |
| logits | out | f32 | `[rows, 200058]` | row-major | on request (oracle) |
| KV pool | in-out | q8_0 / 6-bit | pages `[256 tok][8 slots]` | D4 | engine, whole process |
| host pool | in-out | same | pages + checkpoints | D5 / D6 | engine, imported host memory |

Runs on the device's compute queue. One engine per machine.

## Correctness

- **Reference:** llama.cpp `inkling2-loop` branch (PR #32704 merged layout), CPU backend, on the same GGUF; golden
  logits and token files in `/mnt/dura/models/inkling2/ref/` (`short`, `short.ub16`, `long`, `deep`), produced on the
  aux1 bring-up and re-verified here by `engine/tools/cmp_logits.py`.
- **Oracle cases:** `short` (chat, 128 tok), `short.ub16` (same tokens, ubatch 16 reference), `long` (~4k tokens,
  prefill + positions across the 1024 window and relative-extent boundaries), `deep` (long-context token probe).
- **Tolerances (as calibrated on aux LOG L-007):**
  - G1 tensor level: kernel self-tests vs CPU dequant references on real tensors, max relative error < 3e-8.
  - G2 logits: mean KL <= 2x the reference's own self-noise, top-1 >= 96 %, NLL within 0.02, zero non-finite
    (`tools/cmp_logits.py`).
  - G3 batch invariance: decode logits bit-identical across batch composition and microbatch split; prefill
    chunking invariance via `multi-check`.
  - G4 state moves: `state-check` — park / unpark, checkpoint / rollback, fork — bit-identical logits.
  - G5 soak: serving under mixed load (`mixed-check`).
- **Determinism:** required as in G3 / G4 (DESIGN §4.6).
- **Adversarial checks:** edge shapes off the bucket grid (1 row, chunk on a page edge), NaN / Inf scans.

## Performance

- **Measured (M0-M4, 2026-11-24):** streaming VRAM read 507 GB/s (dword loads, 576 WG; peak 504 GB/s at u16);
  mat-vec on the Q5_K head `output.weight` up to 492 GB/s (mmv6 w4). Decode (k6v6, 1 sequence): **63.5 tok/s** at
  depth 0, 44.6 at 131k, **36.7 tok/s at 250k** (27.3 ms/step). Prefill: 720 tok/s (512-row chunks), 857 (1,024).
  Details: `kernel-kb/hardware/gfx1030/`, LOG L-001 / L-002.
- **Targets (from the roofline):**

  | Case | Roofline | Target |
  |---|---|---|
  | Decode, 1 sequence, short | ~3.1 GB per token at ~450 GB/s: ~6.9 ms | >= 100 tok/s |
  | Decode, 1 sequence, 250k deep | + ~2.1 GB KV per token (k6v6): ~11.5 ms | >= 60 tok/s |
  | Prefill, 8k | ~8.7 GFLOP per token, ~24.6 TFLOPS fp32: ~2,800 tok/s ceiling | >= 1,000 tok/s |

- **Measured how:** desktop idle during benches (reserve kept regardless), medians over >= 16 steps, profile via
  `AUX_PROF=1` per-kernel timestamps.

## Constraints

- **Memory:** VRAM per D4 with the 768 MiB desktop reserve (hard, `CHERRY_RESERVE_MIB`); host RAM: embeddings
  0.26 GB + page cache, host KV pool default 1,024 pages + 8 state slots; the engine must never push the system into
  VRAM eviction (amdgpu silently evicts to system RAM on overcommit).
- **Licence:** Apache-2.0 compatible only. Ported sources: ggml IQ grids and quant layouts (MIT, already in
  `sdk/weights`).
- **Dependencies:** `ash` (direct, as on aux: two-device abstractions unused), `sdk/weights` (NVFP4 dequant),
  `sdk/serve`, `sdk/tokenize`, `sdk/sample`.
- **Machine safety:** the desktop stays usable: VRAM reserve enforced, one engine per machine; benches run with the
  desktop idle but the reserve is always kept.

## Out of scope

- Vision input (mmproj) in v1.
- More than a handful of concurrent sequences (rings cost ~55 MB per resident slot at k6v6; the default 2 slots
  keep the full 256k pool).
- Disk KV tier (after the host tier).
- Tensor / expert parallelism (there is one GPU).

## Version history

| Version | Date | Change | Why |
|---|---|---|---|
| 1 | 2026-11-24 | initial: single-GPU collapse of aux-inkling2-vulkan (all 48 slots one command buffer, 8 KV slots per page, 40 rings per set, NMB=1, desktop VRAM reserve, 256k pool, defaults slots=2 / kv=k6v6) | owner plan 2026-11-24 |
| 1.1 | 2026-11-28 | L-024c exact D-UNION QSA gather for 2..4 same-sequence verify rows; one K/V decode per union key, fixed partial stride and indirect args barrier | remove duplicate host-pool reads without changing each row's selected key set |
