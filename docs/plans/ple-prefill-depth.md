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

## Code read (2026-11-19)

**Strata** (`/mnt/chonker/projects/strata/src`): prompt path chunk-major in 8,192-token chunks. Per streamed attention
layer and chunk, `kv_stage_from_host` (`kernels/cuda/kv_stream.cu` ~254) DMAs all of the layer's int8 KV records
for blocks [0, ceil(p0 / page)) from the pinned host copy into a staging pool (one `cudaMemcpyAsync` per array),
called at the layer (`prefill/prefill.cpp` ~4170) on the compute stream. A prefetch on its own stream exists
(`STRATA_KV_PREFETCH`, `kv_prefetch_after` ~3538) but is **off by default**. Attention reads the int8 records
(`prompt_attn_i8v3`). Per-phase GPU timing: `STRATA_PREFILL_TIMING=1` (~2968: kPfKvStage, kPfQsa, …).

**Ours** (`bespoke-infer/cores/vene-flashnext-cuda/engine`):
- `src/flashnext.rs` `kv_stage_in` (~5679): per layer and pass, allocates an **f16** staging copy (K and V, `cap × kvp`
  halves each) **and** record buffers; DMAs the prefix's q8 records [from, p0) and dequantizes them into the f16 copy
  (`kv_deq`). `kv_prefetch` (~5785): the same for the next streamed layer on the copy stream (hidden: 2.2 ms waited
  over a 256k prefill). `kv_publish` (~5835): the pass's records to the host copy and, with SD4 (`kv_vram8`), into
  the VRAM page pool via `map` — records only.
- `src/prefill.rs` `attn_rows` (~3201): `attn_prep_rows` (`kernels/prefill.cu` ~592) writes each new row into the f16
  copy (`kcache` / `vcache`, unconditionally) and into the records; the int8 sparse path (`attn_q8b`, used whenever
  p0 + t > the 2,048-key budget) reads only the records; the f16 copy is read only by the dense / f16 attention
  kernels (~3387-3410).
- Pass size: `BESPOKE_PF_PASS` 16,384, cut to `BESPOKE_PF_PASS_DEEP` 8,192 for prompts ending past `BESPOKE_PF_DEEP`
  131,072 (~1484); fitted to free VRAM at 80 KB per token beside an 800 MiB reserve and the staging copy (~1495-1540),
  borrowing expert-cache slots down to half the base (`BESPOKE_PF_BORROW_FLOOR_PCT` 50).

## Five improvements (in order)

### 1. Larger passes at depth

**Why.** Each pass streams every non-resident expert of every layer once (~410 per layer × 48 layers ≈ 40 GB over
PCIe; ~2 s per pass, flat with depth). With 8k passes a 256k prompt pays it 32 times, with 16k passes 16 times; at
16k the MoE should become compute-bound (~1.1 s of expert kernels per 8k tokens vs ~1.7 s of streaming). The KV prefix
staging per token halves too. Strata's chunk is fixed at 8,192 tokens, so this is a lead over it, not a port.

**VRAM at 254k with a 16k pass:** activations 16,384 × 80 KB ≈ 1.25 GB; staging copy ~788 MB today (f16 + records),
~268 MB after item 2; QSA score scratch 243 MB (micro-batch-sized, unchanged by pass size); the rest from borrowed
cache slots (refilled after the prompt: 716 slots in 63 ms, L-210 log).

**Steps.**
1. Run 128k / 256k with `BESPOKE_PF_PASS_DEEP=16384` (and `BESPOKE_PF_DEEP` unchanged) under `BESPOKE_VRAM_LOG=1`:
   pass count, borrowed slots, minimum free VRAM per pass, prefill tok/s, interleaved against 8,192 ×2.
2. If VRAM is tight, do item 2 first (it frees ~0.5-1 GB at depth).
3. Then 24k and 32k passes: gains should flatten once the MoE is compute-bound; take the smallest pass that reaches it.
4. Adopt as the default (`BESPOKE_PF_PASS_DEEP`), or remove the depth cut if 16k holds at every depth.

**Gate.** 256k completes in ≥ 5 of 5 runs with ≥ 500 MiB free at every pass end; outputs byte-identical (pass size
does not change results, L-064); prefill 128k / 256k faster, interleaved ×2. **Expected:** ~25-30 s off a 256k prefill
(−3.8 % → roughly +20 % vs Strata) — an estimate from the pass log, to be measured.

### 2. Drop the unused f16 staging copy at depth

**Why.** At depth every micro-batch takes the int8 sparse path, which reads the records; the f16 copy (K and V,
1 KiB per cell) and the per-pass dequantization of the whole prefix into it are dead weight: ~520 MB per staging copy
at 254k (two live with the prefetch), plus the dequant pass (~0.8 GB of VRAM traffic per layer and pass at 254k).

**Changes.**
1. A pass is **records-only** when q8 KV and SD4 (`kv_vram8`) are on, `attn_q8b` is enabled, and every micro-batch of
   the pass is sparse (pass start p0 ≥ the 2,048-key budget). Decided once per pass in `prefill_pass_inner`.
2. `kv_stage_in` / `kv_prefetch`: no f16 buffers, no `kv_deq`; return the record bases only.
3. `attn_prep_rows`: `if (kcache)` / `if (vcache)` guards on the f16 writes (null in a records-only pass).
4. `attn_rows`: in a records-only pass, assert the sparse int8 path (no f16 fallback can be taken).
5. The pass reserve and the fit (`kv_stage` in `prefill.rs` ~2460 and ~1517) count records only (528 B per cell per
   K / V instead of 1,552).
6. Toggle `BESPOKE_KV_STAGE_F16=1` (the old copy).

**Gate.** Byte-identical: pfab (4k cases: dense first micro-batch, then sparse) and a long-prompt check (the deep32k
dbench case and a served 128k prefill's first tokens, greedy, both arms); VRAM freed per pass logged; prefill
tok/s at 128k / 256k no worse.

### 3. Don't stage cells already resident in VRAM

**Why.** With SD4 the layer's VRAM page pool holds the most recent ~32,768 cells as q8 records (published by
`kv_publish_rec` through `map`), yet `kv_stage_in` copies the whole prefix [0, p0) from host RAM again. PCIe is the
shared bottleneck at depth (experts ~40 GB per 8k pass); the KV staging is 51.5 GB over a 256k prefill. Skipping
resident cells saves ~32k / p0 of it: ~25 % at 128k, ~13 % at 256k. Strata re-stages everything as well.

**Changes.**
1. In `kv_stage_in` / `kv_prefetch`: host DMA only for blocks [from, b_res) — the blocks below the resident window;
   the resident blocks [b_res, p0 / KVP) by a device-to-device gather kernel (`kv_gather_resident`: per block,
   `slot = map[b]`; copy the slot's K / V records into the staging copy's identity position; blocks whose slot is
   missing fall back to the host copy).
2. Same bytes in the staging copy as today → byte-identical attention.
3. Log host-staged vs gathered bytes in the `[kv] … staged in` line.

**Gate.** Byte-identical (as item 2); PCIe bytes per prefill down by the resident share; prefill no slower.

### 4. Stage only the blocks the pass's queries select (measure first)

**Why.** QSA attention reads 2,048 keys per query (512 blocks of 4). If the union of all selections in a pass is much
smaller than the prefix, staging only that union cuts most of the KV PCIe traffic at depth.

**Step 0 (measurement, no behavior change):** after `qsa_select` (`prefill.rs` ~3336), OR each micro-batch's selected
blocks into a per-layer bitmap (one small kernel, `atomicOr`); at the pass end log selected / total blocks per layer
(`BESPOKE_KV_SEL_STATS=1`), at 64k / 128k / 256k. Proceed only if the union is < ~50 % of the prefix.

**Then (only if step 0 says so):**
1. Split the attention layer of a pass into phases: (A) for every micro-batch: q / k / v prep (rows appended to the
   staging copy), indexer, selection — selection lists kept for the whole pass (16k × 2,052 × 4 B ≈ 134 MB) and the
   union bitmap built; (B) stage only the union's blocks: runs of consecutive blocks by DMA, scattered blocks by a
   zero-copy gather kernel over the mapped host records (4.2 KB per block for K + V); (C) attention per micro-batch.
2. Combine with item 3 (resident blocks by device gather).

**Gate.** Byte-identical (same records read); PCIe bytes and prefill tok/s at 128k / 256k.

### 5. Find what makes the mixers grow with depth

**Why.** Mixer time per 8k pass rises from ~1.9 s (early) to ~2.7 s (250k) while the KV staging is hidden — so the
growth is GPU work: the QSA indexer scores every compressed block (O(context) per query), the top-k selection over
those scores, possibly the attention itself.

**Steps.**
1. Ours: a per-pass profiler range (`BESPOKE_PF_PROF_PASS=n`: `cuProfilerStart` / `Stop` around pass n, as
   `crate::profiler` in `src/lib.rs` ~129) under `nsys --capture-range=cudaProfilerApi`; capture pass 2 and pass 30
   of the 256k prompt; per-kernel sums with `tools/parity/catpf.py`.
2. Strata: `STRATA_PREFILL_TIMING=1` on the same prompt — per-phase GPU time per chunk (kPfQsa, kPfKvStage, …);
   compare its early vs late chunks with ours per 8k tokens.
3. For whichever kernel grows faster on our side (likely `qsa_score_tc`, `qsa_select_rows2`, `attn_q8b`): read
   Strata's counterpart (`block_scores_tc_kernel`, `block_topk_wide_kernel`, `prompt_attn_i8v3`), port its method,
   then specialize.

**Gate.** Per-kernel time at 250k ≤ Strata's per 8k tokens; prefill 256k ≥ +10 % over Strata overall.

## Order and expected result

1 and 2 together first (cheap, likely the bulk), then 3 (cheap, byte-identical), then 5's measurement, then 4's
measurement. Goal: prefill 256k ≥ +10 % over Strata (g11: −3.8 %), 128k with it.
