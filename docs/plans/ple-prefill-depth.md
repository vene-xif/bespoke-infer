# PLE reads and the prefill gap at depth (128k / 256k)

2026-11-18. Goal (owner): the bf16 PLE / n-gram table on the SSD should cost nothing noticeable in prefill — as if
the table were in RAM — at every depth.

## What we see

Gate g11 (first two runs, prefill tok/s ours vs Strata, same prompts):

| Depth | Seed 11 | Seed 22 |
|---|---|---|
| 8k | 2,182 vs 1,795 | 2,378 vs 2,097 |
| 32k | 2,531 vs 2,616 | 2,541 vs 2,570 |
| 128k | 2,523 vs 2,583 | 2,470 vs 2,444 |
| 256k | 2,188 vs 2,362 | 2,140 vs 2,280 |

At 256k we take ~119-122 s against Strata's ~110-114 s. Our reader's "fetch wait" grows with depth (32k ~1.1 s,
128k ~3.3 s, 256k ~6.8 s), but that counter is time the **gather thread** spent blocked on the drive
(`crates/model/src/ngram_reader.rs` `fetch`, `wait_us`), not GPU idle time. Whether the PLE reads explain the gap
is therefore unknown.

## What the code does (read 2026-11-18)

**Strata** (`/mnt/chonker/projects/strata/src/prefill/prefill.cpp`):
- Chunk-major prefill in 8,192-token chunks; `ple_gather` (~3291) computes each token's n-gram rows and calls
  `PleTable::gather_batch` (one batched SSD request per chunk).
- Double buffer (~3467): the next chunk's gather runs on an `std::async` thread while the GPU runs this chunk; the
  first chunk's gather starts beside layer 0 and is landed at layer 1 (`ple_land`, ~3925; "a wait for the SSD read of
  the first chunk lands on 'ple'").
- It reports its own PLE wait: the prefill stats line `... PLE %.0f ms` (~6204).
- Decode / verify prefetches per draft (`core/verify.cpp` ~3290, `PleTable::prefetch_rows`).

**Ours** (`bespoke-infer/cores/vene-flashnext-cuda/engine/src/prefill.rs`):
- Layer-major passes of up to 16k rows (8k past 128k: the C1 memory workaround).
- `prefill_pass_inner` (~2395-2446): this pass's rows from the previous pass's thread (`pf_next_rows`) or a new
  gather thread; joined at the first PLE layer (`ng_ready`), which then starts the next pass's gather.
- The main thread's real wait is printed only with `BESPOKE_PF_TIME` ("n-gram rows ready … waited N ms").
- The first pass's rows can only overlap the layers before the first PLE layer (as in Strata).

So the structure already matches Strata's. If reads are exposed, it is in the first pass or where a pass is shorter
than the next pass's read; if not, the 256k gap is elsewhere.

## Plan

**Step 1 — measure, both engines, 128k and 256k (one run each, no code change).**
- Ours with `BESPOKE_PF_TIME=1`: per pass the main thread's PLE wait, pass time, pass-start time (pool setup), and
  the attention / MoE split (`t_mix` / `t_moe`).
- Strata: its prefill stats line (`PLE … ms`, host setup / sync / chunk).
- Output: a table per depth — PLE wait (ours vs Strata), pass count and pass-start overhead, everything else.

**Step 2 — fix what step 1 shows. Three possible causes, each with its fix:**

1. **PLE reads exposed** (our wait ≫ Strata's): read further ahead. The whole prompt's row ids are known at
   prefill start, so the reader can be fed continuously in prompt order instead of one pass ahead: a read-ahead
   window of up to N passes (bounded by the 500 MiB rule: decoded rows ~2 KB per token, so ~2 passes of 16k), issued
   through `Reader::prefetch` into a dedicated ring rather than the 20 MiB row cache. Also give the first pass's rows
   priority over the read-ahead. Done when: our per-pass wait ≈ 0 after the first pass and the first pass's wait ≤
   Strata's, at 32k / 128k / 256k.
2. **Per-pass overhead past 128k** (more passes because of the 8k cap): fix C1's root cause (free VRAM drifting
   down across passes) so 16k passes return at depth, or make the pass start cheaper (persistent pool, WORKPLAN
   backlog). Done when: pass count at 256k as at 128k-per-16k, pass-start overhead ≤ Strata's host setup.
3. **Compute at depth** (attention / KV streaming): a pf256k kernel comparison (catpf on both engines' traces) and
   the usual port-or-beat loop. Done when: pf256k ≥ Strata.

**Gate.** Prefill at 32k / 128k / 256k ≥ Strata (interleaved ×2); outputs byte-identical (read-ahead changes no
values); no VRAM / RAM rule broken (≤ 500 MiB of n-gram rows in RAM).
