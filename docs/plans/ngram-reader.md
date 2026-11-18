# Plan: Strata-style on-drive n-gram (PLE) reader (WORKPLAN P0b)

Owner request 2026-11-18. Strata reads its on-drive PLE table with no visible cost in decode or prefill; ours spends
0.2-0.8 ms per verify on reads and likely slows the CPU expert tier at 32k (WORKPLAN P3). Port Strata's whole mechanism
(`src/ngram/ple_reader.{hpp,cpp}`, `src/kernels/ngram.cpp` PleTable, its callers in `core/mtp.cpp` / `core/verify.cpp`
/ prefill), adapted to our table.

## Order

WORKPLAN P0a first: the table moves to 4 KiB-aligned Huffman pages (19 rows per page; over-budget pages spill to a
pk12 side file behind an in-RAM page bitmap). The reader is written for that format: **one row = exactly one aligned
4 KiB page read** (plus the spill side file for the ~0.18 % spilled pages), so the page math below simplifies; pk12
stays readable as the fallback until P0a's gates pass.

## What we have today (to be replaced)

- `crates/model/src/flashnext.rs` `NgramTable`: `prefetch(ids)` spawns an OS thread per call, reads with rayon's
  global pool (unpinned — lands on the CPU-tier cores), buffered reads through the page cache, results in an `ahead`
  map cleared wholesale past 4,096 entries; `rows(ids)` reads misses with rayon; `warm(ids, threads)` for prefill.
- `crates/model/src/ngram_pack.rs` `PackedTable`: pk12 rows of 241 B (exception rows: 320 raw bytes in a side store),
  a static hot set (`ngram-hot.bin`, ~2.14 M rows, 499 MiB) loaded at start.
- Callers: verify `step_multi2` (reads after the launch with the PLE flag), single-row `step`, the draft paths'
  prefetch (`draft`, `draft_exact`, `draft_topk` in `cores/vene-flashnext-cuda/src/main.rs`), prefill `warm`.

## Strata's mechanism (what to copy)

1. One persistent I/O worker per table, pinned to the auxiliary (host) cores; the caller never does I/O.
2. Unbuffered direct reads (O_DIRECT, 4 KiB-aligned), submitted asynchronously, up to 256 in flight.
3. Per request: rows → pages, pages deduplicated and sorted by offset.
4. Split API: `issue(rows) → ticket` as soon as a token id is known; `collect(ticket)` just before the rows are needed.
5. Bounded row cache (clock eviction) of rows actually read — up to ~82 % hits in Strata's measurement.
6. Prefill: a chunk's rows as one batched request at full queue depth, issued one chunk ahead.
7. SSD keep-alive: after ~N ms without a read while the table is in use, read one page (NVMe power-state stalls of
   50-150 ms after idle).
8. Statistics: requests, cache hits, dedup rows, reads, bytes, collect wait, read latency percentiles.

## Implementation steps

R1. **Reader core** — new `crates/model/src/ngram_reader.rs` (`NgramReader`):
   - Opens the P0a page file with O_DIRECT (separate fd from any buffered use; nothing maps it in direct mode);
     the spill side file and its page bitmap as P0a defines them; pk12 as the fallback source until P0a lands.
   - Submission via `io-uring` crate (permissive, kernel ≥ 5.6), queue depth 256; fallback: a small pool of pinned
     threads doing `pread` on the O_DIRECT fd (env `BESPOKE_NGRAM_URING=0`).
   - Page math: P0a row r in page r / 19 (exactly one 4 KiB read; decode = the page's Huffman exponent codes + fixed
     sign / mantissa bytes); spilled pages (bitmap) read the row from the side file; pk12 fallback: row r at
     `HEADER + r * 241`, 1-2 pages. Aligned page buffers from a fixed pool (`posix_memalign`, 4 KiB).
   - Exception rows: served from the side store already in memory (no I/O).
   - One worker thread owns the ring; pinned with the host-CPU set (`BESPOKE_HOST_CPUS`, default the non-pool CPUs).
   - Unit tests: every row decodes to the BF16 original (P0a's gate) / identical to `PackedTable::row`, for random
     ids, spilled pages, the last page, exception rows, out-of-range ids.
R2. **Ticket API**: `issue(&[u64]) -> Ticket` (non-blocking: queue to the worker), `collect(Ticket) -> rows`
   (blocks until done; returns decoded f32 rows in request order), `prefetch(&[u64])` = issue whose result only feeds
   the cache. Requests deduplicate against in-flight pages and the cache.
R3. **Row cache**: bounded, clock eviction, keyed by row id, holds decoded-format rows (P0a: the row's compressed bytes, ~216 B; pk12: 241 B). Budget: hot set + cache ≤ 500 MiB
   (the standing rule). Start with hot set 300 MiB + cache 200 MiB (~0.85 M rows) and measure hit rates of hot-only,
   cache-only and the split on the 8k / 32k decode and prefill traces; keep the best split as the default
   (`BESPOKE_NGRAM_HOT_MB`, `BESPOKE_NGRAM_CACHE_MB`).
R4. **Decode integration**:
   - Draft paths: `issue` each coming verify row's ids right after its draft graph is launched (not before — Strata's
     order), for the accepted token and each draft; keep the tickets.
   - `step_multi2`: `collect` the tickets for the rows actually verified (rows with no ticket: `issue` + `collect`
     after the launch), write them to the PLE staging buffer, raise the PLE flag. Single-row `step` likewise.
   - Remove the per-call `thread::spawn`, rayon reads and the `ahead` map.
R5. **Prefill integration**: replace `warm()` with a batched `issue` of the next chunk's rows while the current chunk
   computes; `collect` before its PLE layer. Dedup and sort across the whole chunk.
R6. **Keep-alive**: the worker reads one page after `BESPOKE_NGRAM_KEEPALIVE_MS` (default 200) without I/O, until
   60 s after the last request.
R7. **Stats + toggle**: `BESPOKE_NGRAM_IO=direct|legacy` (legacy = today's path, for A/B and fallback); a `[ngram io]`
   line per job (requests, cache / hot hits, dedup, reads, MB, collect wait µs total and p99, read latency p50 / p99).

## Verification

- Unit tests (R1) and dbench `identical prefix 384/384` with direct vs legacy.
- Interleaved served A/B (direct vs legacy, 2 seeds, sampled, 8k / 32k decode and pf8k / pf32k prefill), plus
  BESPOKE_CPU_STATS: CPU-tier µs per expert at 32k sampled, `ple` stage wait (BESPOKE_MIX_TS), collect wait.
- RSS check: no growth of page cache attributable to the table (`/proc/<pid>/status`, `vmtouch` on the table file).

## Done when

- `[ngram io]` collect wait ≈ 0 in decode (p99 < 50 µs) and in prefill at 32k.
- CPU tier at 32k sampled ≤ 82 µs per expert (P3 target) with no other change.
- Decode and prefill at 8k / 32k no slower than legacy anywhere, faster at 32k; memory within the 500 MiB rule.
- Default switched to direct; legacy kept one release as the A/B arm, then deleted.
